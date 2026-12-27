"""Stage 2 E10 PyTorch MLP meta-ranker with listwise softmax & BPR losses and latest-5 .pt checkpointing.

Strict Rules enforced:
- MetaFeatureScaler (median + StandardScaler) is fitted STRICTLY on meta-training rows ONLY.
- Training batches group by UNIQUE USER so listwise softmax / BPR losses operate within each
  user's query group.
- Every epoch checkpoints atomically via CheckpointManager(keep_last=5, fmt="pt"), keeping
  strictly the 5 latest epochs plus ``best.pt`` separately for instant resume.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from recsys.checkpoint import CheckpointManager
from recsys.eval.ranking import ndcg_at_k
from recsys.fusion.lgbm_ranker import select_feature_columns

LossMode = Literal["listwise", "bpr"]


class MetaFeatureScaler:
    """Train-only median imputation + standardization + clipping (never touches val/test!)."""

    def __init__(self, feature_cols: list[str], *, clip_z: float = 10.0) -> None:
        self.feature_cols = list(feature_cols)
        self.clip_z = float(clip_z)
        self.medians_: np.ndarray = np.empty(0, dtype=np.float32)
        self.means_: np.ndarray = np.empty(0, dtype=np.float32)
        self.stds_: np.ndarray = np.empty(0, dtype=np.float32)
        self.fitted_on_: str = ""

    def fit(self, df: pd.DataFrame, *, part_label: str = "inner_train") -> MetaFeatureScaler:
        low = part_label.lower()
        if "test" in low or "eval_val" in low:
            raise ValueError(f"Rule violation: MetaFeatureScaler cannot be fitted on '{part_label}'!")
        x = df[self.feature_cols].to_numpy(dtype=np.float32, copy=True)
        meds = np.nanmedian(x, axis=0)
        meds = np.where(np.isfinite(meds), meds, 0.0).astype(np.float32)
        nan_r, nan_c = np.where(~np.isfinite(x))
        if nan_r.size > 0:
            x[nan_r, nan_c] = meds[nan_c]
        mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
        sd = x.std(axis=0, dtype=np.float64).astype(np.float32)
        sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)

        self.medians_ = meds
        self.means_ = mu
        self.stds_ = sd
        self.fitted_on_ = part_label
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted_on_:
            raise RuntimeError("MetaFeatureScaler must be fitted before transform().")
        x = df[self.feature_cols].to_numpy(dtype=np.float32, copy=True)
        nan_r, nan_c = np.where(~np.isfinite(x))
        if nan_r.size > 0:
            x[nan_r, nan_c] = self.medians_[nan_c]
        z = (x - self.means_) / self.stds_
        return np.clip(z, -self.clip_z, self.clip_z).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "feature_cols": self.feature_cols,
            "clip_z": self.clip_z,
            "medians": self.medians_,
            "means": self.means_,
            "stds": self.stds_,
            "fitted_on": self.fitted_on_,
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> MetaFeatureScaler:
        obj = cls(list(sd["feature_cols"]), clip_z=float(sd["clip_z"]))
        obj.medians_ = np.asarray(sd["medians"], dtype=np.float32)
        obj.means_ = np.asarray(sd["means"], dtype=np.float32)
        obj.stds_ = np.asarray(sd["stds"], dtype=np.float32)
        obj.fitted_on_ = str(sd["fitted_on"])
        return obj


class MLPRankerNet(nn.Module):
    """Feed-forward ranking MLP with BatchNorm1d and Dropout."""

    def __init__(
        self,
        in_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.BatchNorm1d(int(h)))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _group_bounds(user_idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    change = np.flatnonzero(user_idxs[1:] != user_idxs[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(user_idxs)]))
    return starts, ends


def listwise_softmax_group_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """ListNet softmax cross-entropy for one user group (supports multi-positive labels)."""
    pos_sum = labels.sum()
    if float(pos_sum.detach().item()) <= 0.0:
        return scores.sum() * 0.0
    target = labels / pos_sum
    log_probs = F.log_softmax(scores, dim=0)
    return -(target * log_probs).sum()


def bpr_group_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    max_pairs: int = 128,
) -> torch.Tensor:
    """Pairwise BPR loss within one user query group (subsampled pairs for speed)."""
    pos_idx = torch.nonzero(labels > 0.0, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(labels <= 0.0, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return scores.sum() * 0.0
    # Sample up to max_pairs (pos, neg) pairs deterministically via torch RNG
    n_pairs = min(max_pairs, int(pos_idx.numel() * neg_idx.numel()))
    p_sel = pos_idx[torch.randint(0, pos_idx.numel(), (n_pairs,), device=scores.device)]
    n_sel = neg_idx[torch.randint(0, neg_idx.numel(), (n_pairs,), device=scores.device)]
    return -F.logsigmoid(scores[p_sel] - scores[n_sel]).mean()


def _fast_group_ndcg10(
    scores: np.ndarray,
    labels: np.ndarray,
    items: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
) -> float:
    vals: list[float] = []
    for s, e in zip(starts, ends, strict=True):
        sub_y = labels[s:e]
        pos_mask = sub_y > 0.0
        if not np.any(pos_mask):
            continue
        sub_p = scores[s:e]
        sub_i = items[s:e]
        rel = set(sub_i[pos_mask].astype(np.int32).tolist())
        eff_k = min(10, len(sub_p))
        if len(sub_p) > eff_k:
            idx = np.argpartition(sub_p, -eff_k)[-eff_k:]
            ord_l = np.lexsort((sub_i[idx], -sub_p[idx]))
            top10 = sub_i[idx][ord_l].astype(np.int32).tolist()
        else:
            ord_l = np.lexsort((sub_i, -sub_p))
            top10 = sub_i[ord_l].astype(np.int32).tolist()
        vals.append(ndcg_at_k(top10, rel, 10))
    return float(np.mean(vals)) if vals else 0.0


class PyTorchMLPRanker:
    """CPU-friendly PyTorch MLP ranker with user-group losses & latest-5 epoch checkpointing."""

    def __init__(
        self,
        *,
        hidden_sizes: tuple[int, ...] = (128, 64),
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        loss_mode: LossMode = "listwise",
        max_epochs: int = 20,
        patience: int = 4,
        users_per_batch: int = 128,
        label_col: str = "label_bin",
        seed: int = 42,
    ) -> None:
        if loss_mode not in {"listwise", "bpr"}:
            raise ValueError(f"Unsupported loss_mode '{loss_mode}'.")
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.loss_mode: LossMode = loss_mode
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.users_per_batch = int(users_per_batch)
        self.label_col = label_col
        self.seed = int(seed)

        self.feature_cols_: list[str] = []
        self.scaler_: MetaFeatureScaler | None = None
        self.net_: MLPRankerNet | None = None
        self.best_epoch_: int = 0
        self.best_inner_ndcg10_: float = -1.0
        self.history_: list[dict[str, float]] = []

    def fit(
        self,
        inner_train_df: pd.DataFrame,
        inner_val_df: pd.DataFrame,
        *,
        feature_cols: list[str] | None = None,
        checkpoint_dir: str | Path | None = None,
        keep_last_epochs: int = 5,
    ) -> PyTorchMLPRanker:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.feature_cols_ = list(feature_cols) if feature_cols is not None else select_feature_columns(inner_train_df)

        # Sort strictly by user_idx for contiguous query groups
        tr_s = inner_train_df.sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)
        va_s = inner_val_df.sort_values(["user_idx", "item_idx"], kind="mergesort").reset_index(drop=True)

        # Fit scaler STRICTLY on inner_train rows ONLY!
        scaler = MetaFeatureScaler(self.feature_cols_).fit(tr_s, part_label="inner_train")
        self.scaler_ = scaler

        x_tr_np = scaler.transform(tr_s)
        y_tr_np = tr_s[self.label_col].to_numpy(dtype=np.float32)
        u_tr_np = tr_s["user_idx"].to_numpy(dtype=np.int32)
        tr_starts, tr_ends = _group_bounds(u_tr_np)

        x_va_np = scaler.transform(va_s)
        y_va_np = va_s[self.label_col].to_numpy(dtype=np.float32)
        i_va_np = va_s["item_idx"].to_numpy(dtype=np.int32)
        u_va_np = va_s["user_idx"].to_numpy(dtype=np.int32)
        va_starts, va_ends = _group_bounds(u_va_np)

        x_tr_t = torch.from_numpy(x_tr_np)
        y_tr_t = torch.from_numpy(y_tr_np)
        x_va_t = torch.from_numpy(x_va_np)

        net = MLPRankerNet(len(self.feature_cols_), hidden_sizes=self.hidden_sizes, dropout=self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        ckpt = CheckpointManager(checkpoint_dir, keep_last=keep_last_epochs, fmt="pt") if checkpoint_dir else None
        start_epoch = 1
        best_ndcg = -1.0
        best_ep = 0
        best_state: dict[str, Any] | None = None
        no_improve = 0
        history: list[dict[str, float]] = []

        # Seamless resume from newest valid epoch checkpoint (keeps 5 latest!)
        if ckpt is not None:
            resumed = ckpt.load_latest_epoch()
            if resumed is not None:
                last_ep, st, met = resumed
                net.load_state_dict(st["model"])
                opt.load_state_dict(st["optimizer"])
                best_ndcg = float(st.get("best_ndcg", -1.0))
                best_ep = int(st.get("best_ep", last_ep))
                no_improve = int(st.get("no_improve", 0))
                history = list(st.get("history", []))
                start_epoch = last_ep + 1
                best_loaded = ckpt.load_best()
                if best_loaded is not None:
                    best_state = best_loaded[1]["model"]

        n_groups = len(tr_starts)
        rng = np.random.default_rng(self.seed)

        for epoch in range(start_epoch, self.max_epochs + 1):
            t0 = time.perf_counter()
            net.train()
            group_perm = rng.permutation(n_groups)
            total_loss = 0.0
            n_batches = 0

            for g_off in range(0, n_groups, self.users_per_batch):
                g_ids = group_perm[g_off : g_off + self.users_per_batch]
                row_slices = [np.arange(tr_starts[g], tr_ends[g], dtype=np.int64) for g in g_ids]
                sizes = [len(rs) for rs in row_slices]
                idx_flat = np.concatenate(row_slices)
                if idx_flat.size < 2:
                    continue  # BatchNorm1d requires batch >= 2

                xb = x_tr_t[idx_flat]
                yb = y_tr_t[idx_flat]
                opt.zero_grad(set_to_none=True)
                sb = net(xb)

                g_losses: list[torch.Tensor] = []
                cur = 0
                for sz in sizes:
                    sg = sb[cur : cur + sz]
                    yg = yb[cur : cur + sz]
                    cur += sz
                    if self.loss_mode == "listwise":
                        g_losses.append(listwise_softmax_group_loss(sg, yg))
                    else:
                        g_losses.append(bpr_group_loss(sg, yg, max_pairs=64))
                loss = torch.stack(g_losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
                opt.step()
                total_loss += float(loss.detach().item())
                n_batches += 1

            # Evaluate inner validation NDCG@10
            net.eval()
            with torch.no_grad():
                va_preds = net(x_va_t).cpu().numpy().astype(np.float32)
            va_ndcg = _fast_group_ndcg10(va_preds, y_va_np, i_va_np, va_starts, va_ends)
            avg_loss = total_loss / max(1, n_batches)

            is_best = va_ndcg > best_ndcg + 1e-6
            if is_best:
                best_ndcg = va_ndcg
                best_ep = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            ep_rec = {
                "epoch": float(epoch),
                "train_loss": round(avg_loss, 5),
                "inner_val_ndcg@10": round(va_ndcg, 5),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            history.append(ep_rec)

            # Save atomic rolling epoch checkpoint (keeps strictly 5 latest + best.pt!)
            if ckpt is not None:
                ckpt.save_epoch(
                    epoch,
                    {
                        "model": net.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scaler": scaler.state_dict(),
                        "best_ndcg": best_ndcg,
                        "best_ep": best_ep,
                        "no_improve": no_improve,
                        "history": history,
                    },
                    metrics={"train_loss": avg_loss, "inner_val_ndcg@10": va_ndcg},
                    is_best=is_best,
                )

            if no_improve >= self.patience:
                break

        if best_state is None and ckpt is not None:
            best_loaded = ckpt.load_best()
            if best_loaded is not None:
                best_state = best_loaded[1]["model"]
        if best_state is not None:
            net.load_state_dict(best_state)

        self.net_ = net
        self.best_epoch_ = best_ep
        self.best_inner_ndcg10_ = float(best_ndcg)
        self.history_ = history
        return self

    def predict(self, df: pd.DataFrame, *, batch_size: int = 262_144) -> np.ndarray:
        if self.net_ is None or self.scaler_ is None:
            raise RuntimeError("PyTorchMLPRanker must be fitted first.")
        self.net_.eval()
        n = len(df)
        out = np.empty(n, dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n, batch_size):
                e = min(n, s + batch_size)
                xb = self.scaler_.transform(df.iloc[s:e])
                out[s:e] = self.net_(torch.from_numpy(xb)).cpu().numpy().astype(np.float32)
        return out

    def save(self, path: str | Path) -> Path:
        if self.net_ is None or self.scaler_ is None:
            raise RuntimeError("PyTorchMLPRanker must be fitted before save().")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "hidden_sizes": list(self.hidden_sizes),
                    "dropout": self.dropout,
                    "learning_rate": self.learning_rate,
                    "weight_decay": self.weight_decay,
                    "loss_mode": self.loss_mode,
                    "label_col": self.label_col,
                    "seed": self.seed,
                    "best_epoch": self.best_epoch_,
                    "best_inner_ndcg10": self.best_inner_ndcg10_,
                },
                "scaler": self.scaler_.state_dict(),
                "model": self.net_.state_dict(),
                "history": self.history_,
            },
            p,
        )
        meta_p = p.with_suffix(".meta.json")
        meta_p.write_text(
            json.dumps(
                {
                    "hidden_sizes": list(self.hidden_sizes),
                    "dropout": self.dropout,
                    "learning_rate": self.learning_rate,
                    "loss_mode": self.loss_mode,
                    "best_epoch": self.best_epoch_,
                    "best_inner_ndcg10": round(self.best_inner_ndcg10_, 5),
                    "n_features": len(self.feature_cols_),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> PyTorchMLPRanker:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = payload["config"]
        obj = cls(
            hidden_sizes=tuple(cfg["hidden_sizes"]),
            dropout=float(cfg["dropout"]),
            learning_rate=float(cfg["learning_rate"]),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            loss_mode=cfg["loss_mode"],
            label_col=cfg["label_col"],
            seed=int(cfg["seed"]),
        )
        obj.scaler_ = MetaFeatureScaler.from_state_dict(payload["scaler"])
        obj.feature_cols_ = list(obj.scaler_.feature_cols)
        net = MLPRankerNet(len(obj.feature_cols_), hidden_sizes=obj.hidden_sizes, dropout=obj.dropout)
        net.load_state_dict(payload["model"])
        net.eval()
        obj.net_ = net
        obj.best_epoch_ = int(cfg["best_epoch"])
        obj.best_inner_ndcg10_ = float(cfg["best_inner_ndcg10"])
        obj.history_ = list(payload.get("history", []))
        return obj
