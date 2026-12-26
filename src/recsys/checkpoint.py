"""Atomic checkpointing & resume helper for multi-stage scripts and epoch-based training.

Design:
- All JSON pointers and checkpoint files are written atomically (temp file + ``os.replace``)
  so an unexpected exit never corrupts the latest saved state.
- Rolling epoch retention defaults to ``keep_last=5``: older ``epoch_XXXX.*`` files are
  pruned automatically after the new checkpoint is safely committed, while ``best.*`` is
  preserved separately.
- Checkpoints live under gitignored ``artifacts/checkpoints/<run_name>/`` by default (Rule 7).
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from recsys.logger import get_logger

logger = get_logger("recsys.checkpoint")

_EPOCH_RE = re.compile(r"^epoch_(\d+)\.(pt|joblib)$")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_obj(path: Path, obj: Any, *, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    if fmt == "pt":
        import torch

        torch.save(obj, tmp)
    elif fmt == "joblib":
        joblib.dump(obj, tmp)
    else:
        raise ValueError(f"Unsupported checkpoint format '{fmt}'. Use 'joblib' or 'pt'.")
    os.replace(tmp, path)


def _load_obj(path: Path, *, fmt: str) -> Any:
    if fmt == "pt":
        import torch

        return torch.load(path, map_location="cpu", weights_only=False)
    if fmt == "joblib":
        return joblib.load(path)
    raise ValueError(f"Unsupported checkpoint format '{fmt}'. Use 'joblib' or 'pt'.")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CheckpointManager:
    """Manage resumable pipeline stages and rolling latest-N epoch checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        keep_last: int = 5,
        fmt: str = "joblib",
    ) -> None:
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1.")
        if fmt not in {"joblib", "pt"}:
            raise ValueError(f"Unsupported checkpoint format '{fmt}'. Use 'joblib' or 'pt'.")
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = int(keep_last)
        self.fmt = fmt
        self.state_path = self.dir / "state.json"
        self.latest_path = self.dir / "latest.json"

    # ------------------------------------------------------------------
    # Rolling epoch checkpoints (default: keep 5 latest)
    # ------------------------------------------------------------------
    def _list_epoch_files(self) -> list[tuple[int, Path]]:
        found: list[tuple[int, Path]] = []
        for entry in self.dir.iterdir():
            if not entry.is_file():
                continue
            match = _EPOCH_RE.match(entry.name)
            if match:
                found.append((int(match.group(1)), entry))
        found.sort(key=lambda pair: pair[0])
        return found

    def save_epoch(
        self,
        epoch: int,
        state: dict[str, Any],
        *,
        metrics: dict[str, float] | None = None,
        is_best: bool = False,
    ) -> Path:
        """Atomically save ``epoch_XXXX.<fmt>``, update ``latest.json``, and prune older epochs."""
        ep = int(epoch)
        filename = f"epoch_{ep:04d}.{self.fmt}"
        ckpt_path = self.dir / filename
        payload = {
            "epoch": ep,
            "saved_at_utc": _utc_now(),
            "metrics": dict(metrics or {}),
            "state": state,
        }
        _atomic_save_obj(ckpt_path, payload, fmt=self.fmt)

        if is_best:
            best_path = self.dir / f"best.{self.fmt}"
            _atomic_save_obj(best_path, payload, fmt=self.fmt)

        pointer = {
            "epoch": ep,
            "filename": filename,
            "fmt": self.fmt,
            "saved_at_utc": payload["saved_at_utc"],
            "metrics": payload["metrics"],
            "is_best": bool(is_best),
        }
        _atomic_write_json(self.latest_path, pointer)
        self._prune_old_epochs()
        return ckpt_path

    def _prune_old_epochs(self) -> list[Path]:
        epochs = self._list_epoch_files()
        removed: list[Path] = []
        if len(epochs) > self.keep_last:
            for _, old_path in epochs[: len(epochs) - self.keep_last]:
                try:
                    old_path.unlink()
                    removed.append(old_path)
                except OSError as exc:
                    logger.warning("Could not remove old checkpoint %s: %s", old_path, exc)
        return removed

    def latest_epoch_info(self) -> dict[str, Any] | None:
        """Return metadata for the latest valid epoch checkpoint, or ``None``."""
        if self.latest_path.exists():
            try:
                info = json.loads(self.latest_path.read_text(encoding="utf-8"))
                candidate = self.dir / str(info.get("filename", ""))
                if candidate.exists():
                    return info
            except Exception as exc:  # noqa: BLE001
                logger.warning("Ignoring unreadable latest.json (%s); scanning epoch files.", exc)

        epochs = self._list_epoch_files()
        if not epochs:
            return None
        ep, path = epochs[-1]
        return {
            "epoch": ep,
            "filename": path.name,
            "fmt": path.suffix.lstrip("."),
            "saved_at_utc": None,
            "metrics": {},
        }

    def load_latest_epoch(self) -> tuple[int, dict[str, Any], dict[str, float]] | None:
        """Load ``(epoch, state, metrics)`` from the newest valid epoch checkpoint."""
        # Try newest-to-oldest so a rare corrupt latest file falls back cleanly
        candidates: list[tuple[int, Path, str]] = []
        info = self.latest_epoch_info()
        if info is not None:
            p = self.dir / str(info["filename"])
            if p.exists():
                candidates.append((int(info["epoch"]), p, str(info.get("fmt") or self.fmt)))
        for ep, p in reversed(self._list_epoch_files()):
            if all(p != c[1] for c in candidates):
                candidates.append((ep, p, p.suffix.lstrip(".")))

        for ep, path, fmt in candidates:
            try:
                payload = _load_obj(path, fmt=fmt)
                return (
                    int(payload.get("epoch", ep)),
                    payload["state"],
                    dict(payload.get("metrics", {})),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed loading checkpoint %s (%s); trying older.", path, exc)
        return None

    def load_best(self) -> tuple[int, dict[str, Any], dict[str, float]] | None:
        """Load ``best.<fmt>`` if saved."""
        best_path = self.dir / f"best.{self.fmt}"
        if not best_path.exists():
            return None
        payload = _load_obj(best_path, fmt=self.fmt)
        return (
            int(payload["epoch"]),
            payload["state"],
            dict(payload.get("metrics", {})),
        )

    def saved_epochs(self) -> list[int]:
        return [ep for ep, _ in self._list_epoch_files()]

    # ------------------------------------------------------------------
    # Stage / milestone resume tracking (non-epoch pipelines)
    # ------------------------------------------------------------------
    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"stages": {}, "updated_at_utc": None}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ignoring unreadable state.json (%s); starting fresh dict.", exc)
            return {"stages": {}, "updated_at_utc": None}

    def save_stage(self, stage_name: str, payload: dict[str, Any] | None = None) -> None:
        """Record a completed pipeline stage atomically for instant resume."""
        doc = self._read_state()
        stages = doc.setdefault("stages", {})
        stages[stage_name] = {
            "completed_at_utc": _utc_now(),
            "payload": dict(payload or {}),
        }
        doc["updated_at_utc"] = _utc_now()
        _atomic_write_json(self.state_path, doc)

    def is_stage_done(self, stage_name: str) -> bool:
        return stage_name in self._read_state().get("stages", {})

    def load_stage(self, stage_name: str) -> dict[str, Any] | None:
        entry = self._read_state().get("stages", {}).get(stage_name)
        return None if entry is None else dict(entry.get("payload", {}))

    def completed_stages(self) -> list[str]:
        return list(self._read_state().get("stages", {}).keys())
