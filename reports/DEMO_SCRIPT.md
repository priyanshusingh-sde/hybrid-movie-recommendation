# Live Demo Script (6 Minutes) + Offline Backup Plan

## Pre-Demo Checklist (T − 5 min)
1. Start API: `uvicorn app.backend.main:app --host 127.0.0.1 --port 8000` (verify `curl http://127.0.0.1:8000/health` returns `model_loaded: true`).
2. Start Web: `npm --prefix app/frontend run dev` (or `Push-Location app/frontend; npm run dev`) → `http://localhost:5173`.
3. Open **Offline Backup** in a second tab: `reports/offline_demo_backup.html` (zero network/server required).
4. Optional backup #2: `notebooks/demo.ipynb` (ML-100K v0.1 top-10 with reasons).

---

## Timed Walkthrough

| Time | Screen / Action | What to Say |
| --- | --- | --- |
| `0:00–0:45` | **Sign Up** (`/auth`) | Register a brand-new user. Emphasize: *"App accounts are disjoint from MovieLens IDs, hashed with Argon2id, expiring JWT."* |
| `0:45–1:45` | **Onboarding** (`/onboarding`) | Rate **10 starter movies with half stars** (`4.5★`, `2.0★`, etc.). Show live progress bar (`10 / 10`). Mention *"Skip & pick genres"* fallback for zero-rating users. |
| `1:45–2:45` | **Home + Why This Movie** (`/`) | Point out live latency (`~267 ms` mean over 27,278 movies). Click **"Why this movie"** on #1 pick: show **3 truthful reasons** (closest liked movie + cosine, shared genres/tags, real TreeSHAP signal). Note generated SVG title cards — zero TMDb assets. |
| `2:45–3:30` | **Feedback + Discovery Slider + Mood + Surprise Me** | Click **Discovery slider (MMR λ=0.70)** (*Evaluated* badge) → show list diversify. Click **"Seen it"** or **"Not interested"** → movie disappears immediately on refresh. Click **"Surprise me"** (*Demo-only* badge) → long-tail pick with popularity percentile. |
| `3:30–4:15` | **Search — Describe a Vibe** (`/search`) | Switch to natural-language tab, search `"slow-burn space mystery"` (*Demo-only* badge). Mention `all-MiniLM-L6-v2` with transparent encoder readout. |
| `4:15–5:00` | **Group + Taste Profile** (`/group`, `/profile`) | Show **2–4 people** Average vs. Least-Misery side by side. Open **Taste Profile** showing genre mix, favorite eras, and JSD/year taste-drift detector. |
| `5:00–6:00` | **Models, Trends & Privacy/About** (`/admin`, `/trends`, `/about`) | Show verified side-by-side `test_s10k` leaderboard & Holm-Wilcoxon tests (*Evaluated*). End on **Privacy & About**: MovieLens 20M citation (Harper & Konstan, 2015), Wikipedia CC BY-SA 4.0 attribution, and **Delete my account & data** button. |

---

## Recovery Plan If Live Stack Fails
1. **API slow or crashes:** Switch immediately to pre-opened tab **`reports/offline_demo_backup.html`** (real outputs exported from `artifacts/serve/ml-20m_v1.0.0/` — interactive persona switch, *"Why this movie?"* modal, MMR toggle, and verified leaderboard).
2. **Backend OK, frontend issue:** Use Swagger UI at `http://127.0.0.1:8000/docs` or `GET /api/v1/health`, `/api/v1/admin/models`.
3. **Complete laptop reset:** Open `notebooks/demo.ipynb` or `reports/figures/*.png`.
