# Operations Runbook — Hybrid Movie Recommendation Engine (HMR)

> Complete guide to running, verifying, backing up, and troubleshooting the containerized stack (`db` + `api` + `web`) on a **second laptop** — without shipping raw MovieLens data or secrets in Git or Docker images.

---

## 1. Fresh Setup on a Second Laptop (`docker compose up`)

### Prerequisites
- Docker Engine / Docker Desktop with `docker compose` v2+
- Git
- The pre-exported **versioned serving bundle** (`artifacts/serve/ml-20m_v1.0.0/`, **`~91 MB`** — contains NO raw ratings or 138k-user training matrices)

### Step 1 — Clone & configure environment
```bash
git clone https://github.com/priyanshusingh-sde/hybrid-movie-recommendation.git
cd hybrid-movie-recommendation
cp .env.example .env
```

Generate strong secrets in `.env` (never commit `.env`!):
```bash
# macOS / Linux / Git Bash
python3 -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_urlsafe(48))"
python3 -c "import secrets; print('POSTGRES_PASSWORD=' + secrets.token_urlsafe(24))"
```
Update `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, and `CORS_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`) inside `.env`.

### Step 2 — Place & verify the versioned model bundle
Copy the exported serving bundle directory onto the second laptop at:
```text
artifacts/serve/ml-20m_v1.0.0/
```
Verify every file matches its SHA-256 checksum recorded in `manifest.json`:
```bash
python3 -c "
from recsys.serve import load_serving_bundle
b = load_serving_bundle('artifacts/serve/ml-20m_v1.0.0', require_no_demographics=True, verify_hashes=True)
print('Verified:', b.dataset_name, b.bundle_version, b.n_items, 'items,', b.active_model_file)
"
```
> **Optional (rebuild bundle from raw MovieLens 20M instead of copying):**
> Place MovieLens 20M zips under `data/raw/ml-20m/`, run the data/split/model scripts, then run:
> ```bash
> python reports/export_serve_bundle_ml20m.py
> ```
> Raw files stay strictly local (`.gitignore` + `.dockerignore` block them from Git and Docker images).

### Step 3 — Start the stack
```bash
docker compose up --build -d
docker compose ps
```
On start-up, the `api` container automatically:
1. Waits for `db` (`pg_isready` healthy)
2. Runs `alembic -c app/backend/alembic.ini upgrade head`
3. Runs `python -m app.backend.seed` (idempotently seeds the `movies` table from the mounted serving bundle)
4. Starts `uvicorn app.backend.main:app`

### Step 4 — Verify live health & docs
- Web UI: `http://localhost:5173`
- API health check: `curl http://localhost:8000/health` (expect `{"status":"ok","database_ok":true,"model_loaded":true,...}`)
- OpenAPI docs: `http://localhost:8000/docs`
- Feature flags: `curl http://localhost:8000/api/v1/features`

---

## 2. Optional Demo User Seed
To avoid committing default credentials, `seed.py` creates a demo user **only** when explicitly enabled via env:
```bash
SEED_DEMO_USER=true DEMO_USER_EMAIL=demo@example.com DEMO_USER_PASSWORD='YourStrongPassword!' \
  docker compose exec api python -m app.backend.seed
```

---

## 3. Request Logging & Observability
Every HTTP request logs a single structured JSON line (`event="http_request"`, `request_id`, `method`, `path`, `status_code`, `latency_ms`, `client_ip`) and returns header `X-Request-ID`.
`Authorization` headers, cookies, passwords, and request bodies are **never logged**.

```bash
docker compose logs -f api
docker compose logs -f web
```

---

## 4. Database Backups & Restore Drill

### SQLite (local dev)
```bash
python scripts/backup_db.py --database-url sqlite:///./app_dev.db --out-dir backups --keep-last 7
python scripts/restore_db.py backups/hmr_sqlite_<TIMESTAMP>.db.gz --database-url sqlite:///./app_dev.db
```

### PostgreSQL (Docker Compose)
```bash
# Backup (writes gzipped SQL + SHA-256 checksum inside ./backups)
docker compose exec -T db pg_dump --no-owner --no-privileges -U "$POSTGRES_USER" "$POSTGRES_DB" | gzip > backups/hmr_pg_$(date -u +%Y%m%dT%H%M%SZ).sql.gz
sha256sum backups/hmr_pg_*.sql.gz > backups/latest.sha256

# Restore
gunzip -c backups/hmr_pg_<TIMESTAMP>.sql.gz | docker compose exec -T db psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"
```

---

## 5. Security & Data-Hygiene Checklist
- **No raw MovieLens data in Git or images:** enforced by `.gitignore`, `.dockerignore`, and CI job `secret-and-data-guard`.
- **No model binaries baked into images:** `artifacts/serve/` is mounted read-only (`:ro`).
- **Non-root API container:** runs as `appuser` (UID `10001`).
- **Secrets from env only:** `JWT_SECRET_KEY` and `POSTGRES_PASSWORD` injected via `.env` / orchestrator; API refuses to boot in `APP_ENV=production` without `JWT_SECRET_KEY`.
- **Dependency scans:** `pip-audit` and `npm audit --audit-level=high` run in GitHub Actions (`.github/workflows/ci.yml`).
- **Account deletion:** users can permanently delete their account and all associated rows via `DELETE /api/v1/auth/me` or the Privacy & About screen.

---

## 6. Troubleshooting
| Symptom | Fix |
| --- | --- |
| `model_loaded: false` / `503` on recommendations | Confirm `./artifacts/serve/ml-20m_v1.0.0/manifest.json` exists on the host and `SERVE_BUNDLE_NAME` in `.env` matches the directory name. |
| `JWT_SECRET_KEY` error on startup | Set a random 32+ char `JWT_SECRET_KEY` in `.env` (required when `APP_ENV=production`). |
| LightGBM `libgomp.so.1` missing | Already installed in `app/backend/Dockerfile`; outside Docker install `libgomp1` (Debian/Ubuntu) or `libomp` (macOS). |
| CORS error from browser | Add the exact frontend origin to `CORS_ORIGINS` in `.env` (comma-separated, no trailing slash). |
| Want to disable an optional feature | Set `FEATURE_<NAME>=false` in `.env` and restart `api` (`docker compose restart api`). |
| Roll back schema migration | `docker compose exec api alembic -c app/backend/alembic.ini downgrade -1`. |
