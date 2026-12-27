"""Ops, backup/restore, request-logging, dockerignore, and secret-hygiene tests."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.settings import Settings
from recsys.serve import load_serving_bundle
from scripts.backup_db import backup_database
from scripts.restore_db import restore_database
from tests.test_serve_bundle import _build_fixture_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestOpsAndSecurity(unittest.TestCase):
    def test_request_logging_sets_request_id_and_omits_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bdir, _, _, _, _ = _build_fixture_bundle(tmp)
            bundle = load_serving_bundle(bdir)
            settings = Settings(
                database_url=f"sqlite:///{(tmp / 'log.db').as_posix()}",
                jwt_secret_key="test-logging-secret-key-at-least-32-characters!!",
                jwt_algorithm="HS256",
                jwt_expire_minutes=60,
                cors_origins=("http://localhost:5173",),
                serve_bundle_dir=bdir,
                overviews_parquet=tmp / "missing.parquet",
                eda_stats_json=REPO_ROOT / "reports" / "eda_stats.json",
                rate_limit_per_minute=200,
                auth_rate_limit_per_minute=50,
                auto_seed_movies=True,
                require_no_demographics=True,
                app_env="test",
            )
            app = create_app(settings=settings, bundle_override=bundle)
            from app.backend import logging_mw

            req_logger = logging_mw.logger
            old_level = req_logger.level
            req_logger.setLevel(logging.INFO)
            records: list[str] = []

            class _Cap(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    records.append(record.getMessage())

            cap = _Cap()
            req_logger.addHandler(cap)
            try:
                with TestClient(app) as client:
                    res = client.get(
                        "/health",
                        headers={"Authorization": "Bearer SUPER_SECRET_TOKEN_XYZ"},
                    )
                    self.assertEqual(res.status_code, 200)
                    self.assertIn("x-request-id", res.headers)
            finally:
                req_logger.removeHandler(cap)
                req_logger.setLevel(old_level)

            self.assertGreaterEqual(len(records), 1)
            payload = json.loads(records[-1])
            self.assertEqual(payload["event"], "http_request")
            self.assertEqual(payload["path"], "/health")
            self.assertIn("latency_ms", payload)
            self.assertNotIn("SUPER_SECRET_TOKEN_XYZ", records[-1])
            self.assertNotIn("authorization", records[-1].lower())

    def test_sqlite_backup_and_restore_roundtrip_and_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src_db = tmp / "source.db"
            conn = sqlite3.connect(str(src_db))
            conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)")
            conn.execute("INSERT INTO items (name) VALUES ('Matrix')")
            conn.commit()
            conn.close()

            bdir = tmp / "backups"
            arc = backup_database(f"sqlite:///{src_db.as_posix()}", bdir, keep_last=2)
            self.assertTrue(arc.exists())
            self.assertTrue(Path(f"{arc}.sha256").exists())

            dst_db = tmp / "restored.db"
            restore_database(arc, f"sqlite:///{dst_db.as_posix()}")
            conn2 = sqlite3.connect(str(dst_db))
            rows = conn2.execute("SELECT name FROM items").fetchall()
            conn2.close()
            self.assertEqual(rows, [("Matrix",)])

            # Tampered backup must be rejected by SHA-256 verification
            arc.write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                restore_database(arc, f"sqlite:///{dst_db.as_posix()}")

    def test_dockerignore_excludes_raw_data_secrets_and_artifacts(self) -> None:
        di = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
        for line in ("data/", "artifacts/", ".env", "*.parquet", "*.npy", "*.npz", "*.joblib"):
            self.assertIn(line, di, f".dockerignore missing required exclusion: {line}")

    def test_no_secrets_or_raw_data_in_git_tracked_files(self) -> None:
        res = subprocess.run(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = [l.strip() for l in res.stdout.splitlines() if l.strip()]
        forbidden_ext = {".parquet", ".npy", ".npz", ".joblib", ".pkl", ".pt", ".pth", ".db", ".sqlite", ".zip"}
        bad_data = [
            f for f in tracked
            if Path(f).suffix.lower() in forbidden_ext
        ]
        self.assertEqual(bad_data, [], f"Forbidden data/binary files tracked in Git: {bad_data}")

        secret_re = re.compile(
            r"(AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}|sk-[A-Za-z0-9]{32,})"
        )
        leaks = []
        for f in tracked:
            p = REPO_ROOT / f
            if not p.is_file() or p.suffix.lower() not in {".py", ".ts", ".tsx", ".js", ".yml", ".yaml", ".md", ".txt", ".json", ".toml", ".example", ".ini", ".conf"}:
                continue
            if p.name == "test_ops_and_security.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if secret_re.search(txt):
                leaks.append(f)
        self.assertEqual(leaks, [], f"Potential secret patterns found in tracked files: {leaks}")


if __name__ == "__main__":
    unittest.main()
