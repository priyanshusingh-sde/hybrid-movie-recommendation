"""Cross-platform hot database backup script (SQLite & PostgreSQL) with SHA-256 + retention.

Usage:
    python scripts/backup_db.py --database-url sqlite:///./app_dev.db --out-dir backups --keep-last 7
    python scripts/backup_db.py --database-url "$DATABASE_URL" --out-dir backups --keep-last 7
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _prune_old(out_dir: Path, prefix: str, keep_last: int) -> list[str]:
    archives = sorted(out_dir.glob(f"{prefix}_*.gz"), key=lambda p: p.name, reverse=True)
    removed: list[str] = []
    for old in archives[keep_last:]:
        old.unlink(missing_ok=True)
        Path(f"{old}.sha256").unlink(missing_ok=True)
        removed.append(old.name)
    return removed


def backup_database(database_url: str, out_dir: Path, *, keep_last: int = 7) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if database_url.startswith("sqlite:///"):
        src_path = Path(database_url.replace("sqlite:///", "", 1))
        if not src_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {src_path}")
        tmp_db = out_dir / f"_tmp_{ts}.db"
        archive = out_dir / f"hmr_sqlite_{ts}.db.gz"
        try:
            src_conn = sqlite3.connect(str(src_path))
            dst_conn = sqlite3.connect(str(tmp_db))
            with dst_conn:
                src_conn.backup(dst_conn)
            src_conn.close()
            dst_conn.close()
            with tmp_db.open("rb") as fin, gzip.open(archive, "wb") as fout:
                shutil.copyfileobj(fin, fout)
        finally:
            tmp_db.unlink(missing_ok=True)
        prefix = "hmr_sqlite"
    elif database_url.startswith(("postgresql://", "postgresql+psycopg://", "postgres://")):
        pg_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        if shutil.which("pg_dump") is None:
            raise RuntimeError("pg_dump not found on PATH. Run inside Postgres container or install postgresql-client.")
        archive = out_dir / f"hmr_pg_{ts}.sql.gz"
        proc = subprocess.run(
            ["pg_dump", "--no-owner", "--no-privileges", pg_url],
            check=True,
            capture_output=True,
        )
        with gzip.open(archive, "wb") as fout:
            fout.write(proc.stdout)
        prefix = "hmr_pg"
    else:
        raise ValueError(f"Unsupported database URL scheme: {database_url.split('://', 1)[0]}")

    digest = _sha256_file(archive)
    Path(f"{archive}.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    _prune_old(out_dir, prefix, max(1, keep_last))
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a verified gzipped DB backup.")
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", "sqlite:///./app_dev.db"))
    parser.add_argument("--out-dir", type=Path, default=Path("backups"))
    parser.add_argument("--keep-last", type=int, default=7)
    args = parser.parse_args()
    arc = backup_database(args.database_url, args.out_dir, keep_last=args.keep_last)
    print(f"Backup created: {arc}")


if __name__ == "__main__":
    main()
