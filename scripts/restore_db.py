"""Verify SHA-256 checksum and restore a gzipped SQLite or PostgreSQL backup."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
from pathlib import Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_backup(archive: Path) -> None:
    sha_file = Path(f"{archive}.sha256")
    if not sha_file.exists():
        raise FileNotFoundError(f"Checksum file missing: {sha_file}")
    expected = sha_file.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha256_file(archive)
    if actual != expected:
        raise ValueError(f"Backup SHA-256 mismatch: expected {expected}, got {actual}")


def restore_database(archive: Path, database_url: str) -> None:
    if not archive.exists():
        raise FileNotFoundError(f"Backup archive not found: {archive}")
    verify_backup(archive)

    if database_url.startswith("sqlite:///"):
        dst_path = Path(database_url.replace("sqlite:///", "", 1))
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_path.with_suffix(dst_path.suffix + ".restore_tmp")
        with gzip.open(archive, "rb") as fin, tmp_dst.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        tmp_dst.replace(dst_path)
    elif database_url.startswith(("postgresql://", "postgresql+psycopg://", "postgres://")):
        pg_url = database_url.replace("postgresql+psycopg://", "postgresql://", 1)
        if shutil.which("psql") is None:
            raise RuntimeError("psql not found on PATH.")
        with gzip.open(archive, "rb") as fin:
            sql_bytes = fin.read()
        subprocess.run(["psql", pg_url], input=sql_bytes, check=True)
    else:
        raise ValueError(f"Unsupported database URL scheme: {database_url.split('://', 1)[0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & restore a gzipped DB backup.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", "sqlite:///./app_dev.db"))
    args = parser.parse_args()
    restore_database(args.archive, args.database_url)
    print(f"Restored {args.archive} -> {args.database_url.split('://', 1)[0]} target")


if __name__ == "__main__":
    main()
