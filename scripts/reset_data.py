"""Reset all case, video, face, search, job, and Milvus Lite data while preserving login credentials.

Preserved tables:
  - user
  - user_preference
  - password_reset_request
  - atm
  - audit_event

Cleared tables:
  - search_hit, search, video_face_search
  - reconstruction, enhancement, candidate, template, face
  - behaviour_event, person_profile, episode, transaction
  - track, clip, export, job, case_member, case

Cleared folders:
  - data/cases/
  - data/face_search/
  - data/tmp/
  - data/milvus/

Usage (stop FastAPI first):
    .venv\\Scripts\\python.exe scripts\\reset_data.py
    .venv\\Scripts\\python.exe scripts\\reset_data.py --yes --stop-milvus
    .venv\\Scripts\\python.exe scripts\\reset_data.py --backup
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "atmcctv.db"

# Ordered child-first so foreign key constraints are respected.
TABLES_TO_CLEAR = [
    "search_hit",
    "search",
    "video_face_search",
    "reconstruction",
    "enhancement",
    "candidate",
    "template",
    "face",
    "behaviour_event",
    "person_profile",
    "episode",
    "transaction",
    "track",
    "clip",
    "export",
    "job",
    "case_member",
    "case",
]

DIRS_TO_CLEAR = ["cases", "face_search", "tmp", "milvus"]


def _force_writable(func, path, _exc) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def _stop_milvus_windows() -> None:
    if os.name != "nt":
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", "milvus-lite.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        time.sleep(1.0)
    except Exception:
        pass


def backup_db() -> Path:
    dst = DATA_DIR / f"_backup_{datetime.now():%Y%m%d_%H%M%S}"
    dst.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        src = sqlite3.connect(DB_PATH)
        out = sqlite3.connect(dst / "atmcctv.db")
        src.backup(out)
        out.close()
        src.close()
    for name in ("cases", "face_search"):
        p = DATA_DIR / name
        if p.exists():
            shutil.copytree(p, dst / name)
    return dst


def clear_sqlite() -> None:
    if not DB_PATH.exists():
        print(f"SQLite DB not found at {DB_PATH}; skipping SQLite clear.")
        return
    conn = sqlite3.connect(DB_PATH, timeout=15)
    try:
        existing = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        with conn:
            conn.execute("PRAGMA foreign_keys = OFF")
            for tbl in TABLES_TO_CLEAR:
                if tbl not in existing:
                    continue
                n = conn.execute(f'DELETE FROM "{tbl}"').rowcount
                print(f"  {n:6d} rows deleted from {tbl}")
            # Reset SQLite AUTOINCREMENT sequences for cleared tables if present.
            if "sqlite_sequence" in existing:
                placeholders = ",".join("?" for _ in TABLES_TO_CLEAR)
                conn.execute(
                    f"DELETE FROM sqlite_sequence WHERE name IN ({placeholders})",
                    TABLES_TO_CLEAR,
                )
            conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        users = conn.execute('SELECT COUNT(*) FROM "user"').fetchone()[0] if "user" in existing else 0
        print(f"Preserved {users} user account(s), ATMs, and audit_event log.")
    finally:
        conn.close()


def clear_dirs(stop_milvus: bool) -> None:
    if stop_milvus:
        _stop_milvus_windows()
    for name in DIRS_TO_CLEAR:
        target = DATA_DIR / name
        if not target.exists():
            continue
        try:
            shutil.rmtree(target, onerror=_force_writable)
            print(f"  Removed {target}")
        except PermissionError as e:
            print(f"  ERROR: Could not remove {target} ({e}).")
            if name == "milvus":
                print("         Stop milvus-lite.exe first (or re-run with --stop-milvus).")
            sys.exit(1)
        except OSError as e:
            print(f"  ERROR: Could not remove {target} ({e}).")
            if name == "milvus":
                print("         Stop milvus-lite.exe first (or re-run with --stop-milvus).")
            sys.exit(1)


def main() -> int:
    ap = argparse.ArgumentParser(description="Clear SQLite + Milvus data while preserving login credentials.")
    ap.add_argument("--yes", "-y", action="store_true", help="Skip confirmation prompt.")
    ap.add_argument("--backup", action="store_true", help="Create a backup under data/_backup_<timestamp>/ first.")
    ap.add_argument("--stop-milvus", action="store_true", help="Stop milvus-lite.exe on Windows before deleting data/milvus.")
    args = ap.parse_args()

    if not args.yes:
        reply = input(
            "This will DELETE all cases, videos, tracks, faces, searches, jobs, and Milvus vectors\n"
            "(users/logins, ATMs, and audit log will be KEPT). Type 'yes' to continue: "
        ).strip().lower()
        if reply != "yes":
            print("Cancelled.")
            return 0

    if args.backup:
        dst = backup_db()
        print(f"Backup created at {dst}")

    print("Clearing SQLite tables...")
    clear_sqlite()
    print("Clearing data folders (including Milvus Lite)...")
    clear_dirs(stop_milvus=args.stop_milvus)
    print("Done! Restart start_local_pc.bat to bring Milvus Lite and FastAPI back up cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
