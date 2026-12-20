"""Local input snapshots, persistent result cache and atomic activation."""

import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("PROPER_DATA", ROOT / "data")).resolve()
for name in ("raw", "processed", "cache"):
    (HOME / name).mkdir(parents=True, exist_ok=True)
lock = threading.RLock()


def db():
    c = sqlite3.connect(HOME / "cache" / "proper.db", timeout=20)
    c.execute("CREATE TABLE IF NOT EXISTS state (k TEXT PRIMARY KEY,v TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY,v TEXT,ts REAL)")
    return c


def digest(b):
    return hashlib.sha256(b).hexdigest()


def record(k, v):
    with db() as c:
        c.execute(
            "INSERT OR REPLACE INTO state VALUES (?,?)",
            (k, json.dumps(v, ensure_ascii=False)),
        )
        c.execute("DELETE FROM cache")


def state(k):
    with db() as c:
        r = c.execute("SELECT v FROM state WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else None


def clear():
    with db() as c:
        c.execute("DELETE FROM cache")


def stats():
    with db() as c:
        return c.execute("SELECT count(*) FROM cache").fetchone()[0]


def cached(key, fn, stamp=False, refresh=False):
    k = digest(json.dumps(key, sort_keys=True, default=str).encode())
    with db() as c:
        a = c.execute("SELECT v,ts FROM cache WHERE k=?", (k,)).fetchone()
        from datetime import datetime

        if a and not refresh:
            val = json.loads(a[0])
            return (
                dict(
                    val,
                    cached=True,
                    calculated=datetime.fromtimestamp(a[1]).isoformat(
                        timespec="seconds"
                    ),
                )
                if stamp
                else val
            )
        v = fn()
        encoded = json.dumps(v, ensure_ascii=False, allow_nan=False)
        c.execute(
            "INSERT OR REPLACE INTO cache VALUES (?,?,?)", (k, encoded, time.time())
        )
        c.execute(
            "DELETE FROM cache WHERE k IN (SELECT k FROM cache ORDER BY ts DESC LIMIT -1 OFFSET 64)"
        )
        return (
            dict(
                v, cached=False, calculated=datetime.now().isoformat(timespec="seconds")
            )
            if stamp
            else v
        )


def store(frame, raw, info):
    key = info["key"]
    if raw:
        (HOME / "raw" / (key + Path(info["name"]).suffix.lower())).write_bytes(raw)
    target = HOME / "processed" / (key + ".parquet")
    temp = target.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(target)
    record("active", info)
