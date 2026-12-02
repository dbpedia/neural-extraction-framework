#!/usr/bin/env python3
"""Build the rd:* comma-compound redirect aliases from the DBpedia redirects dump.

    key:   rd:<alias local name>    value: <canonical target local name>

Only aliases whose local name contains a comma are stored, e.g.
    rd:Gujarat,_India -> Gujarat

These keys are read by the pipeline's CANONICALIZE_COMMA_COMPOUNDS emission
rule, which only ever looks up names containing a comma. Both names are
percent-decoded, exactly as build_index.py stores sf:* candidates, so a name
emitted by the pipeline matches its key.

Run after build_index.py (any order works; nothing else reads rd:*). Idempotent:
SET overwrites a key with the same value on re-runs.
"""
import argparse

import redis
from tqdm import tqdm

from build_index import REDIRECT_RE, find_dump, local_name, open_dump

REDIS_PORT = 6380
BATCH = 10_000


def parse_comma_alias(line: str):
    """(alias, target) for a redirect whose alias contains a comma, else None."""
    m = REDIRECT_RE.match(line)
    if not m:
        return None
    alias, target = local_name(m.group(1)), local_name(m.group(2))
    if not alias or not target or "," not in alias or alias == target:
        return None
    return alias, target


def build(r: redis.Redis, path: str, limit: int | None = None) -> tuple[int, int]:
    """Stream the redirects dump into rd:* keys. Returns (lines_read, keys_written)."""
    lines = written = 0
    pipe = r.pipeline(transaction=False)
    pending = 0
    with open_dump(path) as f:
        for line in tqdm(f, desc="rd:* comma aliases", unit=" lines", unit_scale=True):
            lines += 1
            parsed = parse_comma_alias(line)
            if parsed:
                alias, target = parsed
                pipe.set(f"rd:{alias}", target)
                pending += 1
                written += 1
                if pending >= BATCH:
                    pipe.execute()
                    pending = 0
            if limit is not None and lines >= limit:
                break
    if pending:
        pipe.execute()
    return lines, written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=REDIS_PORT)
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="only process the first N lines of the dump (for testing)")
    args = ap.parse_args()

    r = redis.Redis(port=args.port, decode_responses=True)
    r.ping()
    path = find_dump("redirects_lang=en")
    lines, written = build(r, path, args.limit)
    print(f"{lines:,} lines read, {written:,} rd:* keys written")


if __name__ == "__main__":
    main()
