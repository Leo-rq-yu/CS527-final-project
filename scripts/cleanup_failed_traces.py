"""Delete traces in a store that have an "error" in metadata.

Use this after a wifi-flaky grid run: the runner persists failed runs (with
metadata.error set) to keep the loop moving, but those slots should be
re-attempted on a stable connection. Deleting them lets the next
`agentdrift run --store <same dir>` re-fill only those slots, since the runner
skips runs only when store.has() returns True.

Usage:
  PYTHONPATH=. python scripts/cleanup_failed_traces.py --store ./traces_gpt5
  PYTHONPATH=. python scripts/cleanup_failed_traces.py --store ./traces_gpt5 --dry-run
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="./traces_gpt5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = Path(args.store)
    if not root.exists():
        print(f"store not found: {root}")
        return 1

    files = list(root.rglob("*.json"))
    bad: list[Path] = []
    by_cfg: Counter = Counter()
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  warn: failed to parse {f}: {e}")
            continue
        meta = data.get("metadata") or {}
        if "error" in meta:
            bad.append(f)
            by_cfg[data.get("configuration_id", "?")] += 1

    print(f"scanned {len(files)} traces in {root}")
    print(f"found {len(bad)} with metadata.error")
    print(f"per-config: {dict(by_cfg)}")

    if not bad:
        return 0

    if args.dry_run:
        print("\n--dry-run: not deleting. Run without --dry-run to delete.")
        return 0

    for f in bad:
        f.unlink()
    print(f"\ndeleted {len(bad)} files. Now re-run agentdrift run with the same args.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
