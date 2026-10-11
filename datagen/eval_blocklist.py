"""Blocklist of evaluation problems, for decontaminating the official pools.

    python3 datagen/eval_blocklist.py     # self-check + scale

WHY THIS EXISTS -- the OFFICIAL pool itself contains evaluation problems
    They sit in `data_source == math_dapo_boxed`, i.e. inside the official
    DAPO-Math-17k pool, and include an AIME26 problem. Nothing upstream
    filters them.

    This module turns that into a filter: every problem whose normalised text
    matches ANY evaluation problem is removed from the pools BEFORE drawing.
    The cost is a handful of problems out of a 17917-problem maths pool; the
    number removed per pool is recorded in the built manifest.

WHAT IS AND IS NOT GUARANTEED
    Matching is exact on `norm_problem` (lowercase, strip every non-alphanumeric)
    -- the same normalisation used throughout datagen/. It catches reuse and
    light reformatting. It does NOT catch paraphrase. This is a lower bound on
    contamination, and every report that uses it says so.

    The filter is deliberately applied to the POOLS rather than to the finished
    rows. Filtering afterwards would leave a hole that the row-count solver has
    already committed to filling, and the builder would have to either come up
    short or silently reuse a problem.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paths  # noqa: E402
from source_pools import norm_problem  # noqa: E402

# ---------------------------------------------------------------------------
#  HOW THE BLOCKLIST TRAVELS
#
#  The thirteen benchmarks are NOT shipped. What ships is one file of
#  sha256(normalised problem text) -> which set it came from
#  (config/eval_blocklist.json, ~200 KB).
#
#  This is not a shortcut, it is the only form that is both portable and
#  redistribution-free: the filter's sole operation is an exact lookup of the
#  normalised text, so hashing both sides leaves the decision bit-for-bit
#  identical, while a one-way hash carries none of the benchmarks' content.
#  Seven of the thirteen are not in the public Open-MOPD release, so keeping the
#  file-reading version would have made the generator unrunnable elsewhere --
#  and a blocklist that quietly covers fewer sets than it claims is precisely
#  the failure this module exists to prevent.
# ---------------------------------------------------------------------------
_HASH_LEN = 24


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_LEN]


def build_blocklist(path: str | None = None
                    ) -> tuple[dict[str, str], dict[str, int]]:
    """Load the shipped blocklist: hashed problem -> eval set it came from.

    Returns (blocklist, per_set_counts), the same shape the file-reading
    version returned, so the callers below are unchanged.
    """
    path = path or paths.blocklist_json()
    if not os.path.exists(path):
        raise SystemExit(
            f"eval blocklist missing at {path}. Refusing to build a dataset "
            f"without decontamination: eval problems would leak into training "
            f"and every benchmark number afterwards would be worthless.")
    with open(path) as f:
        doc = json.load(f)
    block, counts = doc["block"], doc["counts"]
    if not block or not counts:
        raise SystemExit(f"{path} carries no blocklist entries")
    return block, counts


def filter_pool(problems, block: dict[str, str], stats) -> list:
    """Drop pool problems that appear in any eval set. Counted per set."""
    out = []
    for sp in problems:
        hit = block.get(_digest(norm_problem(sp.bare)))
        if hit:
            stats[f"decontaminated:{hit}"] += 1
            continue
        out.append(sp)
    return out


def filter_if_rows(if_rows, block: dict[str, str], stats) -> list:
    """Same, for the verbatim pure-IF rows (keyed on their user turn)."""
    out = []
    for r in if_rows:
        hit = block.get(_digest(norm_problem(r["extra_info"].get("raw_prompt") or "")))
        if hit:
            stats[f"decontaminated:{hit}"] += 1
            continue
        out.append(r)
    return out


def _selfcheck() -> int:
    """Measure how much of the official pool each eval set actually removes."""
    import collections
    from source_pools import load_pools

    print("=== eval_blocklist self-check ===")
    block, counts = build_blocklist()
    print(f"  blocked sets: {len(counts)}")
    for name, n in counts.items():
        print(f"    {name:18}{n:>7} problems")
    print(f"  blocklist: {len(block)} distinct normalised texts")

    print("\n  loading official pools (this reads the 892 MB mix)...")
    pools = load_pools(keep_if_rows=True)
    stats: collections.Counter = collections.Counter()
    math_kept = filter_pool(pools.math, block, stats)
    code_kept = filter_pool(pools.code, block, stats)
    if_kept = filter_if_rows(pools.if_rows, block, stats)

    print(f"\n  {'pool':8}{'before':>9}{'after':>9}{'removed':>9}")
    for name, before, after in (("math", pools.math, math_kept),
                                ("code", pools.code, code_kept),
                                ("if", pools.if_rows, if_kept)):
        print(f"  {name:8}{len(before):>9}{len(after):>9}"
              f"{len(before) - len(after):>9}")

    print("\n  🔴 contaminated problems found INSIDE the official pools:")
    if stats:
        for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
            print(f"    {k:34}{v:>6}")
        print("\n  These are defects of the shared source pool, not of any "
              "builder.\n  Every Official* dataset draws from here, so any "
              "redraw can hit them.")
    else:
        print("    none -- pools are already clean under this normalisation")

    print()
    print("  OK: blocklist built and measured")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
