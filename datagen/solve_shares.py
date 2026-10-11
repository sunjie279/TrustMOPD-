"""Solve the six-class row split for MultiCap, matching the stage-1 source set's shares.

    python3 datagen/solve_shares.py
    python3 datagen/solve_shares.py --rows 7458 --n-new 128

WHAT THIS SOLVES, AND WHY IT HAS A SOLUTION AT ALL
    The stage-1 source set carries three row classes (math_if / code_if / pure if).
    MultiCap must carry SIX -- the three single-domain classes, the two IF-combined
    classes, and math_code -- while keeping the official DOMAIN-OCCURRENCE shares
    that stage 1 matches.

    Let a = pure math, b = pure code, c = pure if, d = math_if, e = code_if,
    g = math_code, and N = a+b+c+d+e+g. Counting domain occurrences (the
    official manifest's own unit, one per (row, domain) pair):

        math = a + d + g       code = b + e + g       if = c + d + e
        T    = math + code + if = 2N - (a + b + c)

    🔴 This is the point that makes MultiCap possible where an all-mixed set is
    impossible. `stage1_source_set.py` proves that with p = 0 the IF share of
    an all-mixed dataset is bounded above by exactly 50% (every mixed-capability row
    contributes 1/2 an IF occurrence) while the official target is 52.164%, so
    that system has NO solution. Here three of the six classes are single-domain,
    so `a + b + c` is a free quantity, T is no longer pinned to 2N, and the
    bound does not apply. Concretely: four constraints (three shares, which sum
    to 1 and so give two independent equations, plus the row total) over six
    unknowns leaves two degrees of freedom. Fixing a = b = g = n consumes them.

    Setting if = f*T and summing all six classes gives a single linear solve:

        T = (N - S3) / f        where S3 = a + b + g
        d = m*T - a - g         e = c_share*T - b - g        c = 2N - T - a - b

    So `n` is the only knob, and every class count follows. No search, no
    iteration -- which is why this file is pure arithmetic and has no data
    dependency beyond two manifests.

WHY THE REGRESSION TEST AGAINST STAGE 1 IS THE IMPORTANT PART
    Setting n = 0 must reproduce the stage-1 source set exactly: 2947 / 3892 / 619.
    Stage 1 is built by a different solver (`stage1_source_set.solve_counts`)
    from the same targets, so agreeing with it to the row is evidence
    that this generalisation did not change the meaning of "matching the official
    ratio". A share table that is merely self-consistent proves nothing; one that
    lands on an independently produced known-good answer does. `_selfcheck`
    fails loudly if it drifts.

POOL FEASIBILITY IS CHECKED HERE, NOT AT ASSEMBLY TIME
    Under the chosen design every class draws from the official pools, so the
    binding question is whether 17917 math / 23667 code / 45347 if problems can
    cover the demand with DISTINCT problems. math_code is assembled code-first (a
    code problem plus an algebraic requirement -- see the note in stage2_multicap.py for
    the measurement that rules math-first out), so it spends from the CODE pool:

        math pool demand = a + d          code pool demand = b + e + g
        if   pool demand = c

    Getting this wrong is not a crash, it is silent problem reuse, which inflates
    apparent variety while spending rollout budget twice on one gradient.
"""

from __future__ import annotations

import argparse
import json

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paths  # noqa: E402

OFFICIAL_MANIFEST = paths.source_manifest()

# Only the self-check uses this, to confirm the solver reproduces the stage-1
# counts. Set it to a stage-1 manifest to run that regression; unset, the
# self-check reports the solve and skips the comparison rather than inventing
# numbers to compare against.
A_MANIFEST = os.environ.get("MULTICAP_STAGE1_MANIFEST", "")

CLASSES = ("math", "code", "if", "math_if", "code_if", "math_code")

# Which pool each class spends a distinct problem from. math_code is code-first,
# so it competes with pure code and code_if for the same 23667 problems.
POOL_OF = {
    "math": "math", "math_if": "math",
    "code": "code", "code_if": "code", "math_code": "code",
    "if": "if",
}


def official_shares() -> dict[str, float]:
    """Domain-occurrence shares of the full official mix (86931 rows)."""
    with open(OFFICIAL_MANIFEST) as f:
        counts = json.load(f)["rows_per_domain"]
    total = sum(counts.values())
    return {d: counts[d] / total for d in ("math", "code", "if")}


def official_pool_sizes() -> dict[str, int]:
    with open(OFFICIAL_MANIFEST) as f:
        return dict(json.load(f)["rows_per_domain"])


def solve(rows: int, n_new: int, shares: dict[str, float]) -> dict[str, int]:
    """Row counts for the six classes. See the module docstring for the algebra.

    `n_new` fixes pure math = pure code = math_code = n_new, which uses up both
    degrees of freedom. Fractions are resolved by largest remainder, so the total
    is exactly `rows` rather than drifting by a row or two.
    """
    m, c_share, f = shares["math"], shares["code"], shares["if"]
    a = b = g = n_new
    s3 = a + b + g

    t = (rows - s3) / f
    exact = {
        "math_if": m * t - a - g,
        "code_if": c_share * t - b - g,
        "if": 2 * rows - t - a - b,
    }
    if min(exact.values()) < 0:
        raise SystemExit(
            f"no non-negative solution at rows={rows}, n_new={n_new}: {exact}. "
            f"n_new is too large for these shares -- every extra math_code row "
            f"has to be paid for with pure-IF rows to hold the IF share.")

    counts = {"math": a, "code": b, "math_code": g}
    for k, v in exact.items():
        counts[k] = int(v)
    short = rows - sum(counts.values())
    for k, _ in sorted(exact.items(), key=lambda kv: -(kv[1] % 1)):
        if short <= 0:
            break
        counts[k] += 1
        short -= 1
    if sum(counts.values()) != rows:
        raise SystemExit(
            f"solver produced {sum(counts.values())} rows, not {rows}")
    return {k: counts[k] for k in CLASSES}


def occurrence_shares(counts: dict[str, int]) -> dict[str, float]:
    """Realised domain-occurrence shares for a solved split."""
    math = counts["math"] + counts["math_if"] + counts["math_code"]
    code = counts["code"] + counts["code_if"] + counts["math_code"]
    if_ = counts["if"] + counts["math_if"] + counts["code_if"]
    t = math + code + if_
    return {"math": math / t, "code": code / t, "if": if_ / t,
            "_occurrences": t}


def pool_demand(counts: dict[str, int]) -> dict[str, int]:
    """Distinct problems each official pool must supply."""
    out = {"math": 0, "code": 0, "if": 0}
    for cls, n in counts.items():
        out[POOL_OF[cls]] += n
    return out


# --------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------

def _selfcheck(rows: int, n_new: int) -> int:
    bad: list[str] = []
    shares = official_shares()
    pools = official_pool_sizes()

    print("=== solve_shares self-check ===")
    print(f"  official shares (rl_prompt_mix, 86931 rows): "
          + "  ".join(f"{d}={shares[d]:.6%}" for d in ("math", "code", "if")))
    print(f"  official pools: " + "  ".join(f"{d}={pools[d]}"
                                            for d in ("math", "code", "if")))

    # ---- regression: n_new = 0 must reproduce the stage-1 counts exactly ---
    print("\n  --- regression vs stage 1 (n_new=0) ---")
    a_counts = solve(7458, 0, shares)
    if A_MANIFEST and os.path.exists(A_MANIFEST):
        with open(A_MANIFEST) as f:
            a_man = json.load(f)["solved_counts"]
        want = {"math_if": a_man["math_if"], "code_if": a_man["code_if"],
                "if": a_man["if"]}
        got = {k: a_counts[k] for k in want}
        print(f"    this solver    : {got}")
        print(f"    stage 1 manifest: {want}")
        if got != want:
            bad.append(f"n_new=0 gives {got}, but stage 1 is {want}. The "
                       f"six-class solver must agree with the three-class one.")
        else:
            print("    identical -- the generalisation preserves stage 1's definition")
    else:
        print(f"    n_new=0 solve: {{k: a_counts[k] for k in ('math_if', 'code_if', 'if')}}")
        print("    (set MULTICAP_STAGE1_MANIFEST to a stage-1 manifest.json to "
              "compare)")
    for k in ("math", "code", "math_code"):
        if a_counts[k] != 0:
            bad.append(f"n_new=0 should leave {k}=0, got {a_counts[k]}")

    # ---- the real split --------------------------------------------------
    print(f"\n  --- MultiCap: rows={rows}, n_new={n_new} ---")
    counts = solve(rows, n_new, shares)
    got_sh = occurrence_shares(counts)

    print(f"    {'class':12}{'rows':>7}{'% of rows':>12}")
    for k in CLASSES:
        print(f"    {k:12}{counts[k]:>7}{100 * counts[k] / rows:>11.2f}%")
    print(f"    {'TOTAL':12}{sum(counts.values()):>7}")

    print(f"\n    domain occurrences: {got_sh['_occurrences']}")
    print(f"    {'domain':8}{'realised':>12}{'target':>12}{'error(pp)':>12}")
    worst = 0.0
    for d in ("math", "code", "if"):
        err = 100 * (got_sh[d] - shares[d])
        worst = max(worst, abs(err))
        print(f"    {d:8}{got_sh[d]:>11.4%}{shares[d]:>11.4%}{err:>+11.4f}")
    print(f"    worst error: {worst:.4f}pp")
    # Stage 1's contract is 0.01pp; holding MultiCap to the same bar.
    if worst > 0.01:
        bad.append(f"worst share error {worst:.4f}pp exceeds the 0.01pp "
                   f"contract that the stage-1 source set meets")

    if sum(counts.values()) != rows:
        bad.append("class counts do not sum to the row total")
    if rows % 64:
        print(f"\n    ⚠️  {rows} is not a multiple of 64: drop_last discards "
              f"{rows % 64} rows")
    print(f"    steps per epoch: {rows} // 64 = {rows // 64}")
    if rows // 64 != 116:
        bad.append(f"{rows // 64} steps, not the 116 MultiCap is defined at")

    # ---- every class must be non-empty (the whole point of MultiCap) -----
    empty = [k for k in CLASSES if counts[k] == 0]
    if empty:
        bad.append(f"classes absent: {empty}. MultiCap is defined by having "
                   f"all six present.")
    else:
        print(f"    ✅ all six classes non-empty")

    # ---- pool feasibility, with math_code spending CODE problems ---------
    print(f"\n    --- distinct-problem demand per official pool ---")
    demand = pool_demand(counts)
    print(f"    {'pool':8}{'demand':>9}{'available':>12}{'headroom':>11}")
    for d in ("math", "code", "if"):
        head = pools[d] - demand[d]
        flag = "" if head >= 0 else "   ❌ OVER"
        print(f"    {d:8}{demand[d]:>9}{pools[d]:>12}{head:>11}{flag}")
        if head < 0:
            bad.append(f"{d} pool short by {-head} problems: assembly would "
                       f"have to reuse problems, which spends rollout budget "
                       f"twice on one gradient")
    print(f"    (math_code is code-first, so it draws from the CODE pool)")

    # ---- how far this sits from stage 1, stated rather than left implicit
    print(f"\n    --- row structure vs the stage-1 source set ---")
    print(f"    {'class':12}{'stage1':>9}{'MultiCap':>11}{'delta':>9}")
    for k in CLASSES:
        av = 100 * a_counts[k] / 7458
        fv = 100 * counts[k] / rows
        print(f"    {k:12}{av:>8.1f}%{fv:>10.1f}%{fv - av:>+8.1f}")
    print(f"    🔴 pure IF necessarily rises: it is the only counterweight that "
          f"buys\n       the 52.16% IF share back once non-IF rows are added "
          f"(c = 2N - T - a - b).")

    print()
    if bad:
        for b in bad:
            print(f"  FAIL: {b}")
        return 1
    print("  OK: split solved, shares within contract, pools sufficient")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Solve the six-class split for MultiCap")
    ap.add_argument("--rows", type=int, default=7458,
                    help="total rows; 7458 keeps 116 steps at batch 64")
    ap.add_argument("--n-new", type=int, default=256,
                    help="rows for EACH of pure math / pure code / math_code")
    ap.add_argument("--json", action="store_true",
                    help="print the solved counts as JSON and exit")
    a = ap.parse_args()

    if a.json:
        print(json.dumps(solve(a.rows, a.n_new, official_shares()), indent=2))
        return 0
    return _selfcheck(a.rows, a.n_new)


if __name__ == "__main__":
    raise SystemExit(main())
