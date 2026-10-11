"""Stage 1 of MultiCap: three-class mixed-capability rows made from the pool's own material.

    python3 prepare_multicap.py --out DIR       # runs this as stage 1

WHAT THIS BUILDS
    7458 rows (116 steps at batch 64) in three classes -- math_if, code_if and
    pure IF -- at the official pool's own domain-occurrence shares. Stage 2
    (`stage2_multicap.py`) reuses these problems to build MultiCap's six classes.

THE ARITHMETIC
    Let n1 = math_if rows, n2 = code_if rows, n3 = math_code rows, p = pure-IF
    rows, N = n1+n2+n3+p. Counting domain OCCURRENCES (the manifest's own unit):

        math = n1 + n3        code = n2 + n3        if = n1 + n2 + p
        T    = math + code + if = 2(N - p) + p = 2N - p

    Target shares (m, c, f) come from the official manifest: 17917 / 23667 /
    45347 over 86931, i.e. 20.611% / 27.225% / 52.164%.

    Every mixed-capability row carries exactly 2 domains, so a row containing
    IF contributes 1/2 of an IF occurrence: with p = 0 the IF share is bounded
    above by exactly 50%, below the official 52.164%. Pure-IF rows make up the
    difference. Solving `if = f*T` with n3 = 0:

        p = -N(1 - 2f)/f,  then n1 = m*T, n2 = c*T with T = 2N - p
          -> 2947 math_if + 3892 code_if + 619 pure IF,
             shares 20.61 / 27.23 / 52.16  (all within 0.01pp)

    That is exactly 7458 rows, so steps_per_epoch is 116. `verify` asserts it.

HOW A MIXED-CAPABILITY ROW IS ASSEMBLED
    The official scaffold is reused verbatim, with the constraint block inserted
    right after the bare problem -- so a mixed-capability prompt is shaped like
    an official one and differs only in content:

        math_if   system = MATH_RL_THINK_TAG_SYSTEM_PROMPT
                  user   = f"{bare}\\n\\n{constraints}\\n\\n{MATH_RL_USER_SUFFIX}"
        code_if   system = CODE_RL_THINK_TAG_SYSTEM_PROMPT
                  user   = f"{bare}\\n\\n{constraints}"
        if        copied verbatim from rl_prompt_mix

    Both reward axes stay independently checkable:
        reward_model.ground_truth        the official boxed answer / unit tests
        extra_info.instruction_id_list   the constraint ids + kwargs, replayable
                                         against verifiable_instructions

LENGTH FILTERING, AND WHY THE ORDER MATTERS
    Candidates are synthesised, measured with verl's exact tokenisation, and only
    then accepted -- so the number of rows written is the number that survives
    `RLHFDataset.maybe_filter_out_long_prompts` and the step count is exact.
    Getting this backwards is quiet rather than loud: rows dropped at load time
    shorten the epoch without any error.

REWARD KIND
    Every row is written with `extra_info.reward_kind = "none"`, the same
    explicit label SingleCap carries, for two reasons:
      - a rule-based scorer for these rows would route through a checker
        registry that does not know 29 of the 48 constraint ids used here, so it
        would misreport rather than verify
      - it does not affect the gradient: under multi-teacher on-policy
        distillation the advantage IS the teacher/student log-prob term, which
        the trainer uses directly. The rule-based diagnostics read NaN, exactly
        as they do for SingleCap.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from constraint_synth import (  # noqa: E402
    CONFLICTS,
    INFEASIBLE_IDS,
    ConstraintSynthesizer,
)
from source_pools import (  # noqa: E402
    OFFICIAL,
    OFFICIAL_MANIFEST,
    PROMPT_DEPENDENT_IDS,
    fetch_ground_truth,
    load_pools,
    load_tokenizer,
    norm_problem,
    render_prompt,
    verl_prompt_tokens,
)

# Fixed key set on every row, whatever its domain. A varying set of keys would
# make pyarrow infer a different struct per row group; a fixed one also means an
# audit can read any field on any row without a presence check.
EXTRA_INFO_KEYS: dict[str, object] = {
    "split": "train",
    "index": "",
    "domain": "",
    "reward_kind": "none",
    "source_domain": "",
    "source_data_source": "",
    "source_config": "",
    "source_row": -1,
    "mix_index": -1,
    "raw_problem": "",
    "raw_prompt": "",
    "constraint_desc": [],
    "instruction_id_list": [],
    "instruction_kwargs_json": [],
    "n_constraints": 0,
    "prompt_tokens": 0,
    "family": "",
}

# Documentation of the intended routing, NOT a config to pass to the trainer:
# ray_trainer.py refuses domain_choices_* for any weighting but domain_random /
# multi_hot.
DOMAIN_CHOICES = {
    "math_if": ["math", "if"],
    "code_if": ["code", "if"],
    "if": ["if"],
}

VARIANTS = ("C", "A")


# --------------------------------------------------------------------------
# row-count solver
# --------------------------------------------------------------------------

def official_shares(ratio_source: str) -> dict[str, float]:
    """Target domain-occurrence shares, read from an official manifest."""
    if ratio_source == "full":
        with open(OFFICIAL_MANIFEST) as f:
            counts = json.load(f)["rows_per_domain"]
    else:
        # Only the full pool's shares are supported; anything else is refused
        # rather than silently substituted.
        raise ValueError(
            f"unknown ratio source {ratio_source!r}; only "
            f"'full' (the pool manifest's own rows_per_domain)")
    total = sum(counts.values())
    return {d: counts[d] / total for d in ("math", "code", "if")}


def solve_counts(variant: str, rows: int, shares: dict[str, float],
                 n_mathcode: int = 0) -> dict[str, int]:
    """Rows per class. See the module docstring for the algebra.

    Returns keys math_if / code_if / math_code / if, summing to exactly `rows`.
    Fractions are resolved by largest remainder so the total never drifts.
    """
    m, c, f = shares["math"], shares["code"], shares["if"]

    if variant == "C":
        if n_mathcode:
            raise SystemExit(
                "variant C is defined as IF-combined rows only (n3 = 0). A math_code "
                "row carries no IF at all, so it would push the IF share below "
                "the 50% ceiling and further from the official 52.16%, not closer.")
        # Give up the IF share; match math:code exactly.
        real = {"math_if": rows * m / (m + c), "code_if": rows * c / (m + c)}
        counts = {"math_if": 0, "code_if": 0, "math_code": 0, "if": 0}
    elif variant == "A":
        # Match all three shares; solve for the pure-IF rows that make it possible.
        p = (n_mathcode - rows * (1 - 2 * f)) / f
        p_int = int(round(p))
        if p_int < 0:
            raise SystemExit(
                f"solver wants {p_int} pure-IF rows, which is impossible. With "
                f"if share {f:.4%} and {rows} rows, matching all three shares "
                f"needs p >= {rows * (2 * f - 1) / f:.1f}.")
        t = 2 * rows - p_int
        real = {"math_if": m * t - n_mathcode, "code_if": c * t - n_mathcode}
        counts = {"math_if": 0, "code_if": 0, "math_code": n_mathcode, "if": p_int}
        if min(real.values()) < 0:
            raise SystemExit(
                f"solver wants negative mixed-capability rows {real}: {n_mathcode} math_code "
                f"rows is more than the maths or code share allows at this size.")
    else:
        raise ValueError(f"unknown variant {variant!r}")

    fixed = sum(counts.values())
    for k, v in real.items():
        counts[k] = int(v)
    short = rows - fixed - sum(int(v) for v in real.values())
    for k, _ in sorted(real.items(), key=lambda kv: -(kv[1] % 1)):
        if short <= 0:
            break
        counts[k] += 1
        short -= 1
    if sum(counts.values()) != rows:
        raise SystemExit(f"solver produced {sum(counts.values())} rows, not {rows}")
    return counts


def occurrence_shares(counts: dict[str, int]) -> dict[str, float]:
    """Realised domain-occurrence shares for a solved row split."""
    math = counts["math_if"] + counts["math_code"]
    code = counts["code_if"] + counts["math_code"]
    if_ = counts["math_if"] + counts["code_if"] + counts["if"]
    t = math + code + if_
    return {"math": math / t, "code": code / t, "if": if_ / t, "_occurrences": t}


def share_contract(variant: str) -> str:
    """What "matching the official ratio" means for this variant.

    The two variants make DIFFERENT promises, so one tolerance cannot check
    both. Applying variant A's "all three shares within 0.1pp" to variant C
    would fail it by construction (C is -2.16pp on IF on purpose), and applying
    C's weaker promise to A would let a real error through.
    """
    return {
        "C": "math:code ratio matched exactly; IF share pinned at the 50% "
             "all-mixed ceiling and therefore -2.16pp off the official 52.16%",
        "A": "all three occurrence shares matched to within 0.01pp",
    }[variant]


def check_shares(variant: str, shares: dict, got: dict) -> list[str]:
    """Share errors that count as failures FOR THIS VARIANT."""
    bad = []
    if variant == "A":
        for d in ("math", "code", "if"):
            err = abs(100 * (got[d] - shares[d]))
            if err > 0.1:
                bad.append(f"{d} share off by {err:.3f}pp (> 0.1pp tolerance)")
        return bad
    # Variant C: IF is pinned at the ceiling, and only the maths:code split is a
    # promise. Compare it renormalised, so C's deliberate IF deficit does not
    # contaminate the number being checked.
    if abs(got["if"] - 0.5) > 1e-9:
        bad.append(f"IF share is {got['if']:.6%}, not the 50% ceiling: variant C "
                   f"has no pure-IF rows, so every row contributes exactly half "
                   f"an IF occurrence and this must be exact")
    tgt = shares["math"] / (shares["math"] + shares["code"])
    real = got["math"] / (got["math"] + got["code"])
    if abs(100 * (real - tgt)) > 0.1:
        bad.append(f"maths share of the non-IF occurrences is {real:.4%}, "
                   f"target {tgt:.4%} (> 0.1pp)")
    return bad


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def _extra_info(**kw) -> dict:
    ei = dict(EXTRA_INFO_KEYS)
    ei["constraint_desc"] = []
    ei["instruction_id_list"] = []
    ei["instruction_kwargs_json"] = []
    ei.update(kw)
    return ei


def _take_mixed(problems, synth, tokenizer, *, target, domain, label,
                max_prompt_tokens, rng, seen_problems, stats):
    """Draw `target` mixed-capability rows, measuring every candidate before accepting it."""
    order = list(range(len(problems)))
    rng.shuffle(order)
    out = []
    for pos in order:
        if len(out) >= target:
            break
        sp = problems[pos]
        # Deduplicate on the NORMALISED problem, not the raw text. The official
        # mix contains problems that differ only in punctuation or whitespace
        # (measured: 55 such collisions in a 7458-row draw). Two rows that a
        # contamination check cannot tell apart spend rollout budget twice on the
        # same gradient, so they are the same row for this purpose.
        key = norm_problem(sp.bare)
        if not key or key in seen_problems:
            stats[f"{label}:duplicate_problem"] += 1
            continue
        cs = synth.sample(f"{label}:{sp.row}", rng)
        if cs is None:
            stats[f"{label}:no_renderable_constraints"] += 1
            continue
        body = f"{sp.bare}\n\n{cs.block()}"
        messages = render_prompt(domain, body)
        n_tok = verl_prompt_tokens(messages, tokenizer)
        if n_tok > max_prompt_tokens:
            stats[f"{label}:over_prompt_limit"] += 1
            continue
        seen_problems.add(key)
        out.append((sp, cs, messages, n_tok))
    if len(out) < target:
        raise SystemExit(
            f"{label}: only {len(out)} of {target} rows could be built from "
            f"{len(problems)} problems. Drops: "
            f"{ {k: v for k, v in stats.items() if k.startswith(label)} }")
    return out


def build(variant, rows_target, batch_size, max_prompt_tokens, seed,
          ratio_source, n_mathcode, outdir):
    import pandas as pd

    shares = official_shares(ratio_source)
    counts = solve_counts(variant, rows_target, shares, n_mathcode)
    got = occurrence_shares(counts)

    print(f"=== stage 1: three-class source set, variant {variant}, {rows_target} rows ===")
    print(f"  target shares ({ratio_source}): "
          + "  ".join(f"{d}={shares[d]:.4%}" for d in ("math", "code", "if")))
    print(f"  solved rows: {counts}")
    print(f"  realised   : "
          + "  ".join(f"{d}={got[d]:.4%}" for d in ("math", "code", "if"))
          + f"   (over {got['_occurrences']} domain occurrences)")
    for d in ("math", "code", "if"):
        print(f"    {d:5} off by {100 * (got[d] - shares[d]):+.4f} pp")
    print(f"  contract: {share_contract(variant)}")

    if counts["math_code"]:
        raise SystemExit(
            "math_code rows are solvable but not yet assemblable: the row would "
            "need a verifier that runs the generated function and compares its "
            "output with the boxed answer, which no existing scorer does. The "
            "solver supports --mathcode so the arithmetic can be checked; "
            "assembly is deliberately not stubbed out.")

    tokenizer, tok_path = load_tokenizer()
    print(f"\n  tokenizer: {tok_path}")
    print(f"  max_prompt_tokens: {max_prompt_tokens} "
          f"(must equal data.max_prompt_length)")

    pools = load_pools(keep_if_rows=counts["if"] > 0)
    print(f"  pools: math {len(pools.math)}  code {len(pools.code)}  "
          f"if {len(pools.if_rows)}  constraints {len(pools.constraints.freq)} ids")
    if pools.dropped:
        raise SystemExit(f"source rows failed round-trip: {dict(pools.dropped)}")

    rng = random.Random(seed)
    stats: collections.Counter = collections.Counter()
    seen_problems: set[str] = set()

    synth = {
        "math": ConstraintSynthesizer(pools.constraints, "math", seed=seed),
        "code": ConstraintSynthesizer(pools.constraints, "code", seed=seed),
    }

    picked = {
        "math_if": _take_mixed(
            pools.math, synth["math"], tokenizer, target=counts["math_if"],
            domain="math", label="math_if", max_prompt_tokens=max_prompt_tokens,
            rng=rng, seen_problems=seen_problems, stats=stats),
        "code_if": _take_mixed(
            pools.code, synth["code"], tokenizer, target=counts["code_if"],
            domain="code", label="code_if", max_prompt_tokens=max_prompt_tokens,
            rng=rng, seen_problems=seen_problems, stats=stats),
    }

    # Pure IF rows are copied verbatim, not rebuilt, so they stay identical to
    # the official rows.
    pure_if = []
    if counts["if"]:
        order = list(range(len(pools.if_rows)))
        rng.shuffle(order)
        for pos in order:
            if len(pure_if) >= counts["if"]:
                break
            r = pools.if_rows[pos]
            n_tok = verl_prompt_tokens(r["prompt"], tokenizer)
            if n_tok > max_prompt_tokens:
                stats["if:over_prompt_limit"] += 1
                continue
            key = norm_problem(r["extra_info"].get("raw_prompt") or "")
            if not key or key in seen_problems:
                stats["if:duplicate_problem"] += 1
                continue
            seen_problems.add(key)
            pure_if.append((r, n_tok))
        if len(pure_if) < counts["if"]:
            raise SystemExit(
                f"if: only {len(pure_if)} of {counts['if']} pure-IF rows fit")

    # ---- ground truth for the selected rows only (pass 2) ----------------
    wanted = [sp.row for group in picked.values() for sp, *_ in group]
    print(f"\n  fetching reward_model for {len(wanted)} selected rows "
          f"(deferred so the code domain's unit-test JSON is never all resident)")
    gt = fetch_ground_truth(wanted, path=OFFICIAL)

    # ---- rows -----------------------------------------------------------
    out_rows = []
    for label, domain in (("math_if", "math"), ("code_if", "code")):
        for i, (sp, cs, messages, n_tok) in enumerate(picked[label]):
            out_rows.append({
                "data_source": f"stage1_{label}",
                "prompt": messages,
                "ability": f"{domain}_instruction_following",
                "reward_model": dict(gt[sp.row]),
                "domain": label,
                "extra_info": _extra_info(
                    index=f"{label}-{i}",
                    domain=label,
                    source_domain=domain,
                    source_data_source=sp.data_source,
                    source_config=sp.source_config,
                    source_row=sp.row,
                    mix_index=sp.mix_index,
                    raw_problem=sp.bare,
                    raw_prompt=next(m["content"] for m in messages
                                    if m["role"] == "user"),
                    constraint_desc=list(cs.descriptions),
                    instruction_id_list=list(cs.ids),
                    instruction_kwargs_json=cs.kwargs_json(),
                    n_constraints=len(cs.ids),
                    prompt_tokens=n_tok,
                ),
            })
    for i, (r, n_tok) in enumerate(pure_if):
        ei = r["extra_info"]
        out_rows.append({
            "data_source": str(r["data_source"]),
            "prompt": r["prompt"],
            "ability": str(r["ability"]),
            "reward_model": {"style": "rule", "ground_truth": ""},
            "domain": "if",
            "extra_info": _extra_info(
                index=f"if-{i}",
                domain="if",
                source_domain="if",
                source_data_source=str(r["data_source"]),
                source_row=r["row"],
                mix_index=int(ei.get("mix_index") or -1),
                raw_problem=str(ei.get("raw_prompt") or ""),
                raw_prompt=str(ei.get("raw_prompt") or ""),
                instruction_id_list=list(ei.get("instruction_id_list") or []),
                instruction_kwargs_json=list(
                    ei.get("instruction_kwargs_json") or []),
                n_constraints=len(ei.get("instruction_id_list") or []),
                prompt_tokens=n_tok,
                family=str(ei.get("family") or ""),
            ),
        })

    rng.shuffle(out_rows)

    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame(out_rows).to_parquet(f"{outdir}/train.parquet", index=False)
    print(f"\n  wrote {outdir}/train.parquet  ({len(out_rows)} rows)")

    manifest = _manifest(variant, out_rows, counts, shares, got, synth,
                         batch_size, max_prompt_tokens, seed, ratio_source, stats)
    with open(f"{outdir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  wrote {outdir}/manifest.json")

    report(out_rows, counts, shares, got, synth, batch_size,
           max_prompt_tokens, stats)
    return verify(variant, out_rows, counts, shares, got, synth, tokenizer,
                  batch_size, max_prompt_tokens, rows_target)


def _manifest(variant, rows, counts, shares, got, synth, batch_size,
              max_prompt_tokens, seed, ratio_source, stats) -> dict:
    ids = collections.Counter()
    for r in rows:
        ids.update(r["extra_info"]["instruction_id_list"])
    return {
        "dataset": f"stage1-source-{variant}-{len(rows)}",
        "variant": variant,
        "rows": len(rows),
        "batch_size": batch_size,
        "steps_per_epoch": len(rows) // batch_size,
        "max_prompt_tokens": max_prompt_tokens,
        "seed": seed,
        "purpose": {
            "C": "mixed-capability rows only, at the 50% IF ceiling",
            "A": "stage 1 of MultiCap: math_if / code_if / pure IF at the "
                 "official domain-occurrence shares",
        }[variant],
        "solved_counts": counts,
        "target_shares": shares,
        "target_share_source": ratio_source,
        "realised_shares": {k: v for k, v in got.items() if not k.startswith("_")},
        "share_error_pp": {d: 100 * (got[d] - shares[d])
                           for d in ("math", "code", "if")},
        "share_contract": share_contract(variant),
        "domain_occurrences": got["_occurrences"],
        "if_share_ceiling_note": (
            "mixed-capability rows alone cannot exceed 50% IF occurrences (every "
            "such row contributes 1/2), and the official share is 52.164%; "
            "pure-IF rows make up the difference. n3 = N(1-2f) + f*p."),
        "domain_counts": dict(collections.Counter(r["domain"] for r in rows)),
        "data_source_counts": dict(collections.Counter(
            r["data_source"] for r in rows)),
        "source_data_source_counts": dict(collections.Counter(
            r["extra_info"]["source_data_source"] for r in rows)),
        "reward_kind_counts": dict(collections.Counter(
            str(r["extra_info"]["reward_kind"]) for r in rows)),
        "constraints_per_row": dict(sorted(collections.Counter(
            r["extra_info"]["n_constraints"] for r in rows).items())),
        "constraint_instances": sum(ids.values()),
        "constraint_id_counts": dict(ids.most_common()),
        "whitelists": {d: s.whitelist_report() for d, s in synth.items()},
        "synth_stats": {d: dict(s.stats) for d, s in synth.items()},
        "candidate_drops": dict(stats),
        # basename only: the pool's identity, not where this machine keeps it.
        "source": os.path.basename(OFFICIAL),
        "domain_choices": DOMAIN_CHOICES,
        "domain_choices_note": (
            "documentation of intended routing, NOT a trainer config. "
            "ray_trainer.py rejects a one-element choice list and rejects "
            "domain_choices_* for weightings other than domain_random/multi_hot."),
        "verifier": (
            "reward_kind=none on every row -> rule-based diagnostics read NaN, "
            "exactly as for SingleCap. The OPD advantage is rm_scores "
            "(teacher/student log-probs) and is unaffected."),
    }


# --------------------------------------------------------------------------
# report / verify
# --------------------------------------------------------------------------

def report(rows, counts, shares, got, synth, batch_size, max_prompt_tokens, stats):
    import numpy as np

    n = len(rows)
    print("\n  === COMPOSITION ===")
    print(f"  {'domain':10}{'data_source':26}{'source':18}{'rows':>7}")
    combo = collections.Counter(
        (r["domain"], r["data_source"], r["extra_info"]["source_data_source"])
        for r in rows)
    for (dom, src, ssrc), c in sorted(combo.items()):
        print(f"  {dom:10}{src:26}{ssrc:18}{c:>7}")
    print(f"  {'TOTAL':54}{n:>7}")

    print("\n  === DOMAIN OCCURRENCE SHARES (the manifest's unit) ===")
    print(f"  {'domain':8}{'target':>10}{'realised':>10}{'error':>9}")
    for d in ("math", "code", "if"):
        print(f"  {d:8}{shares[d]:>9.4%}{got[d]:>10.4%}"
              f"{100 * (got[d] - shares[d]):>+8.4f}pp")

    print("\n  === CONSTRAINTS ===")
    per = collections.Counter(r["extra_info"]["n_constraints"] for r in rows)
    print(f"  per row: {dict(sorted(per.items()))}")
    for dom, s in synth.items():
        rep = s.whitelist_report()
        print(f"  {dom:5} allowed {rep['n_allowed']}/{rep['pool_ids']} ids "
              f"(unsafe-excluded {len(rep['excluded_unsafe'])}, "
              f"infeasible {len(rep['excluded_infeasible'])})")
    ids = collections.Counter()
    for r in rows:
        ids.update(r["extra_info"]["instruction_id_list"])
    print(f"  {sum(ids.values())} instances over {len(ids)} distinct ids; "
          f"top 5: {[k for k, _ in ids.most_common(5)]}")

    L = np.array([r["extra_info"]["prompt_tokens"] for r in rows])
    print("\n  === PROMPT LENGTH (verl's own tokenisation) ===")
    print(f"  {'domain':10}{'n':>6}{'p50':>7}{'p90':>8}{'max':>8}{'over':>7}")
    for dom in sorted({r["domain"] for r in rows}):
        a = L[np.array([r["domain"] == dom for r in rows])]
        print(f"  {dom:10}{len(a):>6}{int(np.percentile(a, 50)):>7}"
              f"{int(np.percentile(a, 90)):>8}{a.max():>8}"
              f"{int((a > max_prompt_tokens).sum()):>7}")
    print(f"  {'ALL':10}{len(L):>6}{int(np.percentile(L, 50)):>7}"
          f"{int(np.percentile(L, 90)):>8}{L.max():>8}"
          f"{int((L > max_prompt_tokens).sum()):>7}  limit={max_prompt_tokens}")

    if stats:
        print("\n  === CANDIDATES REJECTED (counted, never silent) ===")
        for k, v in sorted(stats.items()):
            print(f"      {v:>7}  {k}")

    print(f"\n  === STEP COUNT ===")
    print(f"  STEPS={n // batch_size}  ({n} rows // {batch_size}; must be 116)")


def verify(variant, rows, counts, shares, got, synth, tokenizer, batch_size,
           max_prompt_tokens, rows_target):
    import numpy as np

    bad = []

    if len(rows) != rows_target:
        bad.append(f"{len(rows)} rows, expected {rows_target}")
    steps = len(rows) // batch_size
    if steps != 116:
        bad.append(f"steps_per_epoch is {steps}, not 116")

    bad.extend(check_shares(variant, shares, got))

    # verl promotes only top-level columns into non_tensor_batch, which is where
    # MT-OPD reads `domain`; a copy only in extra_info is invisible to it.
    if any(r.get("domain") in (None, "") for r in rows):
        bad.append("rows with no top-level `domain`")
    if any(r["extra_info"].get("domain") != r["domain"] for r in rows):
        bad.append("extra_info.domain disagrees with the top-level domain")
    unmapped = sorted({r["domain"] for r in rows} - set(DOMAIN_CHOICES))
    if unmapped:
        bad.append(f"domains absent from DOMAIN_CHOICES: {unmapped}")

    L = np.array([verl_prompt_tokens(r["prompt"], tokenizer) for r in rows])
    stored = np.array([r["extra_info"]["prompt_tokens"] for r in rows])
    if not np.array_equal(L, stored):
        bad.append(f"{int((L != stored).sum())} rows: recomputed prompt_tokens "
                   f"disagrees with the stored value")
    if int((L > max_prompt_tokens).sum()):
        bad.append(f"{int((L > max_prompt_tokens).sum())} rows exceed "
                   f"{max_prompt_tokens} tokens -- verl would delete them and the "
                   f"step count would drop below 116")

    n_uniq = len({json.dumps(r["prompt"], sort_keys=True) for r in rows})
    if n_uniq != len(rows):
        bad.append(f"{len(rows) - n_uniq} duplicate prompts")
    probs = [r["extra_info"]["raw_problem"].strip() for r in rows]
    if len(set(probs)) != len(probs):
        bad.append(f"{len(probs) - len(set(probs))} rows reuse a problem")
    # Also unique after normalisation: two problems a contamination check cannot
    # tell apart are the same problem for training purposes.
    normed = [norm_problem(p) for p in probs]
    if len(set(normed)) != len(normed):
        bad.append(f"{len(normed) - len(set(normed))} rows reuse a problem up to "
                   f"normalisation (punctuation / whitespace only)")

    # Every row must SAY it has no rule-based verifier (reward_kind="none"): a
    # row that omitted it would fall through to verl's dispatch-by-data_source
    # at training time.
    missing_kind = collections.Counter(
        r["data_source"] for r in rows if r["extra_info"].get("reward_kind") is None)
    if missing_kind:
        bad.append(f"rows without an explicit reward_kind: {dict(missing_kind)}")

    # The mixed-capability prompt must be exactly the official scaffold around
    # problem + constraints. This is the check that would catch a stray
    # separator or a lost constraint line.
    from verifiable_instructions import instructions_registry as REG
    n_mixed = 0
    for r in rows:
        ei = r["extra_info"]
        if r["domain"] == "if":
            continue
        n_mixed += 1
        body = f"{ei['raw_problem']}\n\n" + "\n".join(ei["constraint_desc"])
        if render_prompt(ei["source_domain"], body) != r["prompt"]:
            bad.append("a mixed-capability prompt is not problem + constraints inside the "
                       "official scaffold (round-trip failed)")
            break
    if n_mixed != counts["math_if"] + counts["code_if"]:
        bad.append(f"{n_mixed} mixed-capability rows, expected "
                   f"{counts['math_if'] + counts['code_if']}")

    # Constraint-level checks: renderable, allowed, conflict-free, not
    # prompt-dependent.
    seen_ids = collections.Counter()
    for r in rows:
        ei = r["extra_info"]
        cids = list(ei["instruction_id_list"])
        seen_ids.update(cids)
        if len(cids) != len(ei["instruction_kwargs_json"]):
            bad.append("instruction_id_list and instruction_kwargs_json differ "
                       "in length")
            break
        if r["domain"] != "if" and len(cids) != len(ei["constraint_desc"]):
            bad.append("constraint_desc does not align with instruction_id_list")
            break
        for i, a in enumerate(cids):
            for b in cids[i + 1:]:
                if b in CONFLICTS.get(a, set()):
                    bad.append(f"row carries conflicting constraints {a} + {b}")
                    break
    unknown = sorted(set(seen_ids) - set(REG.INSTRUCTION_DICT))
    if unknown:
        bad.append(f"constraint ids absent from INSTRUCTION_DICT: {unknown}")
    leaked = sorted(set(seen_ids) & set(PROMPT_DEPENDENT_IDS))
    if leaked:
        bad.append(f"prompt-dependent constraint ids present: {leaked} -- their "
                   f"kwargs embed a prompt and would leak another problem's text")
    for dom, s in synth.items():
        offenders = sorted(
            set(seen_ids) & (set(s.excluded) | set(INFEASIBLE_IDS))
            & {cid for r in rows if r["extra_info"]["source_domain"] == dom
               for cid in r["extra_info"]["instruction_id_list"]})
        if offenders:
            bad.append(f"{dom} rows carry excluded constraints: {offenders}")

    # Constraint kwargs must not contain any row's problem text.
    # Pure-IF rows carry the official field verbatim, and there a no-argument
    # constraint is the literal string "null", which json.loads turns into None.
    norm_probs = {p for p in probs if len(p) > 40}
    for r in rows:
        for kj in r["extra_info"]["instruction_kwargs_json"]:
            try:
                kw = json.loads(kj)
            except (TypeError, ValueError):
                bad.append(f"instruction_kwargs_json is not JSON: {str(kj)[:40]!r}")
                break
            if not isinstance(kw, dict):
                continue          # "null" / null: this checker takes no arguments
            for v in kw.values():
                if isinstance(v, str) and len(v) > 40 and v.strip() in norm_probs:
                    bad.append("a constraint's kwargs embed a problem statement")
                    break

    if any(s.render_errors for s in synth.values()):
        bad.append(f"constraint render errors: "
                   f"{ {d: s.render_errors for d, s in synth.items() if s.render_errors} }")

    print()
    if bad:
        for b in dict.fromkeys(bad):
            print(f"  FAIL: {b}")
        return 1
    print(f"  OK: {len(rows)} rows, {steps} steps, all checks passed")
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Stage 1 of MultiCap: mixed-capability rows from the pool's "
                    "own problems and constraints")
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--rows", type=int, default=7458,
                    help="7458 keeps 116 steps at batch 64")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-prompt-tokens", type=int, default=4096,
                    help="must equal data.max_prompt_length at train time")
    ap.add_argument("--seed", type=int, default=20260831)
    ap.add_argument("--ratio-source", choices=("full",),
                    default="full",
                    help="'full' = the official 86931-row manifest (20.61/27.23/"
                         "52.16), the only supported source")
    ap.add_argument("--mathcode", type=int, default=0,
                    help="math_code rows. The solver handles them; assembly does "
                         "not, because they need a verifier that runs the "
                         "generated code against the boxed answer")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    # Required, not defaulted: a default would write into whatever directory
    # this file happens to sit in, and this stage produces an INTERMEDIATE that
    # is not meant to be mistaken for a dataset of its own.
    if not a.outdir:
        raise SystemExit("--outdir is required")
    outdir = a.outdir
    return build(a.variant, a.rows, a.batch_size, a.max_prompt_tokens, a.seed,
                 a.ratio_source, a.mathcode, outdir)


if __name__ == "__main__":
    raise SystemExit(main())
