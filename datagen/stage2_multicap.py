"""Build MultiCap: all six capability classes, at the official domain-occurrence shares.

    python3 prepare_multicap.py --out DIR       # runs this as stage 2

WHAT THIS IS
    Stage 1 has three row classes (math_if / code_if / pure if). MultiCap has
    SIX -- it adds pure math, pure code, and math_code -- at the same official
    domain-occurrence shares:

        source file        Open-MOPD-Data/rl_prompt_mix/train.parquet
        scaffolds          MATH/CODE/IF_RL_*_SYSTEM_PROMPT, imported
        constraint pool    the 48 Nemotron ids, with their measured frequencies
        whitelists         constraint_synth.EXCLUDED
        row total          7458 -> 116 steps at batch 64
        target shares      20.611% / 27.225% / 52.164%

    Every problem comes from the official pools (17917 / 23667 / 45347), which
    are decontaminated before drawing.

WHY math_code IS ASSEMBLED HERE THOUGH stage1_source_set.py REFUSES TO
    `stage1_source_set.py` raises on math_code rows: they would need a
    verifier that RUNS the generated function and compares its output with the
    boxed answer, which no scorer in this repository has. That refusal does not
    bind here, because it is about a diagnostic column rather than the learning
    signal:

      - every row in this file, and every row in stage 1, carries reward_kind="none";
      - under reward_mode=mt_opd the advantage is rm_scores (teacher/student
        log-probs), and the trainer returns that tensor directly;
      - so a math_code row trains exactly like any other row here.

    The row's real ground truth (the code problem's unit tests) is still stored
    in `reward_model`. What is missing is the MATHS axis of a math_code row, and
    that is stated in the manifest rather than papered over.

    🔴 math_code is built CODE-FIRST (a code problem plus a requirement to derive
    the closed form), never maths-first. With the maths scaffold the model
    reasons at length inside <think> first and rarely writes a code block at
    all, so the code axis is never exercised and the row reads as maths-only.
    What engages the code teacher is programming REASONING, not literal syntax,
    so both capabilities have to sit in the reasoning. Code-first does that.

DEDUPLICATION IS GLOBAL AND NORMALISED
    One `seen_problems` set spans all six classes, keyed on `norm_problem`
    (lowercase, strip non-alphanumerics) rather than raw text -- the official mix
    contains problems differing only in punctuation (55 such collisions in a
    7458-row draw). Two rows a contamination check cannot tell apart spend
    rollout budget twice on one gradient, so they count as the same row.

    🔴 The code pool is contended by THREE classes (pure code, code_if,
    math_code), so they are drawn in that shared order and the pool demand is
    asserted against the pool size before any drawing starts. Getting this wrong
    is not a crash, it is silent reuse.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_blocklist import (  # noqa: E402
    build_blocklist,
    filter_if_rows,
    filter_pool,
)
from constraint_synth import ConstraintSynthesizer, EXCLUDED  # noqa: E402
from source_pools import (  # noqa: E402
    OFFICIAL,
    fetch_ground_truth,
    load_pools,
    load_tokenizer,
    norm_problem,
    render_prompt,
    verl_prompt_tokens,
)
from solve_shares import (  # noqa: E402
    CLASSES,
    POOL_OF,
    occurrence_shares,
    official_pool_sizes,
    official_shares,
    pool_demand,
    solve,
)

DEFAULT_OUT = None  # required; see main()

# The maths requirement appended to a code problem (math_code rows).
MATH_BLOCK = (
    "Alongside your implementation, derive the answer mathematically: state the "
    "closed-form expression or recurrence your algorithm is computing, justify "
    "it, and give its complexity. Put the final expression in \\boxed{}."
)

# Fixed key set on every row, whatever its class -- same reason as
# stage1_source_set.py (a varying set makes pyarrow infer a different
# struct per row group, and an audit then needs a presence check per field).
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
    "fusion": "",
}

# Documentation of intended routing, NOT a trainer config: ray_trainer.py refuses
# domain_choices_* for any weighting but domain_random / multi_hot.
DOMAIN_CHOICES = {
    "math": ["math"],
    "code": ["code"],
    "if": ["if"],
    "math_if": ["math", "if"],
    "code_if": ["code", "if"],
    "math_code": ["math", "code"],
}

# Which scaffold each class is rendered with, and what it fuses.
CLASS_SPEC = {
    "math":      dict(scaffold="math", fusion="none",            pool="math"),
    "code":      dict(scaffold="code", fusion="none",            pool="code"),
    "if":        dict(scaffold="if",   fusion="none",            pool="if"),
    "math_if":   dict(scaffold="math", fusion="constraint_block", pool="math"),
    "code_if":   dict(scaffold="code", fusion="constraint_block", pool="code"),
    "math_code": dict(scaffold="code", fusion="math_block",      pool="code"),
}


def _extra_info(**kw) -> dict:
    ei = dict(EXTRA_INFO_KEYS)
    ei["constraint_desc"] = []
    ei["instruction_id_list"] = []
    ei["instruction_kwargs_json"] = []
    ei.update(kw)
    return ei


# --------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------

def load_source_restriction(path: str) -> dict[str, set[int]]:
    """Which `rl_prompt_mix` rows an existing dataset used, per pool.

    Used by `--source-from` so that this build reuses the PROBLEMS stage 1
    already selected, arranged into different row classes. `source_row` is the absolute
    position in the official file, which is exactly what `SourceProblem.row`
    carries, so the two are directly comparable.

    🔴 Returns pool-keyed sets, not class-keyed ones. A math_code row is
    code-first and therefore spends a CODE problem, so restricting by class
    label would mis-assign it.
    """
    import pandas as pd

    if not os.path.exists(path):
        raise SystemExit(f"--source-from: no such dataset: {path}")
    df = pd.read_parquet(path)
    out: dict[str, set[int]] = {"math": set(), "code": set(), "if": set()}
    for _, r in df.iterrows():
        ei = r["extra_info"]
        pool = POOL_OF.get(str(r["domain"]))
        row = int(ei.get("source_row", -1))
        if pool is None or row < 0:
            continue
        out[pool].add(row)
    return out


def _partition(problems, allowed: set[int] | None):
    """Split a pool into (preferred, rest) by membership in `allowed`.

    Drawing walks `preferred` first, so a restricted build takes the source
    dataset's own problems wherever it can and only falls back to the wider
    pool when a class needs more than that dataset had -- which is exactly the
    pure-IF situation (stage 1 has 619, the six-class split needs 1579).
    """
    if allowed is None:
        return list(problems), []
    pref = [p for p in problems if p.row in allowed]
    rest = [p for p in problems if p.row not in allowed]
    return pref, rest


def _draw(problems, *, target, cls, tokenizer, max_prompt_tokens, rng,
          seen_problems, stats, synth=None, preferred=None):
    """Draw `target` rows of class `cls`, measuring every candidate first.

    Returns a list of (SourceProblem, ConstraintSet|None, messages, n_tokens).
    Rejections are counted per reason, never silently absorbed.

    When `preferred` is given, those problems are offered first (each group
    shuffled independently, so the choice inside a group is still random).
    """
    spec = CLASS_SPEC[cls]

    def shuffled(seq):
        idx = list(range(len(seq)))
        rng.shuffle(idx)
        return [seq[i] for i in idx]

    if preferred:
        ordered = shuffled(preferred) + shuffled(problems)
    else:
        ordered = shuffled(problems)

    out = []
    n_fallback = 0
    n_pref = len(preferred) if preferred else 0
    for i, sp in enumerate(ordered):
        if len(out) >= target:
            break
        key = norm_problem(sp.bare)
        if not key or key in seen_problems:
            stats[f"{cls}:duplicate_problem"] += 1
            continue

        cs = None
        if spec["fusion"] == "constraint_block":
            cs = synth.sample(f"{cls}:{sp.row}", rng)
            if cs is None:
                stats[f"{cls}:no_renderable_constraints"] += 1
                continue
            body = f"{sp.bare}\n\n{cs.block()}"
        elif spec["fusion"] == "math_block":
            body = f"{sp.bare}\n\n{MATH_BLOCK}"
        else:
            body = sp.bare

        messages = render_prompt(spec["scaffold"], body)
        n_tok = verl_prompt_tokens(messages, tokenizer)
        if n_tok > max_prompt_tokens:
            stats[f"{cls}:over_prompt_limit"] += 1
            continue

        if n_pref and i >= n_pref:
            n_fallback += 1
        seen_problems.add(key)
        out.append((sp, cs, messages, n_tok))

    if n_pref:
        stats[f"{cls}:from_restricted_source"] = len(out) - n_fallback
        stats[f"{cls}:from_wider_pool"] = n_fallback

    if len(out) < target:
        raise SystemExit(
            f"{cls}: only {len(out)} of {target} rows could be built from "
            f"{len(problems)} problems. Drops: "
            f"{ {k: v for k, v in stats.items() if k.startswith(cls + ':')} }")
    return out


def _draw_pure_if(if_rows, *, target, tokenizer, max_prompt_tokens, rng,
                  seen_problems, stats, allowed=None):
    """Pure-IF rows are COPIED, never rebuilt.

    They stay identical to the official rows. Same policy, same code path as
    stage1_source_set.py.

    With `allowed` (from --source-from) stage 1's own IF rows are offered
    first. 🔴 A top-up from the wider pool is UNAVOIDABLE here and is not a
    shortcut: stage 1 has 619 pure-IF rows and the six-class split needs 1579,
    because pure IF is the only counterweight that holds the 52.164% IF share
    once non-IF rows exist. The fallback count is recorded in the manifest.
    """
    def shuffled(seq):
        idx = list(range(len(seq)))
        rng.shuffle(idx)
        return [seq[i] for i in idx]

    if allowed is not None:
        pref = [r for r in if_rows if r["row"] in allowed]
        rest = [r for r in if_rows if r["row"] not in allowed]
        ordered = shuffled(pref) + shuffled(rest)
        n_pref = len(pref)
    else:
        ordered = shuffled(if_rows)
        n_pref = 0

    out = []
    n_fallback = 0
    for i, r in enumerate(ordered):
        if len(out) >= target:
            break
        n_tok = verl_prompt_tokens(r["prompt"], tokenizer)
        if n_tok > max_prompt_tokens:
            stats["if:over_prompt_limit"] += 1
            continue
        key = norm_problem(r["extra_info"].get("raw_prompt") or "")
        if not key or key in seen_problems:
            stats["if:duplicate_problem"] += 1
            continue
        if n_pref and i >= n_pref:
            n_fallback += 1
        seen_problems.add(key)
        out.append((r, n_tok))
    if n_pref:
        stats["if:from_restricted_source"] = len(out) - n_fallback
        stats["if:from_wider_pool"] = n_fallback
    if len(out) < target:
        raise SystemExit(f"if: only {len(out)} of {target} pure-IF rows fit")
    return out


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def build(rows_target, n_new, batch_size, max_prompt_tokens, seed, outdir,
          name=None, source_from=None):
    import pandas as pd

    shares = official_shares()
    counts = solve(rows_target, n_new, shares)
    got = occurrence_shares(counts)
    pools_avail = official_pool_sizes()
    demand = pool_demand(counts)

    print(f"=== MultiCap-{rows_target} (n_new={n_new}) ===")
    print(f"  target shares: "
          + "  ".join(f"{d}={shares[d]:.4%}" for d in ("math", "code", "if")))
    print(f"  solved rows  : {counts}")
    print(f"  realised     : "
          + "  ".join(f"{d}={got[d]:.4%}" for d in ("math", "code", "if"))
          + f"   (over {got['_occurrences']} occurrences)")
    for d in ("math", "code", "if"):
        print(f"    {d:5} off by {100 * (got[d] - shares[d]):+.4f} pp")

    # Assert pool sufficiency BEFORE drawing, so the failure is a clear message
    # rather than a confusing shortfall two minutes in.
    for d in ("math", "code", "if"):
        if demand[d] > pools_avail[d]:
            raise SystemExit(
                f"{d} pool needs {demand[d]} distinct problems but has "
                f"{pools_avail[d]}. Lower --n-new or --rows; do not let the "
                f"builder reuse problems.")
    print(f"  pool demand  : " + "  ".join(
        f"{d}={demand[d]}/{pools_avail[d]}" for d in ("math", "code", "if")))

    tokenizer, tok_path = load_tokenizer()
    print(f"\n  tokenizer: {tok_path}")
    print(f"  max_prompt_tokens: {max_prompt_tokens} "
          f"(must equal data.max_prompt_length)")

    pools = load_pools(keep_if_rows=counts["if"] > 0)
    print(f"  pools: math {len(pools.math)}  code {len(pools.code)}  "
          f"if {len(pools.if_rows)}  "
          f"constraints {len(pools.constraints.freq)} ids")
    if pools.dropped:
        raise SystemExit(f"source rows failed round-trip: {dict(pools.dropped)}")

    rng = random.Random(seed)
    stats: collections.Counter = collections.Counter()
    seen_problems: set[str] = set()

    # 🔴 Decontaminate the POOLS before drawing, not the finished rows. The
    # official DAPO maths pool itself carries evaluation problems (including one
    # AIME26 problem). Stage 1 does not filter them, so its intermediate can
    # contain one; filtering here removes it before any problem is reused.
    #
    # Filtering the pools rather than the rows matters: the row-count solver has
    # already committed to exact per-class counts, so a post-hoc hole would
    # force the builder either to come up short or to reuse a problem.
    block, block_counts = build_blocklist()
    n_before = (len(pools.math), len(pools.code), len(pools.if_rows))
    pools.math = filter_pool(pools.math, block, stats)
    pools.code = filter_pool(pools.code, block, stats)
    if pools.if_rows:
        pools.if_rows = filter_if_rows(pools.if_rows, block, stats)
    n_after = (len(pools.math), len(pools.code), len(pools.if_rows))
    decon = {k: v for k, v in stats.items() if k.startswith("decontaminated:")}
    print(f"  decontaminated against {len(block_counts)} eval sets "
          f"({len(block)} blocked texts): "
          f"math {n_before[0]}->{n_after[0]}  code {n_before[1]}->{n_after[1]}  "
          f"if {n_before[2]}->{n_after[2]}")
    if decon:
        for k, v in sorted(decon.items(), key=lambda kv: -kv[1]):
            print(f"    🔴 {k:36}{v:>5}")
    # Re-assert sufficiency AFTER the filter: removing problems could in
    # principle make a pool too small, and that must fail loudly here.
    for d in ("math", "code", "if"):
        avail = {"math": n_after[0], "code": n_after[1], "if": n_after[2]}[d]
        if demand[d] > avail:
            raise SystemExit(
                f"{d} pool has only {avail} problems after decontamination but "
                f"{demand[d]} are needed. Lower --n-new or --rows.")

    synth = {
        "math": ConstraintSynthesizer(pools.constraints, "math", seed=seed),
        "code": ConstraintSynthesizer(pools.constraints, "code", seed=seed),
    }
    pool_of_name = {"math": pools.math, "code": pools.code}

    # Restrict the source problems to those stage 1 used, so MultiCap reuses
    # them and only arranges them into different classes.
    restrict = None
    if source_from:
        restrict = load_source_restriction(source_from)
        print(f"\n  --source-from {os.path.basename(os.path.dirname(source_from))}/{os.path.basename(source_from)}")
        print(f"    its problems per pool: "
              + "  ".join(f"{d}={len(restrict[d])}" for d in
                          ("math", "code", "if")))
        for d in ("math", "code"):
            avail = len([p for p in pool_of_name[d] if p.row in restrict[d]])
            short = max(0, demand[d] - avail)
            print(f"    {d:5} need {demand[d]:5}  usable {avail:5}"
                  + (f"  -> {short} will come from the wider pool"
                     if short else "  -> fully covered"))
        n_if_avail = len([r for r in pools.if_rows
                          if r["row"] in restrict["if"]])
        print(f"    {'if':5} need {counts['if']:5}  usable {n_if_avail:5}"
              f"  -> {max(0, counts['if'] - n_if_avail)} will come from the "
              f"wider pool (structurally unavoidable)")

    # 🔴 Draw order matters: three classes share the code pool. Mixed-capability classes go
    # first because they can also be rejected by constraint conflicts and by the
    # length limit, so they need the widest choice; the single-domain classes can
    # take anything that is left.
    draw_order = ("math_if", "code_if", "math_code", "math", "code")
    picked: dict[str, list] = {}
    for cls in draw_order:
        spec = CLASS_SPEC[cls]
        pool = pool_of_name[spec["pool"]]
        pref, rest = _partition(
            pool, restrict[spec["pool"]] if restrict else None)
        picked[cls] = _draw(
            rest if restrict else pool, target=counts[cls], cls=cls,
            tokenizer=tokenizer, max_prompt_tokens=max_prompt_tokens, rng=rng,
            seen_problems=seen_problems, stats=stats,
            synth=synth.get(spec["scaffold"]),
            preferred=pref if restrict else None)
        note = ""
        if restrict:
            note = (f"  (from {source_from.split('/')[-2]}: "
                    f"{stats.get(f'{cls}:from_restricted_source', 0)}, "
                    f"wider pool: {stats.get(f'{cls}:from_wider_pool', 0)})")
        print(f"  drew {cls:10} {len(picked[cls]):>5} rows{note}")

    pure_if = _draw_pure_if(
        pools.if_rows, target=counts["if"], tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens, rng=rng,
        seen_problems=seen_problems, stats=stats,
        allowed=restrict["if"] if restrict else None)
    note = ""
    if restrict:
        note = (f"  (from {source_from.split('/')[-2]}: "
                f"{stats.get('if:from_restricted_source', 0)}, "
                f"wider pool: {stats.get('if:from_wider_pool', 0)})")
    print(f"  drew {'if':10} {len(pure_if):>5} rows (copied verbatim){note}")

    # ---- ground truth for selected rows only (pass 2) --------------------
    wanted = [sp.row for group in picked.values() for sp, *_ in group]
    print(f"\n  fetching reward_model for {len(wanted)} selected rows "
          f"(deferred so the code domain's unit-test JSON is never all resident)")
    gt = fetch_ground_truth(wanted, path=OFFICIAL)

    # ---- assemble --------------------------------------------------------
    out_rows = []
    for cls in draw_order:
        spec = CLASS_SPEC[cls]
        for i, (sp, cs, messages, n_tok) in enumerate(picked[cls]):
            out_rows.append({
                "data_source": f"multicap_{cls}",
                "prompt": messages,
                "ability": f"{spec['scaffold']}_multicap_{cls}",
                # Real ground truth is preserved even though reward_kind is
                # "none", so a future two-axis verifier needs no rebuild.
                "reward_model": dict(gt[sp.row]),
                "domain": cls,
                "extra_info": _extra_info(
                    index=f"{cls}-{i}",
                    domain=cls,
                    source_domain=sp.domain,
                    source_data_source=sp.data_source,
                    source_config=sp.source_config,
                    source_row=sp.row,
                    mix_index=sp.mix_index,
                    raw_problem=sp.bare,
                    raw_prompt=next(m["content"] for m in messages
                                    if m["role"] == "user"),
                    constraint_desc=(list(cs.descriptions) if cs
                                     else ([MATH_BLOCK]
                                           if spec["fusion"] == "math_block"
                                           else [])),
                    instruction_id_list=list(cs.ids) if cs else [],
                    instruction_kwargs_json=cs.kwargs_json() if cs else [],
                    n_constraints=(len(cs.ids) if cs
                                   else (1 if spec["fusion"] == "math_block"
                                         else 0)),
                    prompt_tokens=n_tok,
                    fusion=spec["fusion"],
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
                fusion="none",
            ),
        })

    rng.shuffle(out_rows)

    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame(out_rows).to_parquet(f"{outdir}/train.parquet", index=False)
    print(f"\n  wrote {outdir}/train.parquet  ({len(out_rows)} rows)")

    manifest = _manifest(out_rows, counts, shares, got, synth, demand,
                         pools_avail, batch_size, max_prompt_tokens, seed,
                         n_new, stats, tok_path, block_counts, name,
                         source_from)
    with open(f"{outdir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  wrote {outdir}/manifest.json")

    report(out_rows, counts, shares, got, batch_size, max_prompt_tokens, stats)
    return verify(out_rows, counts, shares, got, tokenizer, batch_size,
                  max_prompt_tokens, rows_target, block)


def _manifest(rows, counts, shares, got, synth, demand, pools_avail,
              batch_size, max_prompt_tokens, seed, n_new, stats,
              tok_path, block_counts, name=None, source_from=None) -> dict:
    ids: collections.Counter = collections.Counter()
    for r in rows:
        ids.update(r["extra_info"]["instruction_id_list"])
    src_overlap = None
    if source_from:
        classes = sorted({k.split(":")[0] for k in stats
                          if k.endswith(":from_restricted_source")})
        src_overlap = {
            # Named, not pathed: the intermediate lives in a temporary
            # directory whose name differs on every run, so writing that path
            # here would bake one machine's layout into the artifact while
            # saying nothing about which problems were reused.
            "source_dataset": "stage 1 (three-class source set), built in the "
                              "same run by prepare_multicap.py",
            "per_class": {
                c: {"from_source": stats.get(f"{c}:from_restricted_source", 0),
                    "from_wider_pool": stats.get(f"{c}:from_wider_pool", 0)}
                for c in classes},
            "total_from_source": sum(
                stats.get(f"{c}:from_restricted_source", 0) for c in classes),
            "note":
                "Problems were taken from the source dataset wherever it had "
                "enough of them, so this file and the source differ in how "
                "problems are ARRANGED into row classes rather than in which "
                "problems they use. The pure-IF top-up is structurally "
                "unavoidable: the source has 619 pure-IF rows and the "
                "six-class split needs more, because pure IF is the only "
                "counterweight that holds the 52.164% IF share once non-IF "
                "rows exist.",
        }
    return {
        "dataset": name or f"MultiCap-{len(rows)}",
        "source_restriction": src_overlap,
        "rows": len(rows),
        "n_new": n_new,
        "batch_size": batch_size,
        "steps_per_epoch": len(rows) // batch_size,
        "max_prompt_tokens": max_prompt_tokens,
        "seed": seed,
        # basename only: which checkpoint's chat template was used is the fact
        # worth recording; where it happened to sit on disk is not.
        "tokenizer": os.path.basename(str(tok_path).rstrip("/")),
        "purpose":
            "All six capability classes present at the official "
            "domain-occurrence shares.",
        "solved_counts": {k: counts[k] for k in CLASSES},
        "target_shares": shares,
        "target_share_source": "full",
        "realised_shares": {d: got[d] for d in ("math", "code", "if")},
        "share_error_pp": {d: 100 * (got[d] - shares[d])
                           for d in ("math", "code", "if")},
        "share_contract":
            "all three occurrence shares matched to within 0.01pp, the same "
            "contract the stage-1 source set meets",
        "domain_occurrences": got["_occurrences"],
        "pure_if_note":
            "pure-IF rows are the only counterweight that holds the 52.164% IF "
            "share once non-IF rows (math, code, math_code) are present: "
            "c = 2N - T - a - b, with T = (N - a - b - g)/f. This is "
            "structural, not a tuning choice.",
        "domain_counts": dict(collections.Counter(r["domain"] for r in rows)),
        "data_source_counts": dict(
            collections.Counter(r["data_source"] for r in rows)),
        "source_data_source_counts": dict(collections.Counter(
            r["extra_info"]["source_data_source"] for r in rows)),
        "reward_kind_counts": dict(collections.Counter(
            r["extra_info"]["reward_kind"] for r in rows)),
        "fusion_counts": dict(collections.Counter(
            r["extra_info"]["fusion"] for r in rows)),
        "pool_demand": demand,
        "pool_available": pools_avail,
        "decontamination": {
            "blocked_sets": block_counts,
            "n_blocked_texts": sum(block_counts.values()),
            "removed_from_pools": {
                k.split(":", 1)[1]: v for k, v in stats.items()
                if k.startswith("decontaminated:")},
            "note":
                "The official DAPO maths pool itself carries evaluation "
                "problems; the number removed from each pool is in "
                "removed_from_pools. They are removed BEFORE drawing, so this "
                "file is decontaminated by construction.",
            "method":
                "exact match on norm_problem (lowercase, strip non-alphanumeric), "
                "the same normalisation used throughout this generator. Catches "
                "reuse and light reformatting, NOT paraphrase -- a lower bound "
                "on contamination, not an upper one.",
        },
        "constraint_instances": sum(ids.values()),
        "constraint_id_counts": dict(ids.most_common()),
        "synth_stats": {d: dict(s.stats) for d, s in synth.items()},
        "candidate_drops": dict(stats),
        "whitelists": {d: {
            "target_domain": d,
            "n_allowed": len(s.allowed),
            "allowed_ids": sorted(s.allowed),
            "excluded": EXCLUDED[d],
        } for d, s in synth.items()},
        "math_code_construction": {
            "variant": "code_first",
            "scaffold": "CODE_RL_THINK_TAG_SYSTEM_PROMPT",
            "added_block": MATH_BLOCK,
            "why_not_math_first":
                "with the maths scaffold the model rarely writes a code block "
                "at all, so the code axis is not exercised.",
        },
        "domain_choices": DOMAIN_CHOICES,
        "domain_choices_note":
            "documentation of intended routing, NOT a trainer config. "
            "ray_trainer.py rejects a one-element choice list and rejects "
            "domain_choices_* for weightings other than domain_random / "
            "multi_hot.",
        "verifier":
            "reward_kind=none on every row, exactly as for SingleCap, so "
            "rule-based diagnostics read NaN. The OPD advantage is rm_scores "
            "(teacher/student log-probs) and is unaffected. Real "
            "ground truth IS retained in reward_model for every non-pure-IF row.",
        "math_code_verifier_gap":
            "a math_code row's MATHS axis has no verifier: checking it means "
            "running the generated function and comparing its output with the "
            "boxed answer, which no scorer in this repository does "
            "(stage1_source_set.py). Stated rather than stubbed. Does "
            "not affect training, since reward_kind is none on every row here.",
    }


# --------------------------------------------------------------------------
# report / verify
# --------------------------------------------------------------------------

def report(rows, counts, shares, got, batch_size, max_prompt_tokens, stats):
    import numpy as np
    n = len(rows)

    print("\n  === COMPOSITION ===")
    print(f"  {'class':12}{'rows':>7}{'% rows':>9}{'scaffold':>10}"
          f"{'fusion':>20}")
    by_cls = collections.Counter(r["domain"] for r in rows)
    for cls in CLASSES:
        spec = CLASS_SPEC[cls]
        print(f"  {cls:12}{by_cls[cls]:>7}{100 * by_cls[cls] / n:>8.2f}%"
              f"{spec['scaffold']:>10}{spec['fusion']:>20}")
    print(f"  {'TOTAL':12}{n:>7}")

    print("\n  === DOMAIN OCCURRENCE SHARES ===")
    print(f"  {'domain':8}{'realised':>12}{'target':>12}{'error(pp)':>12}")
    for d in ("math", "code", "if"):
        print(f"  {d:8}{got[d]:>11.4%}{shares[d]:>11.4%}"
              f"{100 * (got[d] - shares[d]):>+11.4f}")

    L = np.array([r["extra_info"]["prompt_tokens"] for r in rows])
    print("\n  === PROMPT LENGTH (verl's own tokenisation) ===")
    print(f"  {'class':12}{'n':>6}{'p50':>7}{'p90':>7}{'max':>7}{'over':>7}")
    for cls in CLASSES:
        a = L[np.array([r["domain"] == cls for r in rows])]
        print(f"  {cls:12}{len(a):>6}{int(np.percentile(a, 50)):>7}"
              f"{int(np.percentile(a, 90)):>7}{a.max():>7}"
              f"{int((a > max_prompt_tokens).sum()):>7}")
    print(f"  {'ALL':12}{len(L):>6}{int(np.percentile(L, 50)):>7}"
          f"{int(np.percentile(L, 90)):>7}{L.max():>7}"
          f"{int((L > max_prompt_tokens).sum()):>7}   limit={max_prompt_tokens}")

    if stats:
        print("\n  === CANDIDATE DROPS (counted, never silent) ===")
        for k, v in sorted(stats.items()):
            print(f"    {k:44}{v:>7}")

    print("\n  === STEP COUNT ===")
    print(f"  {n} // {batch_size} = {n // batch_size} steps for 1 epoch")
    print(f"  drop_last discards {n - (n // batch_size) * batch_size} rows")


def verify(rows, counts, shares, got, tokenizer, batch_size,
           max_prompt_tokens, rows_target, block):
    bad = []

    if len(rows) != rows_target:
        bad.append(f"{len(rows)} rows, expected {rows_target}")

    # 1. Nothing may be deleted by verl at load time -- that silently lowers the
    #    step count.
    over = sum(1 for r in rows
               if verl_prompt_tokens(r["prompt"], tokenizer) > max_prompt_tokens)
    if over:
        bad.append(f"{over} rows exceed {max_prompt_tokens} prompt tokens -- "
                   f"verl would delete them and the real step count would drop")

    if len(rows) // batch_size != 116:
        bad.append(f"{len(rows) // batch_size} steps, not the 116 MultiCap is defined at")

    # 2. All six classes present at exactly the solved counts.
    by_cls = collections.Counter(r["domain"] for r in rows)
    for cls in CLASSES:
        if by_cls[cls] != counts[cls]:
            bad.append(f"class {cls}: {by_cls[cls]} rows, solver said "
                       f"{counts[cls]}")
    extra = sorted(set(by_cls) - set(CLASSES))
    if extra:
        bad.append(f"unexpected domain labels: {extra}")

    # 3. Shares within 0.01pp, the same contract stage 1 meets.
    for d in ("math", "code", "if"):
        err = abs(100 * (got[d] - shares[d]))
        if err > 0.01:
            bad.append(f"{d} share off by {err:.4f}pp (> 0.01pp contract)")

    # 4. Top-level `domain` must exist and agree with extra_info. verl promotes
    #    only TOP-LEVEL columns into non_tensor_batch, and MT-OPD reads
    #    non_tensor_batch["domain"]; a copy living only in
    #    extra_info is invisible to it.
    missing = sum(1 for r in rows if not r.get("domain"))
    if missing:
        bad.append(f"{missing} rows have no top-level `domain`")
    mism = sum(1 for r in rows if r["extra_info"]["domain"] != r["domain"])
    if mism:
        bad.append(f"{mism} rows: extra_info.domain != top-level domain")

    # 5. Global prompt uniqueness. A duplicated RL prompt spends rollout budget
    #    twice on the same gradient.
    keys = [norm_problem(r["extra_info"]["raw_prompt"]) for r in rows]
    if len(set(keys)) != len(rows):
        bad.append(f"{len(rows) - len(set(keys))} duplicate prompts after "
                   f"normalisation")

    # 6. Every mixed-capability-IF row must carry constraints, and no other class may.
    for r in rows:
        cls = r["domain"]
        n_c = len(r["extra_info"]["instruction_id_list"])
        if cls in ("math_if", "code_if") and n_c == 0:
            bad.append(f"{cls} row {r['extra_info']['index']} has no "
                       f"constraints")
            break
        if cls in ("math", "code", "math_code") and n_c:
            bad.append(f"{cls} row {r['extra_info']['index']} carries "
                       f"{n_c} IF constraints, which would change its class")
            break

    # 7. math_code rows must be code-first: code scaffold, maths block present.
    mc = [r for r in rows if r["domain"] == "math_code"]
    if mc:
        wrong = sum(1 for r in mc
                    if MATH_BLOCK not in r["extra_info"]["raw_prompt"])
        if wrong:
            bad.append(f"{wrong} math_code rows lack the maths requirement "
                       f"block")
        wrong_scaf = sum(1 for r in mc
                         if r["extra_info"]["source_domain"] != "code")
        if wrong_scaf:
            bad.append(f"{wrong_scaf} math_code rows are not code-first; "
                       f"maths-first leaves the code axis unexercised")

    # 8. reward_kind must be "none" on every row.
    kinds = collections.Counter(r["extra_info"]["reward_kind"] for r in rows)
    if set(kinds) != {"none"}:
        bad.append(f"reward_kind is not uniformly 'none': {dict(kinds)}")

    # 9. Zero contamination, asserted on the FINISHED rows. The pool filter runs
    #    before drawing, so this is an independent second check rather than a
    #    restatement of it -- it would catch a problem that entered through some
    #    path the filter does not cover.
    hits: collections.Counter = collections.Counter()
    for r in rows:
        src = block.get(norm_problem(str(r["extra_info"]["raw_problem"])))
        if src:
            hits[src] += 1
    if hits:
        bad.append(f"contaminated rows survived the pool filter: {dict(hits)}. "
                   f"Every one is an evaluation problem and must not be "
                   f"trained on.")

    print()
    if bad:
        for b in bad:
            print(f"  FAIL: {b}")
        return 1
    print(f"  OK: {len(rows)} rows, all six classes, all checks passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build MultiCap: six capability classes at A's shares")
    ap.add_argument("--rows", type=int, default=7458,
                    help="total rows; 7458 keeps 116 steps at batch 64")
    ap.add_argument("--n-new", type=int, default=256,
                    help="rows for EACH of pure math / pure code / math_code")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-prompt-tokens", type=int, default=4096,
                    help="must equal data.max_prompt_length")
    ap.add_argument("--seed", type=int, default=20260914)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--name", default=None,
                    help="dataset name written into the manifest")
    ap.add_argument("--source-from", default=None,
                    help="path to an existing train.parquet whose PROBLEMS "
                         "should be reused where possible, so this build "
                         "differs from it only in row-class arrangement")
    a = ap.parse_args()
    return build(a.rows, a.n_new, a.batch_size, a.max_prompt_tokens, a.seed,
                 a.out, name=a.name, source_from=a.source_from)


if __name__ == "__main__":
    raise SystemExit(main())
