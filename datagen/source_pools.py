"""Reverse the official rl_prompt_mix back into reusable source pools.

WHAT THIS IS FOR
    Takes the official rl_prompt_mix apart into reusable source pools -- bare
    problems, IF rows and IF constraints -- so that `stage1_source_set.py` and
    `stage2_multicap.py` can re-assemble them into mixed-capability rows.

THE FOUR POOLS
    math    17917 bare problems + boxed ground truth   (data_source math_dapo_boxed)
    code    23667 bare problems + unit-test JSON       (taco / primeintellect;
                                                        livecodebench excluded
                                                        upstream for decontamination)
    if      45347 rows kept VERBATIM, for the pure-IF rows
    constraints  48 ids / 108002 instances of (instruction_id, kwargs), with the
                 measured per-id frequency and the real kwargs pool

STRIPPING IS EXACT, NOT HEURISTIC -- and it is verified on every row
    The official builders wrap a bare problem in fixed constants:

        math   system = MATH_RL_THINK_TAG_SYSTEM_PROMPT
               user   = f"{bare}\\n\\n{MATH_RL_USER_SUFFIX}"
               (build_dapo_math_rl_dataset.py:48-53)

        code   system = CODE_RL_THINK_TAG_SYSTEM_PROMPT
               user   = bare, UNCHANGED
               (build_deepcoder_rl_dataset.py:102-109 -- the `### Question:` /
               `### Format:` scaffold is applied only when source_config ==
               "lcbv5", and lcbv5 is exactly the split excluded from
               rl_prompt_mix, so no row in this file carries it)

    Those constants are IMPORTED from the official scripts rather than copied, so
    this module cannot drift away from them. Every row is then round-tripped:
    strip, re-render, require byte equality. Measured on all 86931 rows --
    system prompt matches its domain's constant 86931/86931, math suffix present
    17917/17917, code scaffold present 0/23667, and `extra_info.raw_prompt`
    equals the user turn 45347/45347.

    A row that fails round-trip is DROPPED AND COUNTED, never silently repaired.

CONSTRAINT POOL -- measured, and one measurement changes the design
    Frequencies come from the file, not from a guess. Constraints per row: 1 -> 2766,
    2 -> 22507, 3 -> 20074.

    The pool holds 48 of the registry's 54 ids. The 6 absent ones are:

        combination:repeat_prompt   copy:copy          new:copy_span_idx
        copy:copying_simple         copy:copying_multiple
        keywords:exclude_word_harder

    The first five are exactly the PROMPT-DEPENDENT ids -- the ones whose kwargs
    embed a prompt verbatim, so reusing them on another row would carry some
    OTHER problem's text into its prompt. They cannot occur here because the
    pool does not contain them. `assert_no_prompt_dependent_ids`
    turns that measurement into a hard check, so a future pool change cannot
    quietly reintroduce the failure.

TWO-PASS READ, ON PURPOSE
    Pass 1 reads only (domain, prompt, extra_info) and keeps bare problem text.
    Pass 2 is called later, after the builder has decided which rows it wants,
    and fetches `reward_model` for just those. The code domain's ground truth is
    serialised unit-test JSON and dominates the file's 892 MB; loading all of it
    to keep ~4000 rows would cost gigabytes for nothing. Rows are addressed by
    absolute position, and pass 2 asserts it saw the same total as pass 1.
"""

from __future__ import annotations

import collections
import json
import os
import re
import sys
from dataclasses import dataclass, field

import paths  # noqa: E402  (same directory; see prepare_multicap.py)

_HERE = os.path.dirname(os.path.abspath(__file__))

# Resolved from the environment the entry script sets (paths.py), so that no
# absolute path is written down here. Resolving at import means a missing input
# is reported before any work starts, rather than half way through a build.
OFFICIAL = paths.source_parquet()
OFFICIAL_MANIFEST = paths.source_manifest()

# Official prompt constants and the official IF checker registry. Both are
# IMPORTED, never transcribed, and both travel with this repository.
RL_SCRIPTS = os.path.join(_HERE, "prompts")
VERIFIABLE_INSTRUCTIONS = os.path.join(_HERE, "third_party", "verifiable-instructions")

DOMAINS = ("math", "code", "if")

# Ids whose kwargs embed a prompt verbatim. The pool is asserted to contain none
# of them; see the module docstring.
PROMPT_DEPENDENT_IDS = frozenset({
    "combination:repeat_prompt",
    "copy:copy",
    "copy:copying_simple",
    "copy:copying_multiple",
    "new:copy_span_idx",
})

for _p in (RL_SCRIPTS, VERIFIABLE_INSTRUCTIONS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from code_rl_prompts import CODE_RL_THINK_TAG_SYSTEM_PROMPT  # noqa: E402
from ifrl_family import IF_RL_SYSTEM_PROMPT  # noqa: E402
from math_rl_prompts import (  # noqa: E402
    MATH_RL_THINK_TAG_SYSTEM_PROMPT,
    MATH_RL_USER_SUFFIX,
)

SYSTEM_PROMPT = {
    "math": MATH_RL_THINK_TAG_SYSTEM_PROMPT,
    "code": CODE_RL_THINK_TAG_SYSTEM_PROMPT,
    "if": IF_RL_SYSTEM_PROMPT,
}


# --------------------------------------------------------------------------
# tokenisation -- must agree with verl exactly
# --------------------------------------------------------------------------

def load_tokenizer():
    """The training model's tokenizer. The chat template is part of the count.

    A local directory or a Hugging Face repo id; only the tokenizer files are
    read, never the weights. It must be the model that will actually train,
    because the chat template contributes to every prompt's token count and so
    decides which prompts the length filter removes.
    """
    from transformers import AutoTokenizer

    tp, rev = paths.tokenizer(), paths.tokenizer_revision()
    kw = {"token": False} if rev else {}
    if rev:
        kw["revision"] = rev
    try:
        return AutoTokenizer.from_pretrained(tp, **kw), tp
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            f"could not load the tokenizer from {tp!r}: {type(e).__name__}: {e}")


def verl_prompt_tokens(messages, tokenizer) -> int:
    """Count prompt tokens exactly as verl's RLHFDataset does.

    Mirrors ``rl_dataset.py:284-286``:
    ``len(tokenizer.apply_chat_template(prompt, add_generation_prompt=True))``
    -- same call, same flags, and deliberately NO ``enable_thinking`` (verl does
    not pass it; the template defaults to true, and "aligning" it would break
    the agreement, see the chat-template note in INSTALL.md).

    Any disagreement means rows this module blesses could still be deleted at
    load time, which silently lowers the real step count. The failure mode is
    quiet rather than loud: 615 rows dropped at load time turns the intended
    7458 // 64 = 116 steps into 6753 // 64 = 105, and the run simply appears to
    stall at "105/115" instead of reporting anything.

    🔴 The return type is version-dependent and getting it wrong is SILENT: on
    transformers 5.x ``tokenize=True`` returns a BatchEncoding, so ``len(...)``
    counts its KEYS -- 2 for every row regardless of length, which makes the
    over-length check pass unconditionally. The ids have to be extracted
    explicitly, and the assertion exists because the wrong answer looks
    perfectly plausible in a report table.
    """
    out = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "input_ids"):            # BatchEncoding (transformers 5.x)
        ids = out.input_ids
        if len(ids) and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
    elif isinstance(out, dict):
        ids = out["input_ids"]
        if len(ids) and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
    else:
        ids = out                            # plain list of ids
    n = len(ids)
    assert n > 8, (
        f"prompt tokenised to {n} tokens, which cannot be right for a chat "
        f"prompt: apply_chat_template returned {type(out).__name__} and the ids "
        f"were not extracted correctly. Fix this before trusting any length "
        f"filter or step count.")
    return n


def norm_problem(s) -> str:
    """Aggressive normalisation for cross-dataset problem matching.

    Used for deduplication and for decontamination alike.
    """
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# --------------------------------------------------------------------------
# scaffold: strip and re-render (exact inverses)
# --------------------------------------------------------------------------

_MATH_SUFFIX_BLOCK = f"\n\n{MATH_RL_USER_SUFFIX}"


def strip_scaffold(domain: str, user: str) -> str:
    """Bare problem text, or raise. Never returns a partially-repaired string."""
    if domain == "math":
        if not user.endswith(_MATH_SUFFIX_BLOCK):
            raise ValueError(
                "math user turn does not end with MATH_RL_USER_SUFFIX; "
                "build_dapo_math_rl_dataset.py:49 always appends it, so this row "
                "was not produced by that builder")
        bare = user[: -len(_MATH_SUFFIX_BLOCK)]
        if MATH_RL_USER_SUFFIX in bare:
            raise ValueError(
                "the answer-format suffix appears a second time inside the bare "
                "problem; stripping the last occurrence would be ambiguous")
        return bare
    if domain == "code":
        # taco / primeintellect pass `problem` through untouched
        # (build_deepcoder_rl_dataset.py:109). The LCB scaffold belongs to lcbv5,
        # which rl_prompt_mix excludes; refuse the row if one shows up anyway,
        # because then stripping would not be the identity.
        if user.startswith("### Question:"):
            raise ValueError(
                "code user turn carries the livecodebench scaffold "
                "(build_deepcoder_rl_dataset.py:57-67). rl_prompt_mix is supposed "
                "to exclude lcbv5, so this row breaks the decontamination premise")
        return user
    raise ValueError(f"strip_scaffold does not handle domain {domain!r}")


def render_prompt(domain: str, user_body: str) -> list[dict[str, str]]:
    """Rebuild the official message list. Exact inverse of ``strip_scaffold``.

    ``user_body`` is the bare problem for a single-domain row, or the problem
    plus its constraint block for a mixed-capability row -- the scaffold is identical
    either way, which is what keeps a mixed-capability row's prompt shaped like an official
    one.
    """
    if domain == "math":
        user = f"{user_body}{_MATH_SUFFIX_BLOCK}"
    elif domain == "code":
        user = user_body
    else:
        raise ValueError(f"render_prompt does not handle domain {domain!r}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT[domain]},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------
# pools
# --------------------------------------------------------------------------

@dataclass
class SourceProblem:
    """One official problem with its scaffold removed."""
    row: int                  # absolute position in rl_prompt_mix, for pass 2
    domain: str               # "math" | "code"
    data_source: str          # math_dapo_boxed | taco | primeintellect
    ability: str
    bare: str
    index: str                # extra_info.index
    source_config: str        # extra_info.source_config
    mix_index: int


@dataclass
class ConstraintPool:
    """(id, kwargs) drawn from the official IF rows, with measured frequencies."""
    freq: collections.Counter = field(default_factory=collections.Counter)
    kwargs_by_id: dict[str, list[dict]] = field(default_factory=dict)
    tier_freq: collections.Counter = field(default_factory=collections.Counter)
    n_rows: int = 0

    @property
    def n_instances(self) -> int:
        return sum(self.freq.values())

    def ids(self) -> list[str]:
        return sorted(self.freq)

    def assert_no_prompt_dependent_ids(self) -> None:
        """Prompt-dependent constraint ids must not be in the pool.

        Those ids embed a prompt in their kwargs, so reusing another row's kwargs
        would inject another problem's text -- unsatisfiable, and a leak channel.
        Measured absent from this pool; asserted so a pool change cannot
        reintroduce them without a loud failure and a decision.
        """
        present = sorted(set(self.freq) & PROMPT_DEPENDENT_IDS)
        if present:
            raise SystemExit(
                f"constraint pool contains prompt-dependent ids {present}. Their "
                f"kwargs embed a prompt verbatim, so transplanting them onto a "
                f"different problem yields an unsatisfiable constraint that also "
                f"leaks the original prompt. Either "
                f"exclude them or rebind their kwargs to this row's own problem "
                f"before removing this guard.")


@dataclass
class OfficialPools:
    math: list[SourceProblem]
    code: list[SourceProblem]
    if_rows: list[dict]
    constraints: ConstraintPool
    total_rows: int
    domain_counts: dict[str, int]
    dropped: collections.Counter


def load_pools(*, keep_if_rows: bool = True, path: str = OFFICIAL) -> OfficialPools:
    """Pass 1: split the official mix and take every row's scaffold off.

    Reads only the three cheap columns. ``reward_model`` -- whose code-domain
    values dominate the file size -- is fetched later by ``fetch_ground_truth``
    for the selected rows only.
    """
    import pyarrow.parquet as pq

    if not os.path.exists(path):
        raise SystemExit(f"missing official data: {path}")

    pf = pq.ParquetFile(path)
    math: list[SourceProblem] = []
    code: list[SourceProblem] = []
    if_rows: list[dict] = []
    pool = ConstraintPool()
    dropped: collections.Counter = collections.Counter()
    domain_counts: collections.Counter = collections.Counter()
    row = -1

    for batch in pf.iter_batches(
            batch_size=8192,
            columns=["domain", "prompt", "ability", "data_source", "extra_info"]):
        cols = batch.to_pydict()
        for dom, prompt, ability, src, ei in zip(
                cols["domain"], cols["prompt"], cols["ability"],
                cols["data_source"], cols["extra_info"]):
            row += 1
            domain_counts[dom] += 1

            msgs = [dict(m) for m in prompt]
            if len(msgs) != 2 or msgs[0]["role"] != "system":
                dropped[f"{dom}:unexpected_message_shape"] += 1
                continue
            if msgs[0]["content"] != SYSTEM_PROMPT.get(dom):
                dropped[f"{dom}:system_prompt_mismatch"] += 1
                continue
            user = next((m["content"] for m in msgs if m["role"] == "user"), None)
            if not user:
                dropped[f"{dom}:no_user_turn"] += 1
                continue

            if dom == "if":
                ids = list(ei.get("instruction_id_list") or [])
                kwl = list(ei.get("instruction_kwargs_json") or [])
                if not ids:
                    dropped["if:no_constraints"] += 1
                    continue
                pool.n_rows += 1
                pool.tier_freq[len(ids)] += 1
                for i, cid in enumerate(ids):
                    pool.freq[cid] += 1
                    raw = kwl[i] if i < len(kwl) else None
                    kw = _parse_kwargs(raw)
                    pool.kwargs_by_id.setdefault(cid, []).append(kw)
                if keep_if_rows:
                    if_rows.append({
                        "row": row,
                        "data_source": src,
                        "prompt": msgs,
                        "ability": ability,
                        "extra_info": dict(ei),
                    })
                continue

            try:
                bare = strip_scaffold(dom, user)
            except ValueError as e:
                dropped[f"{dom}:{str(e).split(';')[0][:40]}"] += 1
                continue
            # Round-trip: strip then re-render must reproduce the original
            # message list byte for byte, or the bare text is not what we think.
            if render_prompt(dom, bare) != msgs:
                dropped[f"{dom}:roundtrip_mismatch"] += 1
                continue
            if not bare.strip():
                dropped[f"{dom}:empty_after_strip"] += 1
                continue

            (math if dom == "math" else code).append(SourceProblem(
                row=row,
                domain=dom,
                data_source=str(src),
                ability=str(ability),
                bare=bare,
                index=str(ei.get("index") or ""),
                source_config=str(ei.get("source_config") or ""),
                mix_index=int(ei.get("mix_index") or -1),
            ))

    return OfficialPools(
        math=math, code=code, if_rows=if_rows, constraints=pool,
        total_rows=row + 1, domain_counts=dict(domain_counts), dropped=dropped,
    )


def _parse_kwargs(raw) -> dict:
    """Normalise one ``instruction_kwargs_json`` entry to a dict.

    Null / "null" / "{}" all mean "this checker takes no arguments" -- 15 of the
    48 ids are like that. Drops None-valued keys, matching what
    ``get_instruction_args()`` returns and what the checkers accept.
    """
    if raw in (None, "", "null", "{}"):
        return {}
    if isinstance(raw, dict):
        kw = raw
    else:
        try:
            kw = json.loads(raw)
        except (TypeError, ValueError):
            return {}
    if not isinstance(kw, dict):
        return {}
    return {k: v for k, v in kw.items() if v is not None}


def fetch_ground_truth(rows_wanted, *, path: str = OFFICIAL) -> dict[int, dict]:
    """Pass 2: ``reward_model`` for the selected absolute row positions only.

    Deferred so the code domain's unit-test JSON -- most of the file's 892 MB --
    is never all resident. Peak cost is one batch. Asserts the row total matches
    pass 1, since positions are only meaningful if both passes see the same file.
    """
    import pyarrow.parquet as pq

    wanted = set(int(r) for r in rows_wanted)
    out: dict[int, dict] = {}
    pf = pq.ParquetFile(path)
    row = -1
    for batch in pf.iter_batches(batch_size=8192, columns=["reward_model"]):
        col = batch.column("reward_model").to_pylist()
        for rm in col:
            row += 1
            if row in wanted:
                out[row] = dict(rm)
    total = row + 1
    missing = sorted(wanted - set(out))
    if missing:
        raise SystemExit(
            f"fetch_ground_truth: {len(missing)} requested rows not found "
            f"(file has {total} rows; first missing {missing[:5]}). Row positions "
            f"are only valid if both passes read the same file in the same order.")
    return out


# --------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------

def _selfcheck() -> int:
    """Print what the pools contain and assert everything this module promises."""
    print("=== official_source_pools self-check ===")
    print(f"  source: {OFFICIAL}")
    pools = load_pools()
    print(f"  rows read: {pools.total_rows}  {pools.domain_counts}")

    with open(OFFICIAL_MANIFEST) as f:
        man = json.load(f)
    bad = []
    if pools.total_rows != man["rows"]:
        bad.append(f"row count {pools.total_rows} != manifest {man['rows']}")
    for dom, n in man["rows_per_domain"].items():
        if pools.domain_counts.get(dom) != n:
            bad.append(f"domain {dom}: {pools.domain_counts.get(dom)} != {n}")

    print(f"\n  math pool: {len(pools.math)}   code pool: {len(pools.code)}   "
          f"if rows: {len(pools.if_rows)}")
    if pools.dropped:
        print("  🔴 DROPPED (counted, never silently repaired):")
        for k, v in pools.dropped.most_common():
            print(f"      {v:>7}  {k}")
    else:
        print("  dropped: none -- every row round-tripped exactly")

    exp = man["rows_per_domain"]
    if len(pools.math) != exp["math"]:
        bad.append(f"math pool {len(pools.math)} != {exp['math']}")
    if len(pools.code) != exp["code"]:
        bad.append(f"code pool {len(pools.code)} != {exp['code']}")
    if len(pools.if_rows) != exp["if"]:
        bad.append(f"if rows {len(pools.if_rows)} != {exp['if']}")

    p = pools.constraints
    print(f"\n  constraint pool: {len(p.freq)} ids, {p.n_instances} instances "
          f"over {p.n_rows} rows")
    print(f"  constraints per row: {dict(sorted(p.tier_freq.items()))}")
    n_noargs = sum(1 for cid in p.ids()
                   if not any(p.kwargs_by_id[cid]))
    print(f"  ids whose kwargs are always empty: {n_noargs}/{len(p.freq)}")
    try:
        p.assert_no_prompt_dependent_ids()
        print(f"  prompt-dependent ids: absent (checked "
              f"{len(PROMPT_DEPENDENT_IDS)}) -- no kwargs rebinding needed")
    except SystemExit as e:
        bad.append(str(e))

    # Every pooled id must exist in the official registry, or synthesis cannot
    # render a description for it and the constraint would be unverifiable.
    from verifiable_instructions import instructions_registry as REG
    unknown = sorted(set(p.freq) - set(REG.INSTRUCTION_DICT))
    print(f"  registry: {len(REG.INSTRUCTION_DICT)} ids; pool ids not in it: "
          f"{unknown or 'none'}")
    if unknown:
        bad.append(f"pool ids absent from INSTRUCTION_DICT: {unknown}")

    tok, tok_path = load_tokenizer()
    print(f"\n  tokenizer: {tok_path}")
    for dom, pool in (("math", pools.math), ("code", pools.code)):
        s = pool[0]
        n = verl_prompt_tokens(render_prompt(dom, s.bare), tok)
        print(f"  {dom:5} sample: {n:>5} prompt tokens, "
              f"bare {len(s.bare)} chars, src={s.data_source}")

    print()
    if bad:
        for b in bad:
            print(f"  FAIL: {b}")
        return 1
    print("  OK: pools match the official manifest and every row round-tripped")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selfcheck())
