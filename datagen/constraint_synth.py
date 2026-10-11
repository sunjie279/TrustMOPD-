"""Attach official IF constraints to official maths / code problems.

WHY THIS EXISTS
    `source_pools.py` hands over two things that were never combined
    upstream: bare problems from the maths and code domains, and the pool of
    (instruction_id, kwargs) pairs that the IF domain carries. This module fuses
    them, so a row can be maths AND instruction-following at once, built from
    the same official material SingleCap is drawn from.

WHY `verifiable_instructions` AND NOT `evalscope`
    evalscope's IFEval registry knows the 25 classic ids. The Nemotron pool uses
    48, including whole families evalscope does not have: `count:*`,
    `letters:*`, `first_word:*`, `last_word:*`, `paragraphs:*`,
    `copy:repeat_phrase`. Rendering them needs
    `datagen/third_party/verifiable-instructions`, which is where those 48 come
    from in the first place -- so generation and checking are the same code.

    Conflicts come from `instructions_registry.INSTRUCTION_CONFLICTS`, the
    official table, which is strict (`constrained_response` conflicts with
    every id, `json_format` with all but two).

    All 48 pool ids were verified to render with the pool's own kwargs -- 48/48
    through `build_description(**kwargs)` + `get_instruction_args()`.

TWO FILTERS, FOR TWO DIFFERENT REASONS -- do not conflate them
  (a) SAFETY: would a CORRECT answer become impossible?
      A maths answer must be able to carry `\\boxed{...}`; a code answer must be
      able to carry a runnable fenced block. `punctuation:punctuation_dot`
      forbids `.`, which forbids attribute access; `change_case:english_lowercase`
      forbids `True`; `detectable_format:bigram_wrapping` rewrites every pair of
      words and destroys both LaTeX and code. Such a row can never score on both
      axes, so it teaches the model to trade one away. Excluded per target domain, with the
      reason recorded in `EXCLUDED`.

      The rule is deliberately narrow: exclude only what makes a correct answer
      IMPOSSIBLE, never what merely makes it HARD. `keywords:no_adjacent_consecutive`
      is brutal and stays in; `detectable_format:json_format` cannot coexist with
      a fenced code block and goes.

  (b) FEASIBILITY: can this model satisfy the constraint at any budget?
      Value-level, not id-level, and measured rather than guessed:

        length_constraints:number_words, "at least" >= 400
            Even with an unlimited budget MixSFT writes far fewer words than
            this asks for, so the constraint is never met and carries no
            signal. Pool has 284 such instances.
        letters:letter_counting        N in {2,3}
            "Answer with less than 3 letters" cannot coexist with a solution;
            "at least 2 letters" is vacuous. Useless in both directions.
        count:lowercase_counting       N in {2,3}
            "every lowercase word at most 2 times" -- "the" alone breaks it.
        count:counting_composition     n_sent in {2,3}, n_words in {2,3}
            At most 3 paragraphs x 3 sentences x 3 words = 27 words of solution.
        count:count_unique
            No word may repeat, in a derivation.
        length_constraints:number_sentences, "less than" < 3
            Fewer than 2 sentences of reasoning plus an answer.

      Pool values were measured before setting each threshold: number_words is
      100-500 on both relations, number_sentences 1-20, letter_counting N in
      {2,3}, lowercase_counting N in {2,3}, counting_composition (2..3, 2..3).

REPRODUCIBILITY
    `instructions.py` draws from the module-level `random`, so ids whose kwargs
    are empty (19 of 48) pick their own values -- `two_responses` chooses the
    separator, `paragraphs` the divider. `random.seed` is therefore set from
    (dataset seed, row key, slot) before every `build_description`, and the
    values `get_instruction_args()` reports back are stored. A rebuild with the
    same seed produces byte-identical prompts, and the stored args are what a
    verifier replays -- never the drawn ones, which may differ.

WHAT IS NOT NEEDED HERE
    No kwargs rebinding. The five prompt-dependent ids
    (`combination:repeat_prompt`, `copy:copy`, `copy:copying_simple`,
    `copy:copying_multiple`, `new:copy_span_idx`) embed a prompt verbatim in
    their kwargs, so reusing another row's kwargs would make a row
    unsatisfiable and leak another problem's text into its prompt. None of the
    five is in the Nemotron pool, and
    `ConstraintPool.assert_no_prompt_dependent_ids` enforces it.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass

from source_pools import PROMPT_DEPENDENT_IDS, VERIFIABLE_INSTRUCTIONS  # noqa: F401
from verifiable_instructions import instructions_registry as REG

# ---------------------------------------------------------------------------
# (a) safety: ids that make a correct answer impossible, per target domain
# ---------------------------------------------------------------------------

_KILLS_ANY_STRUCTURED_ANSWER = {
    "detectable_format:constrained_response":
        "replaces the whole answer with one of three fixed sentences, so neither "
        "a boxed value nor a code block can appear",
    "detectable_format:json_format":
        "wraps the entire output in JSON, which cannot also be a LaTeX "
        "derivation or a fenced code block",
    "combination:two_responses":
        "demands two alternative answers, leaving no single answer to grade",
    "detectable_format:bigram_wrapping":
        "rewrites every pair of words as <<a b>>, destroying LaTeX and code",
    "detectable_format:sentence_hyphens":
        "joins all sentences with hyphens and removes spaces, destroying LaTeX "
        "and code",
    "detectable_format:square_brackets":
        "encloses every word in square brackets, destroying LaTeX and code",
}

EXCLUDED: dict[str, dict[str, str]] = {
    "math": dict(_KILLS_ANY_STRUCTURED_ANSWER, **{
        "punctuation:punctuation_dot":
            "forbids '.', which forbids decimals inside \\boxed{}",
    }),
    "code": dict(_KILLS_ANY_STRUCTURED_ANSWER, **{
        # Characters and casing the language needs.
        "change_case:english_lowercase":
            "lowercases everything, breaking True/False/None and class names",
        "change_case:english_capital":
            "uppercases everything, breaking every identifier and keyword",
        "change_case:capital_word_frequency":
            "counts all-caps words over the code too, so constants and enums "
            "can violate it no matter what the prose does",
        "punctuation:no_comma":
            "forbids ',', which forbids argument lists, tuples and literals",
        "punctuation:punctuation_dot":
            "forbids '.', which forbids attribute access and imports",
        "punctuation:punctuation_exclamation":
            "forbids '!', which forbids the != operator",
        "language:response_language":
            "requires the whole response in one natural language; a code block "
            "is not that language and fails detection",
        # Whole-response counting that the code block makes unpredictable: a
        # correct answer can violate these by accident, which is the same defect
        # as an impossible constraint.
        "keywords:letter_frequency":
            "counts letters across the code, so identifier choices decide "
            "compliance rather than the prose",
        "letters:letter_counting2":
            "counts letters across the code (same reason)",
        "count:lowercase_counting":
            "bounds repeats of every lowercase word; loop variables and "
            "keywords repeat by necessity",
        "count:count_increment_word":
            "exact whole-response word counts that the code block perturbs",
        "keywords:word_count_different_numbers":
            "exact whole-response word counts that the code block perturbs",
        "keywords:no_adjacent_consecutive":
            "constrains adjacent word initials over code tokens, where word "
            "order is not free",
        "keywords:keyword_specific_position":
            "indexes the n-th sentence and m-th word; sentence segmentation is "
            "undefined over code",
        "length_constraints:number_sentences":
            "sentence segmentation is undefined over code",
        "length_constraints:number_words":
            "word counts include the code block, so compliance depends on the "
            "implementation's length rather than on following the instruction",
        "first_word:first_word_sent":
            "every sentence's first word; code lines are not sentences",
        "last_word:last_word_sent":
            "every sentence's last word; code lines are not sentences",
        "last_word:last_word_answer":
            "the response must end in a given word, but it has to end with the "
            "closing code fence",
        "keywords:start_end":
            "the response must start and end with the same word, but it has to "
            "end with the closing code fence",
        "startend:quotation":
            "wraps the whole response in double quotes, which swallows the "
            "fenced block",
    }),
}

# ---------------------------------------------------------------------------
# (b) feasibility: value-level guards. Thresholds set from the measured pool.
# ---------------------------------------------------------------------------

# `at least N words` with N >= this is unreachable for SmolLM3-3B at ANY response
# budget -- see the module docstring.
MIN_INFEASIBLE_WORDS = 400
# `less than N sentences` with N < this leaves no room for reasoning + answer.
MIN_FEASIBLE_SENTENCES = 3

INFEASIBLE_IDS: dict[str, str] = {
    "letters:letter_counting":
        "pool N is 2 or 3: 'less than 3 letters' excludes any solution, "
        "'at least 2 letters' is vacuous",
    "count:lowercase_counting":
        "pool N is 2 or 3: no answer can keep every lowercase word under 3 uses",
    "count:counting_composition":
        "pool is n_sent 2-3 x n_words 2-3, i.e. at most 27 words of solution",
    "count:count_unique":
        "forbids repeating any word, impossible in a derivation",
}


def infeasible_reason(cid: str, kw: dict) -> str | None:
    """Why this (id, kwargs) can never be satisfied -- or None if it can."""
    if cid in INFEASIBLE_IDS:
        return INFEASIBLE_IDS[cid]
    if cid == "length_constraints:number_words":
        if kw.get("relation") == "at least" and int(kw.get("num_words", 0)) >= MIN_INFEASIBLE_WORDS:
            return (f"'at least {kw.get('num_words')} words' is unreachable at any "
                    f"budget (measured; threshold {MIN_INFEASIBLE_WORDS})")
    if cid == "length_constraints:number_sentences":
        if (kw.get("relation") == "less than"
                and int(kw.get("num_sentences", 99)) < MIN_FEASIBLE_SENTENCES):
            return (f"'less than {kw.get('num_sentences')} sentences' leaves no "
                    f"room for reasoning plus an answer")
    return None


# ---------------------------------------------------------------------------
# conflicts: official table, made symmetric on a private copy
# ---------------------------------------------------------------------------

def _symmetric_conflicts() -> dict[str, set[str]]:
    """`INSTRUCTION_CONFLICTS` closed under symmetry.

    `conflict_make` mutates the dict it is given, so it gets a deep copy -- the
    registry global is shared with the checkers and with anything else that
    imports the package in this process.
    """
    return REG.conflict_make(copy.deepcopy(REG.INSTRUCTION_CONFLICTS))


CONFLICTS = _symmetric_conflicts()


def compatible(chosen: set[str], cand: str) -> bool:
    """True if `cand` can be added to `chosen` under the official table."""
    if cand in chosen:
        return False
    if chosen & CONFLICTS.get(cand, {cand}):
        return False
    return any(cand not in CONFLICTS.get(c, {c}) for c in chosen) if chosen else True


# ---------------------------------------------------------------------------
# synthesis
# ---------------------------------------------------------------------------

@dataclass
class ConstraintSet:
    """Constraints for one mixed-capability row, ready to serialise."""
    ids: list[str]
    kwargs: list[dict]          # what get_instruction_args() reported back
    descriptions: list[str]     # what build_description() rendered

    def block(self) -> str:
        """The text appended to the bare problem."""
        return "\n".join(self.descriptions)

    def kwargs_json(self) -> list[str]:
        """`instruction_kwargs_json`, in the official field's format."""
        return [json.dumps(k, sort_keys=True, ensure_ascii=False)
                for k in self.kwargs]


class ConstraintSynthesizer:
    """Draws constraint sets for a target domain from the official IF pool.

    Frequencies and the constraints-per-row distribution are the pool's measured
    ones (1 -> 2766, 2 -> 22507, 3 -> 20074), so a mixed-capability row looks like an
    official IF row in how much it asks for, and differs only in what it is
    asked about.
    """

    def __init__(self, pool, domain: str, *, seed: int = 20260831):
        if domain not in EXCLUDED:
            raise ValueError(f"no whitelist defined for target domain {domain!r}")
        pool.assert_no_prompt_dependent_ids()
        self.pool = pool
        self.domain = domain
        self.seed = seed
        self.excluded = EXCLUDED[domain]
        self.stats: dict[str, int] = {
            "rows": 0, "constraints": 0, "render_errors": 0,
            "dropped_conflict": 0, "short_of_tier": 0,
        }
        self.render_errors: dict[str, str] = {}

        # Allowed ids, their weights, and their kwargs pools -- all filtered ONCE
        # here rather than per draw. Filtering inside `sample` both wasted work
        # (the same 400-entry list re-scanned every row) and made the dropped
        # counter accumulate the same drops once per row, which reads as a huge
        # number that means nothing.
        self.allowed: list[str] = []
        self.weights: list[int] = []
        self.usable_kwargs: dict[str, list[dict]] = {}
        self.dropped_kwargs: dict[str, int] = {}
        for cid in pool.ids():
            if cid in self.excluded or cid in INFEASIBLE_IDS:
                continue
            usable = [kw for kw in pool.kwargs_by_id[cid]
                      if infeasible_reason(cid, kw) is None]
            n_drop = len(pool.kwargs_by_id[cid]) - len(usable)
            if n_drop:
                self.dropped_kwargs[cid] = n_drop
            if not usable:
                continue
            self.allowed.append(cid)
            self.weights.append(pool.freq[cid])
            self.usable_kwargs[cid] = usable
        if len(self.allowed) < 3:
            raise SystemExit(
                f"only {len(self.allowed)} constraint ids survive the {domain} "
                f"whitelist; a 3-constraint tier could never be filled")

        self.tiers = sorted(pool.tier_freq)
        self.tier_weights = [pool.tier_freq[t] for t in self.tiers]

    # -- reporting ---------------------------------------------------------

    def whitelist_report(self) -> dict:
        """The whitelist, the exclusions and their reasons, for the manifest.

        Recorded in the artifact rather than left in a comment: which
        constraints a mixed-capability row may carry is a design decision that a later
        reader has to be able to audit without reading this file.
        """
        return {
            "target_domain": self.domain,
            "pool_ids": len(self.pool.freq),
            "allowed_ids": sorted(self.allowed),
            "n_allowed": len(self.allowed),
            "excluded_unsafe": {k: v for k, v in sorted(self.excluded.items())
                                if k in self.pool.freq},
            "excluded_infeasible": {k: v for k, v in sorted(INFEASIBLE_IDS.items())
                                    if k in self.pool.freq},
            "kwargs_level_guards": {
                "length_constraints:number_words":
                    f"drop relation='at least' with num_words >= {MIN_INFEASIBLE_WORDS}",
                "length_constraints:number_sentences":
                    f"drop relation='less than' with num_sentences < {MIN_FEASIBLE_SENTENCES}",
            },
            "kwargs_instances_dropped": dict(sorted(self.dropped_kwargs.items())),
            "tier_distribution": dict(sorted(self.pool.tier_freq.items())),
            "prompt_dependent_ids_checked": sorted(PROMPT_DEPENDENT_IDS),
        }

    # -- drawing -----------------------------------------------------------

    def sample(self, key: str, rng: random.Random) -> ConstraintSet | None:
        """One constraint set, or None if nothing renderable could be built.

        `key` identifies the row and seeds the module-level `random` that the
        checkers use for their own defaults, so the result is reproducible.
        """
        tier = rng.choices(self.tiers, weights=self.tier_weights, k=1)[0]
        chosen: list[str] = []
        guard = 0
        while len(chosen) < tier and guard < 80:
            guard += 1
            cid = rng.choices(self.allowed, weights=self.weights, k=1)[0]
            if not compatible(set(chosen), cid):
                self.stats["dropped_conflict"] += 1
                continue
            chosen.append(cid)

        ids: list[str] = []
        kwargs: list[dict] = []
        descs: list[str] = []
        for slot, cid in enumerate(chosen):
            usable = self.usable_kwargs[cid]
            kw = dict(rng.choice(usable)) if usable else {}

            # Seed the checkers' own randomness so ids with empty kwargs (19 of
            # 48) pick the same separator / divider on every rebuild.
            random.seed(f"{self.seed}|{self.domain}|{key}|{slot}")
            try:
                inst = REG.INSTRUCTION_DICT[cid](cid)
                desc = inst.build_description(**kw)
                real = inst.get_instruction_args() or {}
                real = {a: b for a, b in real.items() if b is not None}
            except Exception as e:  # noqa: BLE001
                # Counted and surfaced, never skipped in silence: a whole id
                # failing to render would otherwise just shift the frequency
                # distribution and look like a sampling choice.
                self.stats["render_errors"] += 1
                self.render_errors.setdefault(cid, f"{type(e).__name__}: {e}"[:160])
                continue
            if not isinstance(desc, str) or not desc.strip():
                self.stats["render_errors"] += 1
                self.render_errors.setdefault(cid, "build_description returned no text")
                continue
            ids.append(cid)
            kwargs.append(real)
            descs.append(desc.strip())

        if not ids:
            return None
        if len(ids) < tier:
            self.stats["short_of_tier"] += 1
        self.stats["rows"] += 1
        self.stats["constraints"] += len(ids)
        return ConstraintSet(ids=ids, kwargs=kwargs, descriptions=descs)

    # -- verification ------------------------------------------------------

    def check_set(self, cs: ConstraintSet) -> list[str]:
        """Re-derive everything about a drawn set. Empty list means good."""
        bad = []
        if not (len(cs.ids) == len(cs.kwargs) == len(cs.descriptions)):
            bad.append("ids / kwargs / descriptions lengths disagree")
        for cid in cs.ids:
            if cid not in REG.INSTRUCTION_DICT:
                bad.append(f"{cid} absent from INSTRUCTION_DICT")
            if cid in self.excluded:
                bad.append(f"{cid} is excluded for target domain {self.domain}")
            if cid in INFEASIBLE_IDS:
                bad.append(f"{cid} is infeasible at every pool value")
            if cid in PROMPT_DEPENDENT_IDS:
                bad.append(f"{cid} is prompt-dependent and must not appear")
        for i, a in enumerate(cs.ids):
            for b in cs.ids[i + 1:]:
                if b in CONFLICTS.get(a, set()):
                    bad.append(f"{a} conflicts with {b} under the official table")
        return bad


# ---------------------------------------------------------------------------
# self-check
# ---------------------------------------------------------------------------

def _selfcheck() -> int:
    import collections

    from source_pools import load_pools

    print("=== constraint_synth self-check ===")
    pool = load_pools(keep_if_rows=False).constraints
    print(f"  pool: {len(pool.freq)} ids, {pool.n_instances} instances")

    bad: list[str] = []
    for domain in ("math", "code"):
        syn = ConstraintSynthesizer(pool, domain, seed=20260831)
        rep = syn.whitelist_report()
        print(f"\n  --- target domain: {domain} ---")
        print(f"  allowed {rep['n_allowed']}/{rep['pool_ids']} ids   "
              f"unsafe-excluded {len(rep['excluded_unsafe'])}   "
              f"infeasible-excluded {len(rep['excluded_infeasible'])}")
        for cid, why in sorted(rep["excluded_unsafe"].items()):
            print(f"      unsafe      {cid:48s} {why[:74]}")
        for cid, why in sorted(rep["excluded_infeasible"].items()):
            print(f"      infeasible  {cid:48s} {why[:74]}")

        rng = random.Random(1234)
        sets, tiers, used = [], collections.Counter(), collections.Counter()
        for i in range(4000):
            cs = syn.sample(f"probe-{i}", rng)
            if cs is None:
                continue
            sets.append(cs)
            tiers[len(cs.ids)] += 1
            used.update(cs.ids)
            errs = syn.check_set(cs)
            if errs:
                bad.extend(errs[:2])
        print(f"  drew {len(sets)}/4000 sets   tiers={dict(sorted(tiers.items()))}   "
              f"distinct ids used={len(used)}")
        print(f"  stats: {syn.stats}")
        if syn.render_errors:
            print("  🔴 render errors:")
            for cid, msg in syn.render_errors.items():
                print(f"      {cid:48s} {msg}")
            bad.append(f"{domain}: {len(syn.render_errors)} ids failed to render")
        if len(sets) != 4000:
            bad.append(f"{domain}: only {len(sets)}/4000 sets produced")
        if len(used) != rep["n_allowed"]:
            miss = sorted(set(rep["allowed_ids"]) - set(used))
            print(f"  note: {len(miss)} allowed ids never drawn in 4000 tries: "
                  f"{miss[:4]}")

        # Reproducibility: same seed and key must render byte-identically.
        a = ConstraintSynthesizer(pool, domain, seed=7).sample("row-42", random.Random(9))
        b = ConstraintSynthesizer(pool, domain, seed=7).sample("row-42", random.Random(9))
        if (a.ids, a.kwargs, a.descriptions) != (b.ids, b.kwargs, b.descriptions):
            bad.append(f"{domain}: rebuild with the same seed is not identical")

        ex = sets[0]
        print(f"  example block ({len(ex.ids)} constraints):")
        for d in ex.descriptions:
            print(f"      | {d[:96]}")

    print()
    if bad:
        for b in dict.fromkeys(bad):
            print(f"  FAIL: {b}")
        return 1
    print("  OK: both whitelists render, conflict-free, and reproduce exactly")
    return 0


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(_selfcheck())
