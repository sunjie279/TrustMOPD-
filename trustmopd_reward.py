"""The rule-based verifier hook for this run -- deliberately all-NaN.

WHY THIS FILE EXISTS AT ALL (it looks removable; it is not)
-----------------------------------------------------------
TrustMOPD's learning signal does NOT come from here. The advantage is the
teacher/student log-prob gap:

    rm_scores = -(log p_S - log p_T_mix) * softmax_K(log p_S)      dp_actor.py
    advantage = rm_scores * response_mask                          core_algos.py
                                                                   (token_reward_direct)

so it is tempting to drop `custom_reward_function` entirely. That does not work,
and the reason is worth writing down.

`verl/trainer/ppo/reward.py::should_reuse_inline_reward` decides whether the
already-computed `rm_scores` can stand in for the reward function:

    if not has_rm_scores: return False
    if not use_rm:        return True         # <-- only in NON-reward-model mode
    return is_validation and config.reward_model.get(
        "enable_validation_reward_async", False)

On this path the teachers ARE reward-model workers, so `reward_model.enable=True`
and `use_rm` is True; training is not validation, so the last line is False.
The function therefore returns **False**, and `ray_trainer.py` calls
`compute_reward(batch, self.reward_fn)` on EVERY step. Its result is written to
`token_level_scores`, which on this path is then overwritten by `rm_scores` --
but the call itself still has to succeed.

With no `custom_reward_function`, verl falls back to its own dispatch table,
which routes this dataset's rows by `data_source` into graders that either need
a third-party instruction-checking repository or, for the code rows, simply
`raise RuntimeError("code trajectories must be routed through the inline shared
testcase pool")`. So the fallback is not a degraded signal, it is a crash.

WHY EVERY VALUE IS NaN
----------------------
This dataset's manifest records `reward_kind` = "none" for all 7458 rows: not
one of them has a rule-based verifier, so every row is reported as NaN.

NaN, not 0.0, and this is the substantive choice here: 0.0 is
indistinguishable from "the model answered and was wrong", so it would drag
every logged mean toward zero in proportion to how many unverifiable rows a
batch happened to draw. NaN propagates through a plain mean as NaN, which is
the intended loud failure -- a diagnostic column reading NaN is telling you it
could not verify that axis, rather than quietly reporting a fabricated number.

WHY THE KEY SET IS FIXED
------------------------
verl asserts that each `reward_extra_info` column has exactly one entry per
sample. A key emitted on only some rows aborts with

    AssertionError: math: len(lst)=487, len(sample_scores)=738

so every row returns the same keys with an explicit "not applicable" value,
rather than omitting the ones that do not apply.
"""

from __future__ import annotations

from typing import Any

# "Not applicable", spelled once. See the module docstring for why this is NaN
# and not 0.0.
_NA = float("nan")

# Every diagnostic column this hook can emit. Fixed on every row so verl's
# per-sample length assertion holds.
_ALL_KEYS: dict[str, Any] = {
    "math": _NA,
    "constraint": _NA,
    "inst_level": _NA,
    "strict": _NA,
    "assert_style_harness": _NA,
}


def reward_func(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    **reward_kwargs: Any,
) -> dict[str, Any]:
    """Report "unverifiable" for every row of this dataset.

    All 7458 rows carry ``reward_kind == "none"``, i.e. no rule verifier exists
    for any of them. Inventing a number here would be worse than reporting
    none: it would be silently averaged into the diagnostics as if it had been
    measured.

    This value never reaches the loss. The advantage comes from ``rm_scores``
    (the teacher/student log-prob gap); see the module docstring.
    """
    result = dict(_ALL_KEYS)
    result["score"] = _NA
    # Recorded so a log reader can confirm which branch ran, without having to
    # infer it from the NaNs.
    result["axis"] = "unverified"
    if extra_info is not None:
        kind = extra_info.get("reward_kind")
        # A row with an actual verifier would mean this repository is pointed at a
        # dataset it was not built for. Say so instead of silently reporting NaN
        # for something that could have been checked.
        if kind not in (None, "none"):
            result["axis"] = f"unexpected_reward_kind:{kind}"
    return result


# verl's default `custom_reward_function.name` is `compute_score`. Both names are
# exported so the launcher can pass either without this file having to change.
compute_score = reward_func
