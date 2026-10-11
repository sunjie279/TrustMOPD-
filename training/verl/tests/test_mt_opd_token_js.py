"""Offline tests for the token-level JS weighting arm (`domain_weighting=token_js`).

Runs on CPU in a few seconds, no models. Two things are being tested, and they
are different:

  1. the FORMULA is what the pre-screen measured -- softmax(log(1 + JS/med)),
     with the division before the log1p, medians frozen not per-batch;
  2. the EXISTING arms are untouched -- the [B, N] path through
     `select_routed_teacher_logprobs` must stay bit-identical.

(2) matters more than (1) here: a regression there breaks a run that is
currently training, whereas (1) only breaks a new arm nobody depends on yet.

Run: python3 tests/test_mt_opd_token_js.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from verl.workers.actor.mt_opd import (  # noqa: E402
    JsMedianTracker,
    build_domain_weights,
    build_token_js_weights,
    compute_token_js,
    compute_token_js_metrics,
    select_routed_teacher_logprobs,
)

ORDER = ["math", "code", "if"]
FAILS: list[str] = []
N = 0


def check(cond, msg):
    global N
    N += 1
    if not cond:
        FAILS.append(msg)
    return bool(cond)


def _logprobs(b, t, k, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, t, k, generator=g)
    return torch.log_softmax(x, dim=-1)


# ─────────────────────── 1. JS is a real divergence ──────────────────────────


def test_js_identical_is_zero():
    s = _logprobs(2, 5, 8, 1)
    js = compute_token_js([s.clone()], s)
    check(js.shape == (2, 5, 1), f"js shape {tuple(js.shape)} != (2,5,1)")
    check(float(js.abs().max()) < 1e-6,
          f"JS(p||p) must be 0, got max {float(js.abs().max()):.3e}")


def test_js_non_negative_and_bounded():
    """JS in nats is bounded by ln 2; a value outside [0, ln2] means the
    renormalisation or the logaddexp is wrong."""
    s = _logprobs(3, 7, 16, 2)
    ts = [_logprobs(3, 7, 16, 10 + i) for i in range(3)]
    js = compute_token_js(ts, s)
    check(float(js.min()) >= 0.0, f"JS must be >= 0, got {float(js.min()):.3e}")
    check(float(js.max()) <= np.log(2.0) + 1e-5,
          f"JS must be <= ln2={np.log(2.0):.4f}, got {float(js.max()):.4f}")


def test_js_symmetric():
    a = _logprobs(2, 4, 8, 3)
    b = _logprobs(2, 4, 8, 4)
    check(torch.allclose(compute_token_js([b], a), compute_token_js([a], b), atol=1e-6),
          "JS must be symmetric in its two arguments")


def test_js_matches_reference_implementation():
    """Cross-check against the offline analysis's formula, which produced the
    numbers the recommendation rests on. Written out longhand here
    rather than imported, so the two are independent."""
    s = _logprobs(2, 3, 12, 5)
    t = _logprobs(2, 3, 12, 6)
    logp, logs = t.double(), s.double()
    logm = torch.logaddexp(logp, logs) - np.log(2.0)
    ref = 0.5 * ((logp.exp() * (logp - logm)).sum(-1) + (logs.exp() * (logs - logm)).sum(-1))
    got = compute_token_js([t], s)[..., 0].double()
    check(torch.allclose(got, ref, atol=1e-6),
          f"JS disagrees with the offline reference by "
          f"{float((got - ref).abs().max()):.3e}")


def test_js_renormalises_top_k_slice():
    """A top-K slice of a vocab distribution does not sum to 1. Without
    renormalisation JS is computed between sub-probability vectors and is not a
    divergence -- it would not even be 0 for identical inputs."""
    raw = torch.log_softmax(torch.randn(1, 2, 50), dim=-1)[..., :8]   # sums to <1
    check(float(raw.exp().sum(-1).max()) < 0.999, "fixture should be a partial slice")
    js = compute_token_js([raw.clone()], raw)
    check(float(js.abs().max()) < 1e-6,
          f"identical partial slices must still give JS=0, got {float(js.abs().max()):.3e}")


def test_js_rejects_shape_mismatch():
    s = _logprobs(2, 4, 8, 7)
    try:
        compute_token_js([_logprobs(2, 4, 9, 8)], s)
        check(False, "mismatched K must raise")
    except ValueError:
        check(True, "")


def test_js_clamps_fp32_negatives():
    """703 of 2.8M real rows came out slightly negative from FP32 rounding.
    Unclamped they become negative weights downstream."""
    s = _logprobs(4, 6, 32, 9)
    js = compute_token_js([s + 1e-9, s.clone()], s)
    check(float(js.min()) >= 0.0, f"JS must be clamped at 0, got {float(js.min()):.3e}")


# ────────────────── 2. the weight formula, and its ordering ──────────────────


def test_weights_are_a_simplex():
    js = torch.rand(3, 5, 3) * 1e-3
    med = torch.tensor([6.8e-4, 2.1e-3, 1.5e-4])
    w = build_token_js_weights(js, med)
    check(w.shape == (3, 5, 3), f"weight shape {tuple(w.shape)}")
    check(torch.allclose(w.sum(-1), torch.ones(3, 5), atol=1e-6),
          "weights must sum to 1 over teachers")
    check(float(w.min()) >= 0.0, "weights must be non-negative")


def test_median_division_is_what_creates_the_signal():
    """The measured claim: removing the /med_i step takes the criterion from
    0.989 to 0.500. Here, structurally: with the 13.8x real scale gap, the
    largest-JS teacher wins on every token unless divided out."""
    med = torch.tensor([6.8e-4, 2.1e-3, 1.5e-4])
    # Every teacher at exactly its own median -> after division all r = 1, so a
    # correct implementation must return exactly uniform.
    js = med.reshape(1, 1, 3).expand(2, 4, 3).clone()
    w = build_token_js_weights(js, med)
    check(torch.allclose(w, torch.full((2, 4, 3), 1 / 3), atol=1e-6),
          f"teachers at their own medians must weight uniformly, got {w[0, 0].tolist()}")
    # Without dividing, RL-Code (median 13.8x RL-IF's) would dominate.
    w_raw = torch.softmax(torch.log1p(js / torch.ones(3)), dim=-1)
    check(w_raw[0, 0].argmax().item() == 1,
          "sanity: undivided, the largest-scale teacher should win")


def test_log1p_must_come_after_the_division():
    """JS ~ 4e-4, and log(1+x) == x there, so log1p on the UNDIVIDED JS is the
    identity -- the ordering mistake that scored 0.718 instead of 0.989.

    The fixture deliberately uses medians DIFFERENT from the JS values: setting
    med == js makes every r exactly 1, which is uniform by design and would hide
    whatever the implementation does.
    """
    js = torch.tensor([[[4e-4, 8e-4, 1e-4]]])
    wrong = torch.softmax(torch.log1p(js), dim=-1)          # log1p first
    plain = torch.softmax(js, dim=-1)                        # no log1p at all
    check(torch.allclose(wrong, plain, atol=1e-6),
          "log1p on raw JS should be indistinguishable from no log1p (it is a no-op)")

    right = build_token_js_weights(js, torch.tensor([1e-3, 1e-3, 1e-3]))
    check(not torch.allclose(right, plain, atol=1e-3),
          f"dividing first must give a materially different answer; got "
          f"{right[0, 0].tolist()} vs {plain[0, 0].tolist()}")
    # And it must still rank by r, not by raw JS magnitude.
    check(right[0, 0].argmax().item() == 1, "should follow the largest r")


def test_log1p_tames_the_tail():
    """What log1p actually buys, stated as the report measures it.

    🔴 It does NOT bound the top weight: at r=2105 even log1p saturates (log1p
    gives 7.65 vs 0.69 for r=1, and softmax of that is 0.998). The measured
    property is a ~4-orders-of-magnitude drop in the FRACTION of saturated
    tokens -- 0.2314 for softmax(r) versus 9.71e-06 for softmax(log(1+r)).

    The mechanism is tested directly rather than by trying to reproduce the real
    marginal: the measured r (median 0.87, P99 40.8, max 2105, P(max>10)=24.7%)
    is heavier-tailed than any single lognormal, and fitting one produces a
    fixture whose saturation rate is an artefact of the fit rather than of the
    formula. The exact property is about the softmax LOGIT GAP.
    """
    med = torch.ones(3) * 1e-3

    # For a fixed multiplicative gap between the top two teachers -- which is the
    # real regime, since the cross-teacher term is ~5% of a shared per-token term
    # -- the raw logit gap grows LINEARLY in r while the log1p gap approaches the
    # constant log(ratio). That is the whole compression, and it is exact.
    prev_raw = prev_log = 0.0
    for scale in (1.0, 10.0, 100.0, 1000.0):
        r = torch.tensor([[[1.05 * scale, 1.0 * scale, 0.95 * scale]]])
        gap_raw = float(r[0, 0, 0] - r[0, 0, 1])
        gap_log = float(torch.log1p(r[0, 0, 0]) - torch.log1p(r[0, 0, 1]))
        check(gap_raw > prev_raw * 5, f"raw gap should grow ~linearly at r~{scale}")
        check(gap_log < np.log(1.05) + 1e-3,
              f"log1p gap must stay bounded by log(1.05)={np.log(1.05):.4f}, "
              f"got {gap_log:.4f} at r~{scale}")
        prev_raw, prev_log = gap_raw, gap_log
    # ...so at large r the raw form saturates and the log1p form does not.
    big = torch.tensor([[[1.05, 1.0, 0.95]]]) * 100.0
    check(float(torch.softmax(big, dim=-1).max()) > 0.99,
          "sanity: softmax(r) saturates once r is large, even at a 5% gap")
    check(float(build_token_js_weights(big * 1e-3, med).max()) < 0.4,
          "log1p must NOT saturate at the same point")

    # The single-point behaviour at the extreme tail, asserted as what it is
    # rather than what would be convenient: log1p thins the tail, it does not cap
    # it. Measured saturation is 9.71e-06 for this form vs 0.2314 for softmax(r)
    # -- a rate, not a bound.
    extreme = build_token_js_weights(torch.tensor([[[2.105, 1e-3, 1e-3]]]), med)
    check(float(extreme.max()) > 0.99,
          "at r=2105 log1p is expected to saturate too; it thins the tail, not caps it")


def test_ordering_is_preserved():
    """log1p and softmax both preserve order, so the teacher with the largest r
    must always hold the largest weight. This is the property the 0.989 figure
    measures."""
    g = torch.Generator().manual_seed(11)
    js = torch.rand(6, 9, 3, generator=g) * 3e-3
    med = torch.tensor([6.8e-4, 2.1e-3, 1.5e-4])
    w = build_token_js_weights(js, med)
    check(torch.equal((js / med.reshape(1, 1, 3)).argmax(-1), w.argmax(-1)),
          "argmax(r) and argmax(weight) must agree on every token")


def test_temperature_sharpens_without_reordering():
    js = torch.rand(4, 5, 3, generator=torch.Generator().manual_seed(12)) * 2e-3
    med = torch.tensor([6.8e-4, 2.1e-3, 1.5e-4])
    w1 = build_token_js_weights(js, med, temperature=1.0)
    w_sharp = build_token_js_weights(js, med, temperature=0.3)
    check(float(w_sharp.max(-1).values.mean()) > float(w1.max(-1).values.mean()),
          "lower temperature must sharpen")
    check(torch.equal(w1.argmax(-1), w_sharp.argmax(-1)),
          "temperature must not reorder teachers")


def test_weights_reject_bad_medians():
    js = torch.rand(2, 3, 3) * 1e-3
    for bad, what in [
        (torch.tensor([1e-3, 0.0, 1e-3]), "a zero median (division by zero)"),
        (torch.tensor([1e-3, -1e-4, 1e-3]), "a negative median"),
        (torch.tensor([1e-3, 1e-3]), "the wrong number of medians"),
    ]:
        try:
            build_token_js_weights(js, bad)
            check(False, f"must reject {what}")
        except ValueError:
            check(True, "")
    try:
        build_token_js_weights(js, torch.tensor([1e-3] * 3), temperature=0.0)
        check(False, "must reject temperature=0")
    except ValueError:
        check(True, "")


# ─────────────────────── 3. the median must be frozen ────────────────────────


def test_tracker_is_uniform_during_warmup_then_freezes():
    tr = JsMedianTracker(n_teachers=3, warmup_steps=3)
    mask = torch.ones(2, 5)
    for step in range(2):
        tr.observe(torch.rand(2, 5, 3) * 1e-3, mask)
        check(not tr.is_ready, f"must not be ready after {step + 1}/3 warmup steps")
    tr.observe(torch.rand(2, 5, 3) * 1e-3, mask)
    check(tr.is_ready, "must freeze at warmup_steps")
    check(tr.frozen_at_step == 3, f"frozen_at_step {tr.frozen_at_step} != 3")
    frozen = tr.median.clone()
    # 🔴 The property that matters: later batches must not move it.
    for _ in range(5):
        tr.observe(torch.rand(2, 5, 3) * 10.0, mask)      # wildly different scale
        check(torch.equal(tr.median, frozen), "a frozen median must never move again")


def test_tracker_ignores_padding():
    """Padding is a large block of identical values; counting it drags the
    median toward the pad position's JS rather than the data's."""
    js = torch.full((2, 10, 2), 5e-3)
    js[:, 5:, :] = 1e-9                       # "padding" region, tiny JS
    mask = torch.zeros(2, 10)
    mask[:, :5] = 1.0
    tr = JsMedianTracker(n_teachers=2, warmup_steps=1)
    tr.observe(js, mask)
    check(abs(float(tr.median[0]) - 5e-3) < 1e-9,
          f"median must come from masked-in tokens only, got {float(tr.median[0]):.3e}")


def test_tracker_accepts_supplied_medians():
    tr = JsMedianTracker(n_teachers=3, initial=[6.8e-4, 2.1e-3, 1.5e-4])
    check(tr.is_ready, "supplied medians must be immediately ready")
    check(tr.frozen_at_step == 0, "supplied medians mean no warmup")
    before = tr.median.clone()
    tr.observe(torch.rand(2, 3, 3), torch.ones(2, 3))
    check(torch.equal(tr.median, before), "observe() must be a no-op once ready")


def test_tracker_rejects_bad_input():
    for kw, what in [
        (dict(n_teachers=3, initial=[1e-3, 0.0, 1e-3]), "a zero supplied median"),
        (dict(n_teachers=3, initial=[1e-3, 1e-3]), "the wrong count of medians"),
        (dict(n_teachers=3, warmup_steps=0), "warmup_steps=0 with no medians"),
    ]:
        try:
            JsMedianTracker(**kw)
            check(False, f"must reject {what}")
        except ValueError:
            check(True, "")
    tr = JsMedianTracker(n_teachers=3, warmup_steps=2)
    try:
        tr.observe(torch.rand(2, 4, 2), torch.ones(2, 4))     # 2 teachers, not 3
        check(False, "must reject a teacher-count mismatch")
    except ValueError:
        check(True, "")


def test_tracker_raises_on_all_zero_js():
    """A teacher identical to the student gives median 0, and r = JS/0. Better to
    fail loudly than to emit inf."""
    tr = JsMedianTracker(n_teachers=1, warmup_steps=1)
    try:
        tr.observe(torch.zeros(2, 4, 1), torch.ones(2, 4))
        check(False, "an all-zero JS must raise, not produce a 0 divisor")
    except RuntimeError:
        check(True, "")


# ──────────────── 4. the reduction, and the existing arms ────────────────────


def test_token_weights_route_per_token():
    """The point of the arm: two tokens in the SAME response can follow
    different teachers. Impossible with a [B, N] weight matrix."""
    teachers = [torch.full((1, 2, 4), float(i)) for i in range(3)]
    w = torch.zeros(1, 2, 3)
    w[0, 0, 0] = 1.0        # token 0 -> teacher 0
    w[0, 1, 2] = 1.0        # token 1 -> teacher 2
    routed = select_routed_teacher_logprobs(teachers, w)
    check(float(routed[0, 0, 0]) == 0.0, "token 0 must take teacher 0")
    check(float(routed[0, 1, 0]) == 2.0, "token 1 must take teacher 2")


def test_uniform_token_weights_equal_uniform_sample_weights():
    """A uniform [B, T, N] must reduce to exactly what the existing `uniform`
    arm produces -- this is the bridge that makes the warmup steps a defined
    objective rather than a new one."""
    teachers = [_logprobs(2, 4, 6, 20 + i) for i in range(3)]
    per_sample = select_routed_teacher_logprobs(
        teachers,
        build_domain_weights(None, ORDER, "cpu", weighting="uniform", batch_size=2),
    )
    per_token = select_routed_teacher_logprobs(teachers, torch.full((2, 4, 3), 1 / 3))
    check(torch.allclose(per_sample, per_token, atol=1e-6),
          "uniform per-token must equal uniform per-sample")


def test_existing_per_sample_path_is_unchanged():
    """Regression guard for the five arms that are training right now. The
    [B, N] branch must be bit-identical to hand-computing the same reduction."""
    teachers = [_logprobs(3, 5, 7, 30 + i) for i in range(3)]
    for weighting in ("uniform", "random", "fixed:code", "domain_routing"):
        kw = dict(domain_order=ORDER, device="cpu", weighting=weighting)
        if weighting == "domain_routing":
            w = build_domain_weights(["math", "code", "if"], **kw)
        else:
            w = build_domain_weights(
                None, batch_size=3, generator=torch.Generator().manual_seed(1), **kw
            )
        check(w.shape == (3, 3), f"{weighting}: weights must stay [B, N], got {tuple(w.shape)}")
        got = select_routed_teacher_logprobs(teachers, w)
        want = sum(w[:, i].reshape(3, 1, 1) * teachers[i] for i in range(3))
        check(torch.allclose(got, want, atol=1e-6), f"{weighting}: reduction changed")


def test_permute_not_reshape():
    """[B,T,N] -> [N,B,T] is a transpose. A reshape would silently reinterpret
    the strides and mix tokens across teachers; this fixture would then produce
    a different answer."""
    b, t, n, k = 2, 3, 3, 2
    teachers = [torch.full((b, t, k), float(i)) for i in range(n)]
    w = torch.zeros(b, t, n)
    w[..., 1] = 1.0                       # every token -> teacher 1
    routed = select_routed_teacher_logprobs(teachers, w)
    check(torch.allclose(routed, torch.ones(b, t, k)),
          f"all-teacher-1 routing must give exactly 1.0, got {routed.flatten()[:4].tolist()}")


def test_reduction_rejects_bad_shapes():
    teachers = [_logprobs(2, 4, 5, 40 + i) for i in range(3)]
    for bad, what in [
        (torch.full((2, 5, 3), 1 / 3), "T mismatch"),
        (torch.full((3, 4, 3), 1 / 3), "B mismatch"),
        (torch.full((2, 4, 2), 0.5), "teacher-count mismatch"),
        (torch.full((2, 4, 3, 1), 1 / 3), "a 4-dim weight tensor"),
    ]:
        try:
            select_routed_teacher_logprobs(teachers, bad)
            check(False, f"must reject {what}")
        except ValueError:
            check(True, "")


# ───────────────────────────── 5. metrics ────────────────────────────────────


def test_metrics_report_the_three_deciding_numbers():
    js = torch.rand(2, 6, 3, generator=torch.Generator().manual_seed(50)) * 2e-3
    med = torch.tensor([6.8e-4, 2.1e-3, 1.5e-4])
    w = build_token_js_weights(js, med)
    mask = torch.ones(2, 6)
    mask[1, 4:] = 0.0
    m = compute_token_js_metrics(js, w, mask, ORDER, med)
    for key in ("mt_opd/js/w_math/mean", "mt_opd/js/onehot_frac",
                "mt_opd/js/r_p999", "mt_opd/js/weight_spread_mean"):
        check(key in m, f"missing metric {key}")
    total = sum(m[f"mt_opd/js/w_{d}/mean"] for d in ORDER)
    check(abs(total - 1.0) < 1e-4,
          f"mean weights must sum to 1 across teachers, got {total:.6f}")
    check(m["mt_opd/js/onehot_frac"] == 0.0,
          "this form should not saturate on well-scaled input")


def test_metrics_ignore_padding():
    js = torch.zeros(1, 4, 3)
    js[0, :2] = torch.tensor([1e-3, 2e-3, 3e-3])
    js[0, 2:] = 9.0                                  # "padding" garbage
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    med = torch.tensor([1e-3, 1e-3, 1e-3])
    m = compute_token_js_metrics(js, build_token_js_weights(js, med), mask, ORDER, med)
    check(abs(m["mt_opd/js/js_math/mean"] - 1e-3) < 1e-9,
          f"masked-out tokens must not enter the metrics, got {m['mt_opd/js/js_math/mean']:.3e}")


# ──────────────────────── 6. end-to-end, one pass ────────────────────────────


def test_end_to_end_shapes_and_finiteness():
    """The whole chain on realistic shapes, including the bf16 inputs the real
    batch carries and the resulting reward."""
    b, t, k, n = 2, 12, 128, 3
    student = _logprobs(b, t, k, 60).bfloat16()
    teachers = [_logprobs(b, t, k, 70 + i).bfloat16() for i in range(n)]
    mask = torch.ones(b, t)
    mask[1, 8:] = 0.0

    js = compute_token_js(teachers, student)
    check(js.dtype == torch.float32, f"JS must be computed in fp32, got {js.dtype}")
    check(bool(torch.isfinite(js).all()), "JS must be finite")

    tr = JsMedianTracker(n_teachers=n, warmup_steps=1)
    tr.observe(js, mask)
    w = build_token_js_weights(js, tr.median)
    routed = select_routed_teacher_logprobs(teachers, w)
    check(routed.shape == (b, t, k), f"routed shape {tuple(routed.shape)}")
    check(bool(torch.isfinite(routed.float()).all()), "routed log-probs must be finite")

    # The reward the trainer builds from it (only_stu closed form).
    s = student.float()
    rm = -(s - routed.float()) * torch.softmax(s, dim=-1)
    rm = rm * mask.unsqueeze(-1)
    check(bool(torch.isfinite(rm).all()), "reward must be finite")
    check(float(rm[1, 8:].abs().max()) == 0.0, "masked tokens must carry no reward")


def test_routed_logprobs_stay_in_range():
    """A weighted mean of log-probs must lie between the min and max teacher, at
    every token. Catches any axis mix-up that a shape check would pass."""
    b, t, k, n = 2, 6, 10, 3
    student = _logprobs(b, t, k, 80)
    teachers = [_logprobs(b, t, k, 90 + i) for i in range(n)]
    js = compute_token_js(teachers, student)
    tr = JsMedianTracker(n_teachers=n, warmup_steps=1)
    tr.observe(js, torch.ones(b, t))
    routed = select_routed_teacher_logprobs(teachers, build_token_js_weights(js, tr.median))
    stacked = torch.stack(teachers, dim=0)
    check(bool((routed >= stacked.min(0).values - 1e-5).all()
               and (routed <= stacked.max(0).values + 1e-5).all()),
          "routed log-probs must lie within the teachers' envelope")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            FAILS.append(f"{fn.__name__} raised {type(e).__name__}: {e}")
            traceback.print_exc()
    print(f"\n{len(tests)} tests, {N} assertions, {len(FAILS)} failed")
    for f in FAILS:
        print(f"  FAIL {f}")
    sys.exit(1 if FAILS else 0)
