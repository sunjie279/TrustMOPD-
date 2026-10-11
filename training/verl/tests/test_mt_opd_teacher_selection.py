"""Regression tests for MT-OPD teacher-selection strategies.

Four strategies share one call site, so the risk is not that one crashes -- it
is that two of them quietly produce the same tensor and a "random teacher" run
turns out to have been distilling from a teacher average all along. These tests
therefore pin the *distinguishing* behaviour of each mode:

  domain_routing  one-hot by the data's domain label
  uniform         1/N each -> select_routed_teacher_logprobs AVERAGES the
                  teachers, i.e. distils from a blend that no real teacher is
  random          one-hot on a uniformly drawn teacher, independently per sample
                  -> distils from exactly ONE real teacher per sample
  fixed:<domain>  one-hot on the SAME named teacher for every sample
                  -> the single-teacher ablation

`uniform` and `random` agree in expectation but never on a given batch (unless
the teachers agree), which is what `test_uniform_and_random_are_different_targets`
asserts against actual routed log-probs rather than against the weight matrix.

`fixed:*` is the mode most at risk of silently degrading: it must be handled
above the `domains is None` fallback, or a single-teacher run becomes a uniform
blend of all three while still logging the label "fixed:math". The tests below
assert that directly rather than only checking the one-hot shape.

Run: pytest tests/test_mt_opd_teacher_selection.py -q
"""

import numpy as np
import pytest
import torch

from verl.workers.actor.mt_opd import (
    build_domain_weights,
    select_routed_teacher_logprobs,
)

ORDER = ["math", "code", "if"]


def _teachers(b=4, t=3, k=2):
    """Three teachers whose log-probs are constant but mutually distinct.

    Distinct values are the whole point: if the teachers agreed, averaging and
    picking would coincide and the tests could not tell the modes apart.
    """
    return [torch.full((b, t, k), v) for v in (-1.0, -2.0, -6.0)]


# --------------------------------------------------------------------------
# domain_routing: unchanged behaviour
# --------------------------------------------------------------------------


def test_domain_routing_is_one_hot_on_the_label():
    w = build_domain_weights(
        ["if", "math", "code", "math"], domain_order=ORDER, device="cpu"
    )
    assert w.tolist() == [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ]


def test_domain_routing_unknown_label_falls_back_to_uniform():
    w = build_domain_weights(["math", "physics"], domain_order=ORDER, device="cpu")
    assert w[0].tolist() == [1.0, 0.0, 0.0]
    assert w[1].tolist() == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_domain_routing_rejects_a_batch_where_nothing_matches():
    """The failure this catches is a whole-run one, not a stray row.

    A fused dataset labels rows math_if/code_if; teacher_domains is math/code/if.
    Per-row fallback would send *every* row to uniform, so a run configured as
    domain_routing would in fact be a blended-teacher run -- indistinguishable
    from a correct one in the logs.
    """
    with pytest.raises(ValueError, match="matched none"):
        build_domain_weights(
            ["math_if", "code_if"] * 4, domain_order=ORDER, device="cpu"
        )


def test_domain_routing_tolerates_a_partial_mismatch():
    """One odd label is a data blemish, not a misconfiguration -- still allowed."""
    w = build_domain_weights(
        ["math", "physics", "if"], domain_order=ORDER, device="cpu"
    )
    assert w[0].tolist() == [1.0, 0.0, 0.0]
    assert w[1].tolist() == pytest.approx([1 / 3] * 3)
    assert w[2].tolist() == [0.0, 0.0, 1.0]


def test_unmatched_labels_are_fine_for_random_and_uniform():
    """Neither mode consults the label, so mislabelled data must not raise."""
    for mode in ("uniform", "random"):
        w = build_domain_weights(
            ["math_if", "code_if"] * 4, domain_order=ORDER, device="cpu",
            weighting=mode, generator=torch.Generator().manual_seed(0),
        )
        assert w.shape == (8, 3)
        assert w.sum(dim=-1).tolist() == pytest.approx([1.0] * 8)


# --------------------------------------------------------------------------
# uniform
# --------------------------------------------------------------------------


def test_uniform_ignores_labels_and_splits_evenly():
    w = build_domain_weights(
        ["math", "code"], domain_order=ORDER, device="cpu", weighting="uniform"
    )
    assert w.shape == (2, 3)
    assert w.flatten().tolist() == pytest.approx([1 / 3] * 6)


def test_uniform_averages_teacher_logprobs():
    """The defining property: the routed target is a value NO teacher holds."""
    teachers = _teachers(b=2)
    w = build_domain_weights(
        ["math", "code"], domain_order=ORDER, device="cpu", weighting="uniform"
    )
    routed = select_routed_teacher_logprobs(teachers, w)
    assert routed.flatten().tolist() == pytest.approx([-3.0] * routed.numel())
    for t in teachers:
        assert not torch.allclose(routed, t), "uniform must not equal any one teacher"


# --------------------------------------------------------------------------
# random
# --------------------------------------------------------------------------


def test_random_is_one_hot_per_sample():
    g = torch.Generator().manual_seed(0)
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="random",
        generator=g, batch_size=64,
    )
    assert w.shape == (64, 3)
    # exactly one teacher per sample, weight exactly 1 -- not a soft mixture
    assert w.sum(dim=-1).tolist() == pytest.approx([1.0] * 64)
    assert set(w.flatten().tolist()) == {0.0, 1.0}


def test_random_routes_to_a_real_teacher_not_a_blend():
    teachers = _teachers(b=32)
    g = torch.Generator().manual_seed(1)
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="random",
        generator=g, batch_size=32,
    )
    routed = select_routed_teacher_logprobs(teachers, w)
    vals = {round(v, 4) for v in routed[:, 0, 0].tolist()}
    # every sample carries some teacher's exact value, never an average
    assert vals <= {-1.0, -2.0, -6.0}
    assert len(vals) > 1, "seed 1 should hit more than one teacher over 32 samples"


def test_random_needs_no_domain_column():
    """The reason this mode exists: a fused dataset has no math/code/if label.

    Domain routing would raise; random must not, and must not silently degrade
    to uniform either (checked via the one-hot property).
    """
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="random",
        generator=torch.Generator().manual_seed(2), batch_size=8,
    )
    assert w.sum(dim=-1).tolist() == pytest.approx([1.0] * 8)
    assert (w == 1.0).sum().item() == 8


def test_random_ignores_labels_when_present():
    """Labels must not leak into the draw -- otherwise 'random' is just routing.

    Same seed, contradictory labels: identical weights proves independence.
    """
    kw = dict(domain_order=ORDER, device="cpu", weighting="random")
    a = build_domain_weights(
        ["math"] * 16, generator=torch.Generator().manual_seed(3), **kw
    )
    b = build_domain_weights(
        ["if"] * 16, generator=torch.Generator().manual_seed(3), **kw
    )
    assert torch.equal(a, b)


def test_random_is_independent_per_sample():
    """A single draw broadcast over the batch would also pass the one-hot test."""
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="random",
        generator=torch.Generator().manual_seed(4), batch_size=128,
    )
    picked = w.argmax(dim=-1)
    assert picked.unique().numel() == 3, "all three teachers should appear"
    # rough uniformity: each teacher within 2x of the 1/3 expectation
    counts = torch.bincount(picked, minlength=3).tolist()
    assert all(128 / 6 < c < 128 / 1.5 for c in counts), counts


def test_random_is_reproducible_from_the_seed():
    kw = dict(
        domains=None, domain_order=ORDER, device="cpu",
        weighting="random", batch_size=20,
    )
    a = build_domain_weights(generator=torch.Generator().manual_seed(7), **kw)
    b = build_domain_weights(generator=torch.Generator().manual_seed(7), **kw)
    c = build_domain_weights(generator=torch.Generator().manual_seed(8), **kw)
    assert torch.equal(a, b), "same seed must replay a run exactly"
    assert not torch.equal(a, c), "different seeds must actually differ"


# --------------------------------------------------------------------------
# fixed:<domain> -- the single-teacher ablation
# --------------------------------------------------------------------------


def test_fixed_is_one_hot_on_the_named_teacher():
    for i, name in enumerate(ORDER):
        w = build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting=f"fixed:{name}",
            batch_size=6,
        )
        expected = [0.0] * 3
        expected[i] = 1.0
        assert w.shape == (6, 3)
        assert w.tolist() == [expected] * 6, name


def test_fixed_does_not_degrade_to_uniform():
    """The exact bug a misplaced branch causes.

    `fixed:*` must be handled before the `domains is None or uniform` fallback.
    Falling through there returns 1/N everywhere, which still sums to 1 per row
    and so passes any shape/normalisation check -- the run would distil from a
    three-teacher blend while the log said "fixed:math".
    """
    uni = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="uniform", batch_size=6
    )
    for name in ORDER:
        w = build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting=f"fixed:{name}",
            batch_size=6,
        )
        assert not torch.allclose(w, uni), f"fixed:{name} collapsed to uniform"
        assert set(w.flatten().tolist()) == {0.0, 1.0}, name


def test_fixed_routes_to_that_exact_teacher_not_a_blend():
    """The defining property, asserted on the tensor the reward consumes."""
    teachers = _teachers(b=8)
    for i, name in enumerate(ORDER):
        w = build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting=f"fixed:{name}",
            batch_size=8,
        )
        routed = select_routed_teacher_logprobs(teachers, w)
        assert torch.allclose(routed, teachers[i]), name
        # and it is NOT the uniform average (-3.0) that a fallthrough would give
        assert not torch.allclose(routed, torch.full_like(routed, -3.0)), name


def test_the_three_fixed_arms_are_mutually_distinct():
    """Three ablation arms that produced the same target would be one arm."""
    teachers = _teachers(b=8)
    routed = [
        select_routed_teacher_logprobs(
            teachers,
            build_domain_weights(
                None, domain_order=ORDER, device="cpu",
                weighting=f"fixed:{name}", batch_size=8,
            ),
        )
        for name in ORDER
    ]
    for i in range(len(routed)):
        for j in range(i + 1, len(routed)):
            assert not torch.allclose(routed[i], routed[j]), (ORDER[i], ORDER[j])


def test_fixed_needs_no_domain_column():
    """Same reason `random` exists: a fused dataset labels rows math_if/code_if,
    which match no teacher domain. Domain routing raises on that data; fixed
    must not, and must stay one-hot rather than falling back to uniform."""
    w = build_domain_weights(
        ["math_if", "code_if"] * 4, domain_order=ORDER, device="cpu",
        weighting="fixed:code",
    )
    assert w.tolist() == [[0.0, 1.0, 0.0]] * 8


def test_fixed_ignores_labels_when_present():
    """A label must not be able to pull a sample away from the pinned teacher."""
    a = build_domain_weights(
        ["math"] * 8, domain_order=ORDER, device="cpu", weighting="fixed:if"
    )
    b = build_domain_weights(
        ["code"] * 8, domain_order=ORDER, device="cpu", weighting="fixed:if"
    )
    assert torch.equal(a, b)
    assert a.tolist() == [[0.0, 0.0, 1.0]] * 8


def test_fixed_is_deterministic_without_a_generator():
    """Unlike random, fixed takes no RNG -- two calls must be bit-identical."""
    kw = dict(
        domains=None, domain_order=ORDER, device="cpu",
        weighting="fixed:math", batch_size=16,
    )
    assert torch.equal(build_domain_weights(**kw), build_domain_weights(**kw))


def test_fixed_unknown_teacher_raises_rather_than_falling_back():
    """A typo must fail loudly. Pinning to a non-existent teacher would give an
    all-zero weight row -- zero reward, no gradient, for the whole run -- and
    silently degrading to uniform would be just as wrong."""
    for bad in ("fixed:mathh", "fixed:physics", "fixed:"):
        with pytest.raises(ValueError, match="not in teacher_domains"):
            build_domain_weights(
                None, domain_order=ORDER, device="cpu", weighting=bad,
                batch_size=4,
            )


def test_fixed_never_yields_an_all_zero_row():
    """Restates the above as the property that actually matters downstream:
    softmax over an all-zero weight row silently kills the sample's gradient."""
    for name in ORDER:
        w = build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting=f"fixed:{name}",
            batch_size=8,
        )
        assert w.sum(dim=-1).tolist() == pytest.approx([1.0] * 8), name


def test_fixed_works_with_two_teachers():
    w = build_domain_weights(
        None, domain_order=["math", "if"], device="cpu", weighting="fixed:if",
        batch_size=5,
    )
    assert w.tolist() == [[0.0, 1.0]] * 5


def test_fixed_argmax_recovers_the_pinned_teacher_name():
    """The trainer relabels `domains` from the weight matrix for `fixed:` too,
    so that mt_opd/domain/* groups by teacher instead of by the data's
    math_if/code_if label. Under fixed every row must recover the same name --
    which is what makes prompt_share come out exactly 1.0 for that teacher."""
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="fixed:code",
        batch_size=12,
    )
    names = [ORDER[i] for i in w.argmax(dim=-1).tolist()]
    assert names == ["code"] * 12


# --------------------------------------------------------------------------
# the comparison that matters: uniform != random
# --------------------------------------------------------------------------


def test_uniform_and_random_are_different_targets():
    """Both are 'use all three teachers', but they distil from different things.

    Asserted on the routed log-probs, not the weights, because that tensor is
    what compute_distillation_reward actually consumes.
    """
    teachers = _teachers(b=64)
    u = select_routed_teacher_logprobs(
        teachers,
        build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting="uniform",
            batch_size=64,
        ),
    )
    r = select_routed_teacher_logprobs(
        teachers,
        build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting="random",
            generator=torch.Generator().manual_seed(11), batch_size=64,
        ),
    )
    assert not torch.allclose(u, r), "uniform and random must not coincide"
    # uniform is constant across samples; random is not
    assert u[:, 0, 0].unique().numel() == 1
    assert r[:, 0, 0].unique().numel() > 1
    # ...yet they agree in expectation, which is why only the per-batch
    # comparison above can tell them apart
    assert r.mean().item() == pytest.approx(u.mean().item(), abs=1.0)


def test_random_recovers_uniform_only_in_expectation():
    """Averaging many random draws converges to uniform -- the variance is the
    whole difference between the two objectives, so pin that it is real."""
    teachers = _teachers(b=256)
    acc = torch.zeros_like(teachers[0])
    for seed in range(40):
        acc += select_routed_teacher_logprobs(
            teachers,
            build_domain_weights(
                None, domain_order=ORDER, device="cpu", weighting="random",
                generator=torch.Generator().manual_seed(seed), batch_size=256,
            ),
        )
    mean_of_random = (acc / 40)[:, 0, 0].mean().item()
    assert mean_of_random == pytest.approx(-3.0, abs=0.25)


# --------------------------------------------------------------------------
# guardrails
# --------------------------------------------------------------------------


def test_batch_size_required_when_domains_is_none():
    """Without this the old code returned [1, N] and broadcast one sample's
    teacher over the entire batch -- silently wrong, never an error."""
    with pytest.raises(ValueError, match="batch_size"):
        build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting="random"
        )


def test_batch_size_must_agree_with_domains():
    with pytest.raises(ValueError, match="disagrees"):
        build_domain_weights(
            ["math", "code"], domain_order=ORDER, device="cpu", batch_size=5
        )


def test_batch_size_may_agree_with_domains():
    w = build_domain_weights(
        ["math", "code"], domain_order=ORDER, device="cpu", batch_size=2
    )
    assert w.shape == (2, 3)


def test_empty_domain_order_is_rejected():
    for mode in ("domain_routing", "uniform", "random", "fixed:math"):
        with pytest.raises(ValueError, match="domain_order"):
            build_domain_weights(
                ["math"], domain_order=[], device="cpu", weighting=mode
            )


def test_numpy_object_array_of_labels_works():
    """non_tensor_batch hands over numpy object arrays, not python lists."""
    w = build_domain_weights(
        np.array(["code", "if"], dtype=object), domain_order=ORDER, device="cpu"
    )
    assert w.tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_two_teachers_also_works():
    """teacher_domains is configurable; N=3 must not be baked in."""
    w = build_domain_weights(
        None, domain_order=["math", "if"], device="cpu", weighting="random",
        generator=torch.Generator().manual_seed(5), batch_size=32,
    )
    assert w.shape == (32, 2)
    assert w.sum(dim=-1).tolist() == pytest.approx([1.0] * 32)


def test_weights_are_float32_on_requested_device():
    """select_routed_teacher_logprobs casts, but a wrong dtype here would make
    the one-hot comparison in the trainer's argmax path ambiguous."""
    for mode in ("domain_routing", "uniform", "random", "fixed:code"):
        w = build_domain_weights(
            ["math", "code"], domain_order=ORDER, device="cpu", weighting=mode,
            generator=torch.Generator().manual_seed(0),
        )
        assert w.dtype == torch.float32, mode
        assert w.shape == (2, 3), mode


# --------------------------------------------------------------------------
# the trainer's metric-relabelling step
# --------------------------------------------------------------------------


def test_argmax_recovers_the_sampled_teacher_name():
    """The trainer relabels `domains` from the weight matrix so per-domain
    metrics group by the teacher actually used. Pin that round-trip."""
    w = build_domain_weights(
        None, domain_order=ORDER, device="cpu", weighting="random",
        generator=torch.Generator().manual_seed(9), batch_size=24,
    )
    names = [ORDER[i] for i in w.argmax(dim=-1).tolist()]
    assert len(names) == 24
    assert set(names) <= set(ORDER)
    # and the recovered name indexes back to the row that has weight 1
    for row, name in zip(w.tolist(), names, strict=True):
        assert row[ORDER.index(name)] == 1.0


# --------------------------------------------------------------------------
# domain_random: one-hot within the subset the row's own label allows
# --------------------------------------------------------------------------
#
# This mode is the one most at risk of silently becoming `uniform`: unlike
# `random` and `fixed:` it READS the labels, so if it were placed below the
# `domains is None` fallback -- or if any of its validation were softened into a
# fallback -- arm 6 would train the `uniform` objective while still logging
# itself as domain_random. Every test below that asserts a raise is guarding that
# specific substitution, not merely input hygiene.

CHOICES = {"math_if": ["math", "if"], "code_if": ["code", "if"]}


def _domain_random(domains, choices=CHOICES, seed=0, **kw):
    return build_domain_weights(
        domains, domain_order=ORDER, device="cpu", weighting="domain_random",
        generator=torch.Generator().manual_seed(seed), domain_choices=choices, **kw,
    )


def test_domain_random_is_one_hot_per_sample():
    w = _domain_random(["math_if", "code_if"] * 8)
    assert w.shape == (16, 3)
    assert w.dtype == torch.float32
    assert torch.equal(w.sum(dim=-1), torch.ones(16))
    assert set(w.flatten().tolist()) <= {0.0, 1.0}


def test_domain_random_never_leaves_the_allowed_subset():
    """The whole point of the mode: a maths+IF row must never be supervised by
    the code teacher, however the dice fall."""
    n = 200
    w = _domain_random(["math_if"] * n, seed=1)
    picked = {ORDER[i] for i in w.argmax(dim=-1).tolist()}
    assert picked <= {"math", "if"}
    assert "code" not in picked

    w = _domain_random(["code_if"] * n, seed=2)
    picked = {ORDER[i] for i in w.argmax(dim=-1).tolist()}
    assert picked <= {"code", "if"}
    assert "math" not in picked


def test_domain_random_actually_uses_both_allowed_teachers():
    """Guards the degenerate implementation that always picks the first entry --
    which would make this arm `fixed:math` on maths rows, not random."""
    w = _domain_random(["math_if"] * 200, seed=3)
    picked = [ORDER[i] for i in w.argmax(dim=-1).tolist()]
    assert set(picked) == {"math", "if"}, picked[:10]
    # Roughly balanced; a wide band, since this asserts "not pinned", not the RNG.
    share = picked.count("math") / len(picked)
    assert 0.3 < share < 0.7, share


def test_domain_random_is_per_sample_not_per_batch():
    """One draw for the whole batch would broadcast one teacher over every row."""
    w = _domain_random(["math_if"] * 40, seed=4)
    assert len({tuple(r) for r in w.tolist()}) == 2


def test_domain_random_is_reproducible_from_the_seed():
    a = _domain_random(["math_if", "code_if"] * 10, seed=7)
    b = _domain_random(["math_if", "code_if"] * 10, seed=7)
    assert torch.equal(a, b)
    c = _domain_random(["math_if", "code_if"] * 10, seed=8)
    assert not torch.equal(a, c)


def test_domain_random_respects_per_label_subsets_in_one_mixed_batch():
    """The restriction has to be applied row-by-row, not once for the batch."""
    domains = ["math_if"] * 50 + ["code_if"] * 50
    w = _domain_random(domains, seed=5)
    names = [ORDER[i] for i in w.argmax(dim=-1).tolist()]
    assert set(names[:50]) <= {"math", "if"}
    assert set(names[50:]) <= {"code", "if"}


def test_domain_random_accepts_numpy_labels():
    """The trainer passes non_tensor_batch['domain'], which is a numpy array."""
    w = _domain_random(np.array(["math_if", "code_if"], dtype=object))
    assert w.shape == (2, 3)
    assert torch.equal(w.sum(dim=-1), torch.ones(2))


# --- the raises: each one prevents a silent swap to another objective ------


def test_domain_random_without_labels_raises_instead_of_going_uniform():
    with pytest.raises(ValueError, match="requires a per-sample domain label"):
        build_domain_weights(
            None, domain_order=ORDER, device="cpu", weighting="domain_random",
            batch_size=8, domain_choices=CHOICES,
        )


def test_domain_random_without_choices_raises():
    with pytest.raises(ValueError, match="requires domain_choices"):
        build_domain_weights(
            ["math_if"], domain_order=ORDER, device="cpu",
            weighting="domain_random", domain_choices=None,
        )


def test_domain_random_unmapped_label_raises_rather_than_falling_back():
    """A label with no entry must not quietly take the uniform branch."""
    with pytest.raises(ValueError, match="have no entry in domain_choices"):
        _domain_random(["math_if", "something_else"])


def test_domain_random_unknown_teacher_raises():
    """A typo would otherwise be an all-zero weight row: no reward, no gradient."""
    with pytest.raises(ValueError, match="not in teacher_domains"):
        _domain_random(["math_if"], choices={"math_if": ["math", "vision"]})


def test_domain_random_empty_subset_raises():
    with pytest.raises(ValueError, match="is empty"):
        _domain_random(["math_if"], choices={"math_if": []})


def test_domain_random_validates_the_whole_mapping_not_just_drawn_labels():
    """A bad entry must fail on step 1 of every run, not only once a row with
    that label happens to be sampled into a batch."""
    with pytest.raises(ValueError, match="not in teacher_domains"):
        _domain_random(
            ["math_if"] * 4,   # no code_if row present in this batch at all
            choices={"math_if": ["math", "if"], "code_if": ["code", "nope"]},
        )


# --- distinctness from the neighbouring arms ------------------------------


def test_domain_random_is_not_uniform():
    """uniform blends all three; this picks exactly one real teacher."""
    domains = ["math_if", "code_if"] * 8
    dr = _domain_random(domains, seed=6)
    un = build_domain_weights(domains, domain_order=ORDER, device="cpu",
                              weighting="uniform")
    assert not torch.allclose(dr, un)
    # and the routed targets differ, which is what actually reaches the loss
    teachers = _teachers(b=len(domains))
    assert not torch.allclose(
        select_routed_teacher_logprobs(teachers, dr),
        select_routed_teacher_logprobs(teachers, un),
    )


def test_domain_random_is_not_plain_random():
    """plain random may route a maths row to the code teacher; this may not.
    Over 300 maths rows an unrestricted draw hits `code` essentially surely."""
    n = 300
    dr = _domain_random(["math_if"] * n, seed=11)
    rd = build_domain_weights(
        ["math_if"] * n, domain_order=ORDER, device="cpu", weighting="random",
        generator=torch.Generator().manual_seed(11),
    )
    assert "code" not in {ORDER[i] for i in dr.argmax(dim=-1).tolist()}
    assert "code" in {ORDER[i] for i in rd.argmax(dim=-1).tolist()}


def test_domain_random_is_not_fixed():
    dr = _domain_random(["math_if"] * 40, seed=12)
    for name in ("math", "if"):
        fx = build_domain_weights(["math_if"] * 40, domain_order=ORDER,
                                  device="cpu", weighting=f"fixed:{name}")
        assert not torch.equal(dr, fx), name


def test_domain_random_routes_to_a_real_teacher_not_a_blend():
    """The routed log-prob must equal one teacher's exactly -- no averaging."""
    domains = ["math_if"] * 6 + ["code_if"] * 6
    teachers = _teachers(b=len(domains))
    routed = select_routed_teacher_logprobs(teachers, _domain_random(domains, seed=13))
    allowed = {-1.0, -6.0}          # math, if
    for row in routed[:6].reshape(6, -1):
        assert set(row.tolist()) <= allowed, row
    allowed = {-2.0, -6.0}          # code, if
    for row in routed[6:].reshape(6, -1):
        assert set(row.tolist()) <= allowed, row
