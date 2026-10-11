"""Multi-Teacher OPD (MT-OPD) utilities.

Domain-routing helpers for regular OPD (not delta-OPD): per sample, select the
RL teacher matching ``non_tensor_batch["domain"]``, then run the standard
``compute_distillation_reward`` path on the routed teacher log-probs.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

__all__ = [
    "build_domain_weights",
    "select_routed_teacher_logprobs",
    "compute_domain_share_metrics",
    "compute_teacher_conflict_metrics",
    "compute_domain_loss_weights",
    "apply_teacher_conflict_policy",
    # --- token-level JS weighting ---
    "compute_token_js",
    "JsMedianTracker",
    "build_token_js_weights",
    "compute_token_js_metrics",
    # --- multi-proxy teacher via logit arithmetic ---
    "build_multi_proxy_teacher_logprobs",
    "compute_multi_proxy_metrics",
    # --- RL-displacement weighting ---
    "compute_delta_norm",
    "DeltaScaleTracker",
    "build_power_weights",
    "compute_delta_norm_metrics",
]


def _domain_random_weights(
    domains,
    domain_order: list[str],
    device,
    generator: torch.Generator | None,
    b: int,
    n: int,
    domain_choices: dict[str, Sequence[str]] | None,
) -> torch.Tensor:
    """One-hot per sample, drawn from the teacher subset its own label allows.

    Split out of ``build_domain_weights`` only to keep that function readable; it
    is not meant to be called directly. Every failure path raises: this mode reads
    the labels, so a fallback to uniform would silently replace the objective with
    a different one under the same name.
    """
    if not domain_choices:
        raise ValueError(
            "domain_weighting='domain_random' requires domain_choices, e.g. "
            "{'math_if': ['math', 'if'], 'code_if': ['code', 'if']}. Without it "
            "there is no per-label teacher subset to draw from."
        )
    if domains is None:
        raise ValueError(
            "domain_weighting='domain_random' requires a per-sample domain label "
            "(non_tensor_batch['domain']); the label is what selects the teacher "
            "subset. Falling back to uniform here would make this arm identical "
            "to the 'uniform' arm while still reporting itself as 'domain_random'."
        )

    # Resolve label -> teacher indices once, validating the WHOLE mapping before
    # touching the batch: a bad entry must fail on step 1 of every run, not only
    # once a row carrying that label happens to be drawn.
    idx_by_label: dict[str, list[int]] = {}
    for label, names in domain_choices.items():
        names = list(names)
        if not names:
            raise ValueError(
                f"domain_choices[{label!r}] is empty; a row with that label would "
                f"have no teacher to draw from, i.e. an all-zero weight row -- "
                f"zero reward and no gradient."
            )
        missing = [x for x in names if x not in domain_order]
        if missing:
            raise ValueError(
                f"domain_choices[{label!r}] names teacher(s) {missing}, which are "
                f"not in teacher_domains {domain_order}. A one-hot on a "
                f"non-existent teacher would be an all-zero weight row."
            )
        idx_by_label[str(label)] = [domain_order.index(x) for x in names]

    labels = [str(d) for d in domains]
    unmapped = sorted({x for x in labels if x not in idx_by_label})
    if unmapped:
        raise ValueError(
            f"domain_weighting='domain_random': labels {unmapped} have no entry in "
            f"domain_choices {sorted(idx_by_label)}. Add them, or use 'random' if "
            f"any teacher may supervise any row."
        )

    # One draw per sample from that sample's own allowed subset. Drawn one row at
    # a time because the subsets differ in size; B is a batch size (tens), so this
    # loop is not on any hot path.
    weights = torch.zeros(b, n, dtype=torch.float32, device=device)
    for sample_idx, label in enumerate(labels):
        allowed = idx_by_label[label]
        pick = int(torch.randint(0, len(allowed), (1,), generator=generator).item())
        weights[sample_idx, allowed[pick]] = 1.0
    return weights


def _multi_hot_weights(
    domains,
    domain_order: list[str],
    device,
    b: int,
    n: int,
    domain_choices: dict[str, Sequence[str]] | None,
) -> torch.Tensor:
    """Split each row's weight EVENLY over every teacher its label names.

    ``domain_choices={"math_if": ["math", "if"], "code_if": ["code", "if"]}``
    gives a MathIF row ``(0.5, 0, 0.5)`` and a CodeIF row ``(0, 0.5, 0.5)``.

    WHY THIS ARM EXISTS -- it is the correct opponent for ``delta_norm_pow``.
    On data where every row carries two domains, ``domain_routing`` cannot run at
    all: there is no single label to route to, so every row would fall through to
    the uniform branch and the run would be a blended-teacher run wearing a
    routing label. This arm is what a human WOULD write given the multi-label
    annotation, so it is the ceiling that a label-free per-token weighting is
    trying to reach. ``domain_random`` is NOT that ceiling: it draws ONE teacher
    per row from the same subset, so a MathIF row is taught by maths alone half
    the time and by IF alone the other half, never by both at once.

    Deliberately per-SAMPLE ``[B, N]``, matching ``domain_routing``'s shape: the
    point of the comparison is that this arm knows WHICH teachers are relevant
    but not WHERE in the sequence each one applies. Everything downstream --
    ``select_routed_teacher_logprobs``, the reward, the advantage -- is shared
    with every other arm, so the weight matrix stays the only difference.

    Even weights, not tuned ones: any other split would be a second free
    parameter and the arm would stop being a clean reference point.
    """
    if not domain_choices:
        raise ValueError(
            "domain_weighting='multi_hot' requires domain_choices, e.g. "
            "+mt_opd.domain_choices_keys=[math_if,code_if] "
            "+mt_opd.domain_choices_values=[math|if,code|if]"
        )
    if domains is None:
        raise ValueError(
            "domain_weighting='multi_hot' needs per-sample domain labels, but "
            "`domains` is None. This arm exists precisely to USE the multi-label "
            "annotation; without it there is nothing to spread the weight over."
        )

    idx_by_label: dict[str, list[int]] = {}
    for label, names in domain_choices.items():
        if not names:
            raise ValueError(
                f"domain_choices[{label!r}] is empty; a row with that label would "
                f"get an all-zero weight row, i.e. no gradient at all."
            )
        missing = [t for t in names if t not in domain_order]
        if missing:
            raise ValueError(
                f"domain_choices[{label!r}] names teacher(s) {missing}, which are "
                f"not in teacher_domains {domain_order}."
            )
        idx_by_label[label] = [domain_order.index(t) for t in names]

    labels = [str(d) for d in domains]
    unknown = sorted(set(labels) - set(idx_by_label))
    if unknown:
        # Raise rather than fall back to uniform: a silent fallback would turn
        # part of the batch into a different objective and the arm would no
        # longer be the reference point it is meant to be.
        raise ValueError(
            f"multi_hot has no domain_choices entry for label(s) {unknown[:5]}; "
            f"known labels are {sorted(idx_by_label)}. Every row must name the "
            f"teachers it should be taught by."
        )

    weights = torch.zeros(b, n, dtype=torch.float32, device=device)
    for sample_idx, label in enumerate(labels):
        allowed = idx_by_label[label]
        weights[sample_idx, allowed] = 1.0 / len(allowed)
    return weights


def build_domain_weights(  # noqa: PLR0912
    domains: Sequence[str] | np.ndarray | None,
    domain_order: list[str],
    device: torch.device | str,
    weighting: str = "domain_routing",
    generator: torch.Generator | None = None,
    batch_size: int | None = None,
    domain_choices: dict[str, Sequence[str]] | None = None,
) -> torch.Tensor:
    """Build a per-sample teacher weight matrix of shape ``[B, N]``.

    Args:
        domains: String domain label per sample (length ``B``).  May be ``None``
            only for ``"uniform"`` and ``"random"``, neither of which reads it.
        domain_order: Ordered list of domain names that matches the teacher
            index ordering (e.g. ``["math", "code", "if"]``).
        device: Target PyTorch device for the returned tensor.
        weighting: Strategy for assigning weights.

            * ``"domain_routing"`` — one-hot: the teacher whose domain matches
              gets weight 1, all others get 0.  Samples whose domain is not in
              ``domain_order`` fall back to uniform.
            * ``"uniform"`` — equal weight ``1/N`` for every teacher.  Note this
              *averages* the teachers' log-probs downstream, distilling from a
              blended teacher that none of the three actually is.
            * ``"random"`` — one-hot on a teacher drawn uniformly at random,
              independently per sample.  Unlike ``"uniform"`` this distils from
              exactly one real teacher per sample; the two differ whenever the
              teachers disagree, which is precisely the multi-teacher case.
              Ignores ``domains`` entirely, so it works on data with no domain
              label (or with labels that do not match ``domain_order``).
            * ``"fixed:<domain>"`` — one-hot on ONE named teacher for every
              sample, e.g. ``"fixed:math"`` gives ``(1, 0, 0)`` under
              ``domain_order=["math", "code", "if"]``.  This is the
              single-teacher ablation: it answers "what does the student learn
              from this teacher alone" while keeping the batch geometry, the
              loaded teacher count and the step cost identical to the
              random/uniform arms, so the weight matrix is the only variable.
              Cross-teacher metrics (``mt_opd/conflict/*``) still work, which is
              how one sees that the discarded teachers did disagree.
              Ignores ``domains`` entirely, like ``"random"``.
            * ``"domain_random"`` — one-hot on a teacher drawn uniformly at
              random from the SUBSET ``domain_choices[label]`` allowed for that
              sample's own domain label.  Sits between ``domain_routing`` (one
              fixed teacher per label) and ``random`` (any teacher for any row),
              and exists for data whose rows are genuinely multi-domain: a MathIF
              row is maths AND instruction-following, so both the ``math`` and the
              ``if`` teacher are plausible supervisors while ``code`` is not.
              With ``domain_choices={"math_if": ["math", "if"],
              "code_if": ["code", "if"]}`` a ``math_if`` row draws from
              {math, if} and never from code.

              Unlike ``"random"`` and ``"fixed:"``, this mode *reads* ``domains``
              and therefore RAISES rather than falling through when the labels are
              missing or unmapped: silently reaching the uniform fallback would
              turn this arm into the ``"uniform"`` arm while still logging itself
              as ``domain_random``, which is exactly the failure the ordering of
              the branches below is arranged to prevent.
        generator: Optional RNG for ``"random"`` and ``"domain_random"``, so a run
            can be reproduced.
        batch_size: Required only when ``domains is None``; there is nothing else
            to infer ``B`` from. Passing it alongside ``domains`` is allowed but
            must agree.
        domain_choices: Required by ``"domain_random"``, ignored otherwise. Maps a
            data domain label to the teacher names a row with that label may draw
            from. Every named teacher must appear in ``domain_order``.

    Returns:
        Float32 tensor of shape ``[B, N]``.
    """
    n = len(domain_order)
    if n < 1:
        raise ValueError("domain_order must be non-empty")
    if domains is None:
        if batch_size is None:
            raise ValueError(
                "build_domain_weights needs batch_size when domains is None, "
                "otherwise B silently collapses to 1 and the weights broadcast "
                "the first sample's teacher over the whole batch"
            )
        b = int(batch_size)
    else:
        b = len(domains)
        if batch_size is not None and int(batch_size) != b:
            raise ValueError(
                f"batch_size ({batch_size}) disagrees with len(domains) ({b})"
            )

    # Checked before the `domains is None` fallback: random routing needs no
    # domain labels at all, so it must not be silently downgraded to uniform.
    if weighting == "random":
        idx = torch.randint(0, n, (b,), device=device, generator=generator)
        weights = torch.zeros(b, n, dtype=torch.float32, device=device)
        weights[torch.arange(b, device=device), idx] = 1.0
        return weights

    # Same reason as `random` for sitting above the `domains is None` fallback:
    # the single-teacher arms run on data whose labels (math_if/code_if) match no
    # teacher domain, so reaching the fallback would turn a "fixed:math" run into
    # a uniform blend of all three -- a different objective wearing the wrong
    # label, and invisible in the logs.
    if weighting.startswith("fixed:"):
        name = weighting.split(":", 1)[1]
        if name not in domain_order:
            raise ValueError(
                f"domain_weighting {weighting!r} names teacher {name!r}, which is "
                f"not in teacher_domains {domain_order}. A one-hot on a "
                f"non-existent teacher would be an all-zero weight row, i.e. a "
                f"zero reward and no gradient for the entire run."
            )
        weights = torch.zeros(b, n, dtype=torch.float32, device=device)
        weights[:, domain_order.index(name)] = 1.0
        return weights

    # Above the `domains is None` fallback for the OPPOSITE reason to the two
    # branches before it: those ignore the labels, this one needs them. Reaching
    # the fallback would silently convert this arm into `uniform`, so every
    # failure mode here raises instead.
    if weighting == "domain_random":
        weights = _domain_random_weights(
            domains, domain_order, device, generator, b, n, domain_choices
        )
        return weights

    # Placed beside domain_random for the same reason: both read the multi-label
    # annotation via domain_choices. They differ in what they do with it --
    # random picks ONE of the named teachers, multi_hot uses ALL of them at once.
    # Must sit ABOVE the `domains is None` fallback: reaching that would turn this
    # arm into uniform.
    if weighting == "multi_hot":
        return _multi_hot_weights(
            domains, domain_order, device, b, n, domain_choices
        )

    if domains is None or weighting == "uniform":
        return torch.full((b, n), 1.0 / n, dtype=torch.float32, device=device)

    weights = torch.zeros(b, n, dtype=torch.float32, device=device)
    domain_to_idx: dict[str, int] = {d: i for i, d in enumerate(domain_order)}
    n_matched = 0
    for sample_idx, d in enumerate(domains):
        teacher_idx = domain_to_idx.get(str(d), -1)
        if teacher_idx >= 0:
            weights[sample_idx, teacher_idx] = 1.0
            n_matched += 1
        else:
            weights[sample_idx] = 1.0 / n
    if n_matched == 0 and b > 0:
        # A stray unmatched label is tolerated above, but *nothing* matching means
        # the data's vocabulary and teacher_domains disagree (e.g. labels
        # math_if/code_if against teachers math/code/if). Every row would then
        # take the uniform branch and the run would silently be a
        # blended-teacher run wearing a domain_routing label.
        raise ValueError(
            f"domain_routing matched none of {b} samples: labels "
            f"{sorted(set(str(d) for d in domains))[:5]} vs teacher_domains "
            f"{domain_order}. Fix the labels, or set domain_weighting to "
            f"'random'/'uniform' if unrouted distillation is what you want."
        )
    return weights


def select_routed_teacher_logprobs(
    teacher_logprobs: list[torch.Tensor],
    domain_weights: torch.Tensor,
) -> torch.Tensor:
    """Combine per-teacher log-probs into a single routed tensor ``[B, T, K]``.

    For domain routing (one-hot rows) this picks one teacher per sample; for
    uniform weighting it averages across teachers.

    ``domain_weights`` may be either:

    * ``[B, N]`` — one weight row per sample (all the original arms). Broadcast
      over the time axis, so every token of a response gets the same teacher.
    * ``[B, T, N]`` — one weight row per **token** (the JS arm). The two
      shapes go down the same reduction below; only the
      reshape differs, so the per-sample path is bit-for-bit unchanged.
    """
    n = len(teacher_logprobs)
    if domain_weights.shape[-1] != n:
        raise ValueError(
            f"domain_weights last dim ({domain_weights.shape[-1]}) must equal "
            f"number of teachers ({n})"
        )
    ref = teacher_logprobs[0]
    if ref.dim() != 3:
        raise ValueError(f"MT-OPD expects [B, T, K] tensors, got {tuple(ref.shape)}")

    stacked = torch.stack(teacher_logprobs, dim=0)  # [N, B, T, K]
    w = domain_weights.to(dtype=stacked.dtype, device=stacked.device)
    if w.dim() == 2:
        w = w.transpose(0, 1).reshape(n, -1, 1, 1)  # [N, B, 1, 1]
    elif w.dim() == 3:
        # [B, T, N] -> [N, B, T, 1]. permute (not reshape): the axes are being
        # reordered, and reshape would silently reinterpret the strides and mix
        # tokens across teachers.
        if w.shape[:2] != ref.shape[:2]:
            raise ValueError(
                f"token-level domain_weights {tuple(w.shape)} must match the "
                f"teacher tensors' [B, T] = {tuple(ref.shape[:2])}"
            )
        w = w.permute(2, 0, 1).unsqueeze(-1)  # [N, B, T, 1]
    else:
        raise ValueError(
            f"domain_weights must be [B, N] or [B, T, N], got {tuple(w.shape)}"
        )
    mixed = (w * stacked).sum(dim=0)
    # Normalise over the candidate axis, so the result is a DISTRIBUTION on the
    # shared candidate set rather than an unnormalised log-vector.
    #
    # `sum_k w_k log q_k` is the log of an unnormalised weighted geometric mean
    # of the teachers; its exponential does not sum to one over the candidate
    # set. The distillation target is the normalised version, and the student is
    # normalised over the same set where the loss is formed, so both sides of
    # the divergence live on one distribution space.
    #
    # For one-hot weights this reduces to the selected teacher renormalised on
    # the candidate set, which is what the single-teacher and routing arms
    # require as well -- so every arm is treated identically here.
    return mixed - torch.logsumexp(mixed, dim=-1, keepdim=True)


# ─────────────────────────── token-level JS weighting ────────────────────────
#
# Independent of everything above: no existing arm reaches any of it, and
# `build_domain_weights` is untouched.
#
# WHY. The five per-sample arms give every token of a response the same teacher.
# This arm weights each token instead, by the per-teacher-median-normalised
# JS(teacher || student):
#
#     w_{i,t} = softmax_i( log(1 + JS_{i,t} / med_i) )
#
# Entropy and perplexity are not used as the signal: on rollouts generated BY
# MixSFT both rank teachers by "who moved least from MixSFT".


def compute_token_js(
    teacher_logprobs: list[torch.Tensor],
    student_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Per-token JS divergence between each teacher and the student: ``[B, T, N]``.

    Both inputs are log-probs over the **student's own top-K ids** (``only_stu``),
    so the K axis is the same candidate set for every teacher and for the
    student. They are renormalised over that axis before comparing: a top-K slice
    of a vocabulary distribution does not sum to 1, and JS between two
    sub-probability vectors is not a divergence. On this setup the slice holds
    ~99.9% of both models' mass (measured: ``student_p_sum_intersection`` 0.9993,
    ``teacher_p_sum_intersection`` 0.9991), so the renormalised quantity is a
    tight approximation of the full-vocabulary JS.

    JS is computed in log space via ``logaddexp`` -- with JS medians around
    ``1e-4``, forming ``m = (p+q)/2`` in probability space then taking a log
    loses most of the significant digits.

    Returns:
        ``[B, T, N]`` float32, clamped at 0.
    """
    if not teacher_logprobs:
        raise ValueError("compute_token_js needs at least one teacher")
    if student_logprobs.dim() != 3:
        raise ValueError(
            f"student_logprobs must be [B, T, K], got {tuple(student_logprobs.shape)}"
        )

    # float32 throughout: the quantities of interest are ~1e-4 and bf16 has ~3
    # decimal digits, which would quantise the entire signal away.
    s_lp = student_logprobs.detach().float()
    s_lp = s_lp - torch.logsumexp(s_lp, dim=-1, keepdim=True)
    q = s_lp.exp()

    out = []
    for i, t in enumerate(teacher_logprobs):
        if t.shape != student_logprobs.shape:
            raise ValueError(
                f"teacher {i} log-probs {tuple(t.shape)} do not match student "
                f"{tuple(student_logprobs.shape)}; JS needs the same candidate set"
            )
        t_lp = t.detach().float()
        t_lp = t_lp - torch.logsumexp(t_lp, dim=-1, keepdim=True)
        p = t_lp.exp()

        log_m = torch.logaddexp(t_lp, s_lp) - float(np.log(2.0))
        kl_pm = (p * (t_lp - log_m)).sum(dim=-1)
        kl_qm = (q * (s_lp - log_m)).sum(dim=-1)
        out.append(0.5 * (kl_pm + kl_qm))

    js = torch.stack(out, dim=-1)  # [B, T, N]
    # 🔴 Clamp at 0. JS is non-negative analytically, but FP32 log_softmax
    # rounding produces small negatives (measured: 703 rows in 2.8M, down to
    # -3.5e-8). Left alone they become negative weights downstream.
    return torch.nan_to_num(js, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)


class JsMedianTracker:
    """Holds the per-teacher JS median ``med_i``, then freezes it.

    🔴 **Why this is a stateful object and not one line in the training loop.**
    ``med_i`` must NOT be recomputed from the current batch. The three teachers'
    natural JS scales differ by an order of magnitude, so ``med_i`` is what makes
    the teachers comparable at all. Estimating it per batch feeds the batch's own domain
    composition back into the normaliser: an all-maths batch raises RL-Math's
    median, which shrinks its own ``r``, which cancels the very signal being
    measured.

    So: accumulate over the first ``warmup_steps`` steps -- long enough for the
    domain mix to average out -- then freeze and never update again. During
    warmup the weights are uniform, which makes those steps a defined objective
    (identical to the ``uniform`` arm) rather than a half-calibrated one.

    Medians can also be supplied outright (``initial``), in which case there is
    no warmup at all; pass the values from an offline calibration pass to make a
    run exactly reproducible.
    """

    def __init__(
        self,
        n_teachers: int,
        warmup_steps: int = 10,
        initial: Sequence[float] | None = None,
        max_samples_per_teacher: int = 200_000,
    ):
        if n_teachers < 1:
            raise ValueError("n_teachers must be >= 1")
        if initial is None and warmup_steps < 1:
            raise ValueError(
                "warmup_steps must be >= 1 when no initial medians are given: "
                "with no warmup and no calibration there is nothing to divide by"
            )
        self.n = int(n_teachers)
        self.warmup_steps = int(warmup_steps)
        self.max_samples = int(max_samples_per_teacher)
        self._buf: list[list[torch.Tensor]] = [[] for _ in range(self.n)]
        self._n_obs = [0] * self.n
        self.steps_seen = 0
        self.median: torch.Tensor | None = None
        self.frozen_at_step: int | None = None

        if initial is not None:
            med = torch.as_tensor([float(x) for x in initial], dtype=torch.float32)
            if med.numel() != self.n:
                raise ValueError(
                    f"initial medians have {med.numel()} entries, expected {self.n}"
                )
            if not bool((med > 0).all()):
                raise ValueError(
                    f"initial medians must all be > 0 (they are divisors), got "
                    f"{med.tolist()}"
                )
            self.median = med
            self.frozen_at_step = 0

    @property
    def is_ready(self) -> bool:
        return self.median is not None

    def observe(self, js: torch.Tensor, response_mask: torch.Tensor) -> None:
        """Add one batch of per-token JS. No-op once frozen."""
        if self.is_ready:
            return
        if js.dim() != 3 or js.shape[-1] != self.n:
            raise ValueError(
                f"js must be [B, T, {self.n}], got {tuple(js.shape)}"
            )
        m = response_mask.detach().bool()
        self.steps_seen += 1
        for i in range(self.n):
            if self._n_obs[i] < self.max_samples:
                # Real response tokens only: padding is a huge block of identical
                # values that would drag the median toward the pad position's JS.
                vals = js[..., i].detach()[m].float().flatten().cpu()
                self._buf[i].append(vals)
                self._n_obs[i] += int(vals.numel())
        if self.steps_seen >= self.warmup_steps:
            self._freeze()

    def _freeze(self) -> None:
        med = []
        for i in range(self.n):
            if not self._buf[i]:
                raise RuntimeError(
                    f"teacher {i} saw no response tokens during {self.steps_seen} "
                    f"warmup steps; cannot form a median"
                )
            v = torch.cat(self._buf[i])
            q = torch.quantile(v, 0.5).item()
            if not (q > 0) or not np.isfinite(q):
                # An all-zero median would make r = JS/0. Falls back to the mean of
                # the positive tail, and raises only if there is no signal at all --
                # in which case every weight would be uniform anyway and the arm is
                # meaningless, so failing loudly is right.
                pos = v[v > 0]
                if pos.numel() == 0:
                    raise RuntimeError(
                        f"teacher {i}: every observed JS is 0 over "
                        f"{v.numel()} tokens. The teacher is identical to the "
                        f"student on this data, so there is nothing to weight by."
                    )
                q = pos.mean().item()
            med.append(q)
        self.median = torch.as_tensor(med, dtype=torch.float32)
        self.frozen_at_step = self.steps_seen
        self._buf = [[] for _ in range(self.n)]   # release the buffers

    def state_dict(self) -> dict:
        return {
            "median": None if self.median is None else self.median.tolist(),
            "steps_seen": self.steps_seen,
            "frozen_at_step": self.frozen_at_step,
        }


def build_token_js_weights(
    js: torch.Tensor,
    median: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """``w_{i,t} = softmax_i( log(1 + JS_{i,t} / med_i) / temperature )``: ``[B, T, N]``.

    The three steps are not interchangeable:

    * **divide by ``med_i`` first** — removes the scale gap between teachers;
      without it the criterion sits at chance.
    * **``log1p`` after the division, never before** — ``r`` is heavy-tailed,
      and ``softmax`` of a raw ratio that large drives many tokens to a hard
      one-hot. Applying ``log1p`` to the *undivided* JS instead is a no-op,
      because JS is tiny and ``log(1+x) ≈ x`` there.
    * **softmax last** — normalises to a simplex. Note it is shift-invariant, so
      this form deliberately cannot express "learn less here"; there is no
      abstention term.

    ``temperature`` < 1 sharpens. Left at 1.0 by default.
    """
    if js.dim() != 3:
        raise ValueError(f"js must be [B, T, N], got {tuple(js.shape)}")
    med = median.to(device=js.device, dtype=torch.float32).reshape(1, 1, -1)
    if med.shape[-1] != js.shape[-1]:
        raise ValueError(
            f"median has {med.shape[-1]} entries but js has {js.shape[-1]} teachers"
        )
    if not bool((med > 0).all()):
        raise ValueError(f"medians must be > 0, got {median.tolist()}")
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    r = js.float() / med
    logits = torch.log1p(r) / float(temperature)
    return torch.softmax(logits, dim=-1)


def compute_token_js_metrics(
    js: torch.Tensor,
    weights: torch.Tensor,
    response_mask: torch.Tensor,
    domain_order: list[str],
    median: torch.Tensor | None = None,
) -> dict[str, float]:
    """Diagnostics for the JS arm, prefixed ``mt_opd/js/``.

    The three that decide whether the arm is working at all:

    * ``w_<name>/mean`` — the actual per-teacher weight. Uniform is ``1/N``;
      the expected spread is only a few percent, so a run where
      these are all exactly ``1/N`` means the signal died, and one where a
      teacher approaches 1.0 means the weights saturated.
    * ``onehot_frac`` — fraction of tokens whose top weight exceeds 0.9; for
      this form it should stay near 0.
    * ``r_p999`` — the tail that ``log1p`` exists to tame.
    """
    m = response_mask.detach().bool()
    denom = float(m.sum().clamp(min=1).item())
    w = weights.detach().float()
    out: dict[str, float] = {}

    for i, name in enumerate(domain_order):
        out[f"mt_opd/js/w_{name}/mean"] = (w[..., i][m].sum() / denom).item()
        out[f"mt_opd/js/js_{name}/mean"] = (js[..., i][m].float().sum() / denom).item()
        if median is not None:
            out[f"mt_opd/js/med_{name}"] = float(median[i])

    top = w.max(dim=-1).values
    out["mt_opd/js/top_weight_mean"] = (top[m].sum() / denom).item()
    out["mt_opd/js/onehot_frac"] = ((top > 0.9).float()[m].sum() / denom).item()
    # Spread between the largest and smallest weight, logged per step.
    out["mt_opd/js/weight_spread_mean"] = (
        (top - w.min(dim=-1).values)[m].sum() / denom
    ).item()
    if median is not None:
        r = js.detach().float() / median.to(js.device).reshape(1, 1, -1)
        rv = r[m]
        if rv.numel():
            out["mt_opd/js/r_median"] = rv.median().item()
            out["mt_opd/js/r_p999"] = torch.quantile(
                rv.flatten().float(), 0.999
            ).item()
            out["mt_opd/js/r_max"] = rv.max().item()
    return out


def compute_domain_share_metrics(
    domains: Sequence[str] | np.ndarray | None,
    response_mask: torch.Tensor,
    rm_scores: torch.Tensor | None = None,
) -> dict[str, float]:
    """Per-domain prompt share, token share, length and reward scale.

    Without these the effect of domain weights cannot be interpreted. Under
    ``loss_agg_mode=token-mean`` every token contributes equally to the loss, so a
    domain's gradient share tracks its **token** share, not its prompt share --
    and with response lengths differing by ~32x across domains the two diverge by
    two orders of magnitude. ``token_share`` is therefore the quantity a mixture
    ratio is actually setting.

    ``reward_abs_mean`` is reported per domain because gradient share is really
    ``token_share x reward_magnitude``: equalising tokens alone does not equalise
    the gradient if one domain's teacher-student gap is much larger.

    Args:
        domains: string domain label per sample, length ``B``.
        response_mask: ``[B, T]`` mask of real response tokens.
        rm_scores: optional ``[B, T]`` or ``[B, T, K]`` reward tensor.

    Returns:
        Flat metric dict, keys prefixed ``mt_opd/domain/``. Empty if no labels.
    """
    if domains is None or len(domains) == 0:
        return {}
    labels = [str(d) for d in domains]
    if response_mask.shape[0] != len(labels):
        raise ValueError(
            f"response_mask batch {response_mask.shape[0]} does not match "
            f"{len(labels)} domain labels"
        )

    mask = response_mask.detach()
    per_seq_tokens = mask.sum(dim=-1).float()
    total_tokens = per_seq_tokens.sum().clamp(min=1.0)
    batch_size = len(labels)

    reward_per_seq = None
    if rm_scores is not None:
        r = rm_scores.detach()
        if r.dim() == 3:
            r = r.sum(dim=-1)
        # abs, because the OPD reward is signed and a mean near zero would hide
        # a large magnitude that still drives the gradient.
        reward_per_seq = (r.abs() * mask).sum(dim=-1)

    out: dict[str, float] = {}
    for dom in sorted(set(labels)):
        idx = torch.tensor(
            [i for i, d in enumerate(labels) if d == dom],
            device=mask.device,
            dtype=torch.long,
        )
        tok = per_seq_tokens[idx].sum()
        p = f"mt_opd/domain/{dom}"
        out[f"{p}/prompt_share"] = float(idx.numel()) / batch_size
        out[f"{p}/token_share"] = (tok / total_tokens).item()
        out[f"{p}/prompt_count"] = float(idx.numel())
        out[f"{p}/mean_response_length"] = (tok / max(idx.numel(), 1)).item()
        if reward_per_seq is not None:
            out[f"{p}/reward_abs_mean"] = (
                reward_per_seq[idx].sum() / tok.clamp(min=1.0)
            ).item()
    return out


def compute_domain_loss_weights(
    domains: Sequence[str] | np.ndarray | None,
    response_mask: torch.Tensor,
    target_shares: dict[str, float] | None = None,
    rm_scores: torch.Tensor | None = None,
    normalize_reward_scale: bool | float = False,
    reward_scale_stat: str = "mean",
    reward_scale_direction: str = "divide",
    reward_anchor: dict[str, float] | None = None,
) -> torch.Tensor | None:
    """Per-sequence loss weights that hit a target *gradient* share per domain.

    Motivation: response lengths differ by domain by more than an order of
    magnitude. Under ``loss_agg_mode=token-mean`` every token contributes
    equally, so a domain's gradient share is its token share, and changing the
    prompt mix barely moves it. Reaching equal share by sampling would need far
    more short-answer prompts than fit in a batch. Scaling the loss reaches any target share
    without touching sampling: weight domain ``d`` by ``target_d / observed_d``.

    The observed share is taken from **this batch**, so the correction is
    self-calibrating and does not depend on the length estimates above staying
    true as the student's length drifts during training.

    Args:
        domains: string label per sample, length ``B``.
        response_mask: ``[B, T]``.
        target_shares: domain -> desired gradient share. Missing domains default
            to an equal split across those present. ``None`` returns ``None``,
            meaning "leave the loss alone".
        rm_scores: reward tensor, required when ``normalize_reward_scale``.
        normalize_reward_scale: **M2**. Gradient share is really
            ``token_share x reward_magnitude``, so equalising tokens alone leaves a
            domain with a larger teacher-student gap still dominating. When set,
            each domain's weight is additionally divided by its own mean absolute
            reward per token, making the *product* match the target instead of just
            the token part. Composes with M1 rather than replacing it: with token
            share spanning two orders of magnitude and reward scale typically well
            under one, M1 is the larger correction, and that ordering is a
            prediction the two runs test separately.

    Returns:
        ``[B]`` float tensor of per-sequence weights, mean-normalised to 1 so the
        overall loss scale (and thus the effective learning rate) is unchanged and
        only the *relative* domain shares move. ``None`` if not applicable.
    """
    if target_shares is None or domains is None or len(domains) == 0:
        return None
    if normalize_reward_scale and rm_scores is None:
        raise ValueError("normalize_reward_scale=True requires rm_scores")
    labels = [str(d) for d in domains]
    if response_mask.shape[0] != len(labels):
        raise ValueError(
            f"response_mask batch {response_mask.shape[0]} does not match "
            f"{len(labels)} domain labels"
        )

    mask = response_mask.detach()
    per_seq = mask.sum(dim=-1).float()
    total = per_seq.sum().clamp(min=1.0)
    present = sorted(set(labels))

    # Normalise the requested targets over the domains actually in this batch;
    # a domain absent from the batch cannot be given gradient share here.
    raw = {d: float(target_shares.get(d, 0.0)) for d in present}
    if sum(raw.values()) <= 0:
        raw = {d: 1.0 / len(present) for d in present}
    tsum = sum(raw.values())
    target = {d: raw[d] / tsum for d in present}

    # M2 strength: bool True == 1.0 == full division by reward magnitude. A float in
    # (0, 1) applies a *partial* correction, mag**alpha. alpha=0 recovers M1 exactly.
    alpha = 1.0 if normalize_reward_scale is True else float(normalize_reward_scale or 0.0)
    if not (0.0 <= alpha <= 2.0):
        raise ValueError(f"normalize_reward_scale alpha must be in [0, 2], got {alpha}")
    if reward_scale_stat not in ("mean", "q75", "q90", "top10"):
        raise ValueError(f"reward_scale_stat must be mean|q75|q90|top10, got {reward_scale_stat}")
    if reward_scale_direction not in ("divide", "multiply"):
        raise ValueError(
            f"reward_scale_direction must be divide|multiply, got {reward_scale_direction}"
        )
    if reward_anchor is not None:
        missing = [d for d in present if d not in reward_anchor]
        if missing:
            raise ValueError(f"reward_anchor missing domains present in batch: {missing}")

    # M2 length-dilution fix: per-token |reward| falls with response length,
    # because long generations are mostly low-signal continuation tokens, so a
    # *mean* over tokens under-reads domains with long answers. A high quantile reads the
    # high-signal positions that actually carry the domain and is filler-immune.
    reward_per_token = None
    reward_values = None
    if alpha > 0.0:
        r = rm_scores.detach()
        if r.dim() == 3:
            r = r.sum(dim=-1)
        if reward_scale_stat == "mean":
            reward_per_token = (r.abs() * mask).sum(dim=-1)
        else:
            reward_values = r.abs() * mask  # [B, T], zeros outside the response

    weights = torch.ones(len(labels), dtype=torch.float32, device=mask.device)
    # Pass 1: per-domain token share + reward magnitude.
    info: dict[str, tuple[list[int], float, float | None]] = {}
    for dom in present:
        idx = [i for i, d in enumerate(labels) if d == dom]
        observed = (per_seq[idx].sum() / total).item()
        if observed <= 0:
            continue
        mag = None
        if reward_per_token is not None:
            tok = per_seq[idx].sum().clamp(min=1.0)
            mag = (reward_per_token[idx].sum() / tok).item()
        elif reward_values is not None:
            vals = reward_values[idx][mask[idx].bool()]
            vals = vals[vals > 0]
            if vals.numel() > 0:
                if reward_scale_stat == "top10":
                    k = max(1, vals.numel() // 10)
                    mag = vals.float().topk(k).values.mean().item()
                else:
                    q = 0.75 if reward_scale_stat == "q75" else 0.90
                    mag = torch.quantile(vals.float(), q).item()
        info[dom] = (idx, target[dom] / observed, mag)

    # M2 direction. "divide": divide by current magnitude -- at rest this
    # up-weights the quiet domain, but as the easy domain's gap collapses faster
    # than the others, 1/mag**alpha snowballs onto the *easiest* domain. "multiply" multiplies
    # by the magnitude ratio instead, i.e. gradient budget follows the *remaining*
    # teacher gap: a domain whose gap has collapsed loses share automatically.
    # - unanchored: reference is the running M1-weighted mean magnitude.
    # - anchored ("anchored" via reward_anchor): reference is this run's own
    #   step-1 magnitude per domain, so step 1 is exactly M1 and only the *drift*
    #   moves shares; guards anchored experiments from M2's static re-shuffle.
    mags = {d: m for d, (idx, sc, m) in info.items() if m is not None}
    if alpha > 0.0 and mags:
        if reward_scale_direction == "multiply":
            if reward_anchor is not None:
                ref = reward_anchor
            else:
                base = {d: sc for d, (_, sc, m) in info.items() if m is not None}
                bsum = sum(base.values())
                ref = {
                    d: max(sum(base[dd] * mags[dd] for dd in base) / max(bsum, 1e-12), 1e-12)
                    for d in mags
                }
        for dom in list(mags):
            m = mags[dom]
            idx, sc, mag0 = info[dom]
            if reward_scale_direction == "divide":
                # Original semantics preserved: skip the correction on a vanishing
                # reward (guard against an unbounded weight).
                if m <= 1e-8:
                    continue
                sc = sc / (m ** alpha)
            else:
                fac = (max(m, 1e-12) / max(ref[dom], 1e-12)) ** alpha
                fac = min(max(fac, 0.05), 20.0)
                sc = sc * fac
            info[dom] = (idx, sc, mag0)

    for dom, (idx, scale, _mag) in info.items():
        for i in idx:
            weights[i] = scale

    # Token-weighted mean of 1: preserves total loss magnitude, shifts only shares.
    denom = (weights * per_seq).sum().clamp(min=1e-6)
    weights = weights * (total / denom)
    return weights


def refresh_opd_advantage(
    student_top_k_log_probs: torch.Tensor,
    teacher_on_student_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    reward_weight_mode: str = "student_p",
) -> torch.Tensor:
    """**M4 (AsyncOPD-style).** Rebuild the OPD advantage from the *current* student.

    Why this exists. Off-policy OPD has two distinct staleness terms, and they are not
    equally fixable:

      1. *state-distribution* staleness -- the tokens were sampled by an older policy.
         Unfixable without generating again.
      2. *reward* staleness -- the reward is ``-(S_logp - T_on_S) * w(S_logp)``, which
         depends on the student's **own current** log-prob. After an inner update
         ``S_logp`` has moved, so the stored reward describes a student that no longer
         exists. Importance sampling cannot repair this: IS corrects a wrong *sampling
         distribution*, not a wrong *reward*.

    Term 2 is free to fix. ``T_on_S`` comes from a frozen teacher on already-sampled ids,
    so it stays valid forever and can be cached; the only stale factor is ``S_logp``, and
    ``update_policy`` already recomputes exactly that (on the same ``student_top_k_ids``)
    for the gradient. So the refresh costs **no extra forward pass** -- it reuses a tensor
    the backward pass needed anyway. This is the cheap half of AsyncOPD's "recompute the
    advantage at learner time", which reports 1.6-3.8x throughput at matched accuracy.

    Only valid for ``top_k_strategy='only_stu'``, where the reward is a closed form in
    ``(S_logp, T_on_S)`` with no teacher-side ids to score.

    Args:
        student_top_k_log_probs: ``[B, T, K]`` student log-probs on its own sampled
            top-k ids, from the current weights. Pass a **detached** tensor: this is a
            reward, and letting gradient flow through it would change the objective.
        teacher_on_student_log_probs: ``[B, T, K]`` cached frozen-teacher log-probs on
            those same ids.
        response_mask: ``[B, T]``.
        reward_weight_mode: must match the rollout-time setting.

    Returns:
        ``[B, T, K]`` refreshed advantage, identical in construction to what
        ``compute_distillation_reward`` + ``token_reward_direct`` produce at step 0.
    """
    if student_top_k_log_probs.shape != teacher_on_student_log_probs.shape:
        raise ValueError(
            f"student {tuple(student_top_k_log_probs.shape)} and teacher "
            f"{tuple(teacher_on_student_log_probs.shape)} top-k log-probs must match"
        )
    s = student_top_k_log_probs.detach()
    t = teacher_on_student_log_probs.to(s.dtype)

    if reward_weight_mode == "student_p":
        logits = s
    elif reward_weight_mode == "teacher_p":
        logits = t
    elif reward_weight_mode == "none":
        logits = torch.zeros_like(s)
    else:
        raise ValueError(f"Unknown reward_weight_mode: {reward_weight_mode}")

    # only_stu has an all-ones valid mask, so the softmax needs no -inf masking.
    weights = torch.exp(logits - torch.logsumexp(logits, dim=-1, keepdim=True))
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)

    rm_scores = -(s - t) * weights
    return rm_scores * response_mask.unsqueeze(-1).to(rm_scores.dtype)


def apply_teacher_conflict_policy(
    routed_logprobs: torch.Tensor,
    teacher_logprobs: list[torch.Tensor],
    response_mask: torch.Tensor,
    policy: str = "none",
    conflict_nats: float = 1.0,
    conflict_quantile: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, float]]:
    """**M3**: use cross-teacher agreement, which routing currently throws away.

    The MT path evaluates every teacher on every student token and keeps only the
    routed one, so disagreement is already paid for. This is the only signal in the
    recipe that a single mixed-reward run (MixRL) structurally cannot have: MixRL
    sees one scalar per domain, never three opinions on the same token.

    Policies:
        ``none``
            Return the routed target unchanged. Default, so MT is untouched.
        ``mask``
            Zero the per-token loss weight where teachers disagree by more than
            ``conflict_nats``. On a contested token the routed teacher's target is
            not a consensus, so the gradient there is at least partly arbitrary.
        ``consensus``
            Replace the routed target with the across-teacher **mean** on tokens
            where teachers agree, keeping the routed target where they do not. On
            agreeing tokens the mean is a lower-variance estimate of the same thing,
            for free; on contested tokens averaging would blur a real distinction,
            which is exactly where the routed teacher should win.

    Returns:
        ``(target_logprobs, token_weight_or_None, metrics)``. ``token_weight`` is
        ``[B, T]`` and multiplies the per-token loss; ``None`` means unweighted.
    """
    if policy not in {"none", "mask", "consensus"}:
        raise ValueError(f"unknown teacher conflict policy: {policy!r}")
    if policy == "none" or teacher_logprobs is None or len(teacher_logprobs) < 2:
        return routed_logprobs, None, {}

    stacked = torch.stack([t.detach() for t in teacher_logprobs], dim=0)
    if stacked.shape[1:] != routed_logprobs.shape:
        raise ValueError(
            f"teacher tensors {tuple(stacked.shape[1:])} do not match routed "
            f"{tuple(routed_logprobs.shape)}"
        )
    top1 = stacked[..., 0].float()
    spread = top1.max(dim=0).values - top1.min(dim=0).values   # [B, T]

    mask = response_mask.detach().float()
    denom = mask.sum().clamp(min=1.0)

    # A quantile threshold is self-calibrating: spread is concentrated in a rare
    # tail, so any fixed nats value either catches almost nothing or has to be
    # guessed against a distribution that
    # drifts as the student moves. The quantile pins the *fraction* treated as
    # contested instead, which is the quantity the policy actually trades off.
    thresh = conflict_nats
    if conflict_quantile is not None:
        if not 0.0 < conflict_quantile < 1.0:
            raise ValueError(
                f"conflict_quantile must be in (0, 1), got {conflict_quantile}"
            )
        real = spread[mask.bool()]
        if real.numel():
            thresh = torch.quantile(real, conflict_quantile).item()

    agree = (spread <= thresh)
    metrics = {
        "mt_opd/conflict/policy_agree_frac": ((agree.float() * mask).sum() / denom).item(),
        "mt_opd/conflict/policy_threshold_nats": float(thresh),
    }

    if policy == "mask":
        weight = agree.to(routed_logprobs.dtype)
        # Renormalise so dropping tokens does not quietly shrink the total loss
        # (and with it the effective learning rate).
        kept = (weight * mask).sum().clamp(min=1.0)
        weight = weight * (denom / kept)
        metrics["mt_opd/conflict/mask_rescale"] = (denom / kept).item()
        return routed_logprobs, weight, metrics

    # consensus
    mean_lp = stacked.mean(dim=0)
    target = torch.where(
        agree.unsqueeze(-1).expand_as(routed_logprobs), mean_lp, routed_logprobs
    )
    metrics["mt_opd/conflict/consensus_frac"] = metrics["mt_opd/conflict/policy_agree_frac"]
    return target, None, metrics


def compute_teacher_conflict_metrics(
    teacher_logprobs: list[torch.Tensor],
    response_mask: torch.Tensor,
    domains: Sequence[str] | np.ndarray | None = None,
    conflict_nats: float = 1.0,
) -> dict[str, float]:
    """Cross-teacher disagreement on the student's own tokens.

    This costs nothing: the MT path already evaluates every teacher on every
    student token and then discards all but the routed one. The spread across
    teachers is the multi-teacher analogue of MixRL's opinion conflict, and it is
    information a single mixed-reward run structurally cannot have.

    Spread is measured in nats as ``max - min`` over teachers, per token, on the
    student's top-1 candidate (index 0 of the K axis) so the number refers to the
    token the student actually favours rather than an average over candidates.

    Args:
        teacher_logprobs: ``N`` tensors of ``[B, T, K]``, one per teacher.
        response_mask: ``[B, T]``.
        domains: optional labels, to report conflict per domain.
        conflict_nats: absolute threshold above which a token counts as contested.

    Returns:
        Flat metric dict prefixed ``mt_opd/conflict/``. Empty if fewer than two
        teachers, since disagreement is undefined for one.
    """
    # Conflict between teachers is concentrated in a rare tail of tokens, so an
    # absolute threshold is hard to pick blind; the policy below therefore also
    # accepts a quantile.
    if teacher_logprobs is None or len(teacher_logprobs) < 2:
        return {}

    stacked = torch.stack([t.detach() for t in teacher_logprobs], dim=0)
    if stacked.dim() != 4:
        raise ValueError(
            f"expected [N, B, T, K] after stacking, got {tuple(stacked.shape)}"
        )
    top1 = stacked[..., 0].float()          # [N, B, T]
    spread = top1.max(dim=0).values - top1.min(dim=0).values  # [B, T]

    mask = response_mask.detach().float()
    denom = mask.sum().clamp(min=1.0)
    contested = (spread > conflict_nats).float()

    out = {
        "mt_opd/conflict/spread_mean": ((spread * mask).sum() / denom).item(),
        "mt_opd/conflict/contested_frac": ((contested * mask).sum() / denom).item(),
        "mt_opd/conflict/spread_max": (spread * mask).max().item(),
    }

    if domains is not None and len(domains) == mask.shape[0]:
        labels = [str(d) for d in domains]
        for dom in sorted(set(labels)):
            idx = torch.tensor(
                [i for i, d in enumerate(labels) if d == dom],
                device=mask.device,
                dtype=torch.long,
            )
            m = mask[idx]
            d_denom = m.sum().clamp(min=1.0)
            out[f"mt_opd/conflict/{dom}/spread_mean"] = (
                (spread[idx] * m).sum() / d_denom
            ).item()
            out[f"mt_opd/conflict/{dom}/contested_frac"] = (
                (contested[idx] * m).sum() / d_denom
            ).item()
    return out


# ──────────────── multi-proxy teacher via logit arithmetic ───────────────────
#
# Independent of both the five per-sample arms and `token_js`: nothing above
# reaches any of it.
#
# WHY THIS EXISTS, and why it is not another `domain_weighting` value.
#
# Every arm above ROUTES: it forms `sum_i w_i * log p_i` -- a weighted average in
# LOG-PROB space -- and therefore has to decide *which teacher is right here*.
#
# This function does something different: it SUPERPOSES the three RL teachers'
# task vectors in LOGIT space and never chooses at all.
#
#     z_T = z_ref + sum_i alpha_i * (z_i - z_ref)
#     pi_T = softmax(z_T)
#
# where `z_ref` is the pre-RL base (MixSFT) and each `z_i - z_ref` is the logit
# delta that RL induced on teacher i. Two properties make this the right shape:
#
#   1. NO CLASSIFICATION. Every token uses all three teachers, so no routing
#      decision has to be right.
#   2. SHIFT INVARIANCE. `softmax` is invariant to a constant added to all
#      logits, so a per-token constant offset in any delta cancels exactly. This
#      is what makes the objective well-posed. Forming `student_weights * delta`
#      with no renormalisation does not: a systematic offset in `T_RL - T_Ref`
#      then passes straight through as a standing
#      reward, which the student can maximise while degenerating. Normalising
#      here removes that failure mode by construction.
#      Note that the usual observation -- that the reward's negative sign is "a
#      fact about the data, not a hyperparameter" -- does NOT apply to this
#      path, precisely because of that normalisation.
#
# ON alpha. `alpha_i = 1/N` makes the bracket a convex combination and `z_T` the
# plain logit-space ensemble of the three teachers -- the safe reference point,
# and what this lands with. `alpha_i > 1/N` extrapolates along the RL directions
# and is the actual weak-to-strong knob; it is left free because the sum of three
# full-strength deltas is NOT a distribution any single teacher ever represented
# and its tail behaviour has to be measured, not assumed: alpha > 1/N needs the
# entropy watchdog.
#
# ON THE top-K SLICE. The inputs are log-probs over the STUDENT's top-K ids
# (`only_stu`), so all teachers and the reference already share one candidate
# set and can be combined elementwise. They are renormalised over that axis
# first, for the same reason `compute_token_js` does it: a top-K slice of a
# vocabulary distribution does not sum to 1, and logit arithmetic on
# sub-probability vectors mixes the missing mass into the result. The slice holds
# ~99.9% of the mass here (measured `student_topk_prob_mass` 0.999+), so the
# renormalised quantity is a tight approximation of full-vocabulary arithmetic.
#
# ───────────────────────── ON THE ANCHOR (`anchor_logprobs`) ─────────────────
# 🔴 THE ANCHOR IS WHAT BOUNDS THE TARGET'S ABSOLUTE QUALITY, AND alpha CANNOT
# CHANGE THAT. With the default anchor (z_ref = MixSFT) the target is
#
#     alpha = 0  ->  z_T == z_ref exactly        (the pre-RL base)
#     alpha = 1  ->  z_T == that teacher exactly (verified numerically to 2.4e-7
#                    against select_routed_teacher_logprobs, i.e. hard routing)
#
# so alpha merely INTERPOLATES the target between MixSFT and the teacher.
#
# That is correct when the student IS MixSFT -- the anchor is then the student's
# own starting distribution. It is WRONG the moment the student is a different,
# STRONGER model, which would be pulled DOWN toward a target weaker than itself.
#
# Passing `anchor_logprobs = student_logprobs.detach()` changes the objective to
#
#     z_T = sg[z_student] + sum_i alpha_i * (z_i - z_ref)
#
# The teachers now contribute only their RL DISPLACEMENT (z_i - z_ref) -- the
# direction RL moved them -- while the target's absolute level comes from the
# student itself. alpha = 0 then means "stay where you are" rather than "become
# MixSFT", and alpha is a genuine weak-to-strong knob: a teacher weaker than the
# student can still supply a useful direction.
#
# 🔴 THE ANCHOR MUST BE DETACHED. It enters a REWARD (refresh_opd_advantage
# treats z_T as a constant target), so letting gradient flow through it would
# make the student optimise its own target -- the degenerate solution is to
# collapse onto whatever it already predicts. Asserted below rather than
# documented: `requires_grad` is cheap to check and silent to get wrong.
#
# 🔴 STILL ONLY DEFINED UP TO A PER-TOKEN CONSTANT, which is why the final
# log_softmax stays. The displacement terms are unchanged, so the failure mode
# described above (unnormalised deltas) is excluded by exactly the same
# construction.


def build_multi_proxy_teacher_logprobs(
    teacher_logprobs: list[torch.Tensor],
    reference_logprobs: torch.Tensor,
    alphas: Sequence[float] | torch.Tensor | None = None,
    anchor_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Synthesise one proxy teacher from N RL teachers by logit arithmetic.

    Computes ``log softmax( z_anchor + sum_i alpha_i (z_i - z_ref) )`` over the
    shared top-K axis, where every ``z`` is a renormalised log-prob tensor and
    ``z_anchor`` defaults to ``z_ref``.

    Log-probs are used directly as logits. This is exact rather than an
    approximation: ``log softmax(z) = z - logsumexp(z)`` differs from ``z`` by a
    per-token constant, and both the sum below and the final ``log_softmax`` are
    invariant to per-token constants, so substituting log-probs for the original
    logits changes nothing. It is what lets this run on cached top-K log-probs
    without re-running any teacher.

    Args:
        teacher_logprobs: ``N`` tensors of ``[B, T, K]`` log-probs on the
            student's top-K ids, one per RL teacher.
        reference_logprobs: ``[B, T, K]`` log-probs from the pre-RL reference
            (MixSFT) on the same ids. This defines the DISPLACEMENTS
            ``z_i - z_ref`` and is used as the anchor unless one is given.
        alphas: per-teacher extrapolation coefficients. Three accepted forms:
            ``None`` -> ``1/N`` for every teacher, the convex logit-space
            ensemble. A length-``N`` sequence -> those coefficients for every
            sample. A ``[B, N]`` tensor -> one coefficient row PER SAMPLE, which
            is what the random-teacher baseline needs (it draws a different
            teacher per prompt). Values above ``1/N`` extrapolate; a zero drops
            that teacher entirely, which is how the single-teacher arms are
            expressed without a separate code path.
        anchor_logprobs: ``[B, T, K]`` optional base the displacements are added
            to. ``None`` keeps the original behaviour (anchor = reference), so
            every existing arm is bit-identical. Pass the student's own detached
            log-probs to make this weak-to-strong -- see the header for why that
            is the only way a teacher weaker than the student can help, and why
            it must be detached.

    Returns:
        ``[B, T, K]`` float32 log-probs, normalised over the K axis.
    """
    if not teacher_logprobs:
        raise ValueError("build_multi_proxy_teacher_logprobs needs at least one teacher")
    n = len(teacher_logprobs)
    ref = reference_logprobs
    if ref.dim() != 3:
        raise ValueError(
            f"reference_logprobs must be [B, T, K], got {tuple(ref.shape)}"
        )
    for i, t in enumerate(teacher_logprobs):
        if t.shape != ref.shape:
            raise ValueError(
                f"teacher {i} log-probs {tuple(t.shape)} do not match the "
                f"reference {tuple(ref.shape)}; logit arithmetic needs one "
                f"shared candidate set"
            )
    if anchor_logprobs is not None:
        if anchor_logprobs.shape != ref.shape:
            raise ValueError(
                f"anchor_logprobs {tuple(anchor_logprobs.shape)} do not match "
                f"the reference {tuple(ref.shape)}; the anchor must be on the "
                f"same candidate set as the displacements added to it"
            )
        # The result is consumed as a REWARD target. A gradient path back into
        # the anchor would let the student minimise the objective by moving its
        # own target, whose optimum is to stop changing at all.
        if anchor_logprobs.requires_grad:
            raise ValueError(
                "anchor_logprobs must be detached: it forms a reward target, "
                "and a differentiable anchor lets the student optimise its own "
                "target instead of learning from the teachers"
            )

    # Two alpha layouts. A flat list is the shared case (every sample uses the
    # same coefficients) and keeps the original scalar arithmetic bit for bit. A
    # [B, N] tensor gives each SAMPLE its own coefficients, which is what the
    # random-teacher baseline needs: it draws one teacher per prompt, so the
    # coefficient vector differs down the batch and cannot be a Python list.
    per_sample = isinstance(alphas, torch.Tensor) and alphas.dim() == 2
    if alphas is None:
        alpha_list = [1.0 / n] * n
    elif per_sample:
        if alphas.shape[0] != ref.shape[0] or alphas.shape[1] != n:
            raise ValueError(
                f"per-sample alphas must be [B, N] = [{ref.shape[0]}, {n}], "
                f"got {tuple(alphas.shape)}"
            )
        if not bool(torch.isfinite(alphas).all()):
            raise ValueError("per-sample alphas must all be finite")
        alpha_list = None
    elif isinstance(alphas, torch.Tensor):
        alpha_list = [float(x) for x in alphas.flatten().tolist()]
    else:
        alpha_list = [float(x) for x in alphas]
    if alpha_list is not None:
        if len(alpha_list) != n:
            raise ValueError(
                f"alphas has {len(alpha_list)} entries but there are {n} teachers"
            )
        if not all(np.isfinite(a) for a in alpha_list):
            raise ValueError(f"alphas must all be finite, got {alpha_list}")

    # float32: the deltas are differences of near-equal log-probs and bf16 would
    # quantise the small ones away, exactly as in compute_token_js.
    z_ref = ref.detach().float()
    z_ref = z_ref - torch.logsumexp(z_ref, dim=-1, keepdim=True)

    # The anchor sets the target's absolute level; z_ref always defines the
    # displacements. They are the same tensor unless an anchor is passed, which
    # is what keeps every pre-existing arm bit-identical.
    if anchor_logprobs is None:
        z = z_ref
    else:
        z = anchor_logprobs.detach().float()
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)

    if per_sample:
        a_bn = alphas.to(device=z_ref.device, dtype=torch.float32)
        for i, t in enumerate(teacher_logprobs):
            z_i = t.detach().float()
            z_i = z_i - torch.logsumexp(z_i, dim=-1, keepdim=True)
            # [B] -> [B, 1, 1] so one coefficient scales that sample's whole
            # response. A zero row contributes nothing, which is how the
            # single-teacher and random-teacher arms drop the other teachers.
            z = z + a_bn[:, i].reshape(-1, 1, 1) * (z_i - z_ref)
    else:
        for a, t in zip(alpha_list, teacher_logprobs):
            if a == 0.0:
                continue
            z_i = t.detach().float()
            z_i = z_i - torch.logsumexp(z_i, dim=-1, keepdim=True)
            z = z + a * (z_i - z_ref)

    z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=-1e30)
    return z - torch.logsumexp(z, dim=-1, keepdim=True)


def compute_multi_proxy_metrics(
    proxy_logprobs: torch.Tensor,
    teacher_logprobs: list[torch.Tensor],
    reference_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    alphas: Sequence[float] | None = None,
    domain_order: Sequence[str] | None = None,
) -> dict:
    """Diagnostics for the synthesised proxy teacher.

    The three quantities worth watching, in order of how early they catch a
    problem:

    * ``proxy_entropy`` vs ``ref_entropy`` — extrapolation sharpens the target.
      A proxy entropy far below the teachers' is the leading indicator of
      collapse, and it shows up here one step before the student's own entropy
      moves.
    * ``delta_norm_mean`` — mean L2 norm of the summed task vector. Grows with
      ``alpha`` and with teacher disagreement; the quantity ``alpha > 1/N`` puts
      at risk.
    * ``proxy_kl_to_*`` — how far the proxy sits from each RL teacher and from
      the reference. At ``alpha_i = 1/N`` these should be small and comparable
      across teachers; a large asymmetry means one teacher dominates the sum.
    """
    m = response_mask.detach().bool()
    denom = m.sum().clamp(min=1).float()
    out: dict[str, float] = {}

    p = proxy_logprobs.detach().float()
    p_prob = p.exp()
    proxy_ent = -(p_prob * p).sum(dim=-1)
    out["mt_opd/proxy/entropy"] = (proxy_ent[m].sum() / denom).item()

    z_ref = reference_logprobs.detach().float()
    z_ref = z_ref - torch.logsumexp(z_ref, dim=-1, keepdim=True)
    ref_ent = -(z_ref.exp() * z_ref).sum(dim=-1)
    out["mt_opd/proxy/ref_entropy"] = (ref_ent[m].sum() / denom).item()
    out["mt_opd/proxy/kl_to_ref"] = (
        (p_prob * (p - z_ref)).sum(dim=-1)[m].sum() / denom
    ).item()

    n = len(teacher_logprobs)
    # Per-sample alphas ([B, N]) are reported as their BATCH MEAN, which for the
    # random-teacher arm reads as "share of samples routed to this teacher" --
    # the same quantity mt_opd/domain/*/prompt_share reports for the routing
    # arms, so the two are directly comparable.
    per_sample = isinstance(alphas, torch.Tensor) and alphas.dim() == 2
    if per_sample:
        a_bn = alphas.to(device=z_ref.device, dtype=torch.float32)
        alpha_report = [float(x) for x in a_bn.mean(dim=0).tolist()]
    elif alphas is not None:
        a_bn = None
        alpha_report = [float(x) for x in alphas]
    else:
        a_bn = None
        alpha_report = [1.0 / n] * n

    summed = torch.zeros_like(z_ref)
    for i, t in enumerate(teacher_logprobs):
        z_i = t.detach().float()
        z_i = z_i - torch.logsumexp(z_i, dim=-1, keepdim=True)
        name = (
            domain_order[i]
            if domain_order is not None and i < len(domain_order)
            else str(i)
        )
        out[f"mt_opd/proxy/kl_to_{name}"] = (
            (p_prob * (p - z_i)).sum(dim=-1)[m].sum() / denom
        ).item()
        t_ent = -(z_i.exp() * z_i).sum(dim=-1)
        out[f"mt_opd/proxy/entropy_{name}"] = (t_ent[m].sum() / denom).item()
        if a_bn is not None:
            summed = summed + a_bn[:, i].reshape(-1, 1, 1) * (z_i - z_ref)
        elif i < len(alpha_report):
            summed = summed + float(alpha_report[i]) * (z_i - z_ref)

    out["mt_opd/proxy/delta_norm_mean"] = (
        summed.norm(dim=-1)[m].sum() / denom
    ).item()
    out["mt_opd/proxy/delta_norm_max"] = summed.norm(dim=-1)[m].max().item()
    for i, a in enumerate(alpha_report):
        name = (
            domain_order[i]
            if domain_order is not None and i < len(domain_order)
            else str(i)
        )
        out[f"mt_opd/proxy/alpha_{name}"] = float(a)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# RL-displacement weighting
# ══════════════════════════════════════════════════════════════════════════════
#
# WHAT THIS IS, IN ONE LINE
#
#     w_{i,t} = r_{i,t}^gamma / sum_j r_{j,t}^gamma ,
#     r_{i,t} = ||d_{i,t}|| / s_i ,
#     d_{i,t} = (logp_i - logp_ref) on the student's top-K, centred on the K axis,
#     s_i     = mean_t ||d_{i,t}||     (one scalar per teacher, frozen after warmup)
#
# "Weight each teacher by how far RL moved it at this token, relative to how far
# RL moves it on average."
#
# WHY THE QUANTITY IS ||teacher_i - ref|| AND NOT A DIVERGENCE
#
# These models have a special structure: the student's initialisation is MixSFT,
# which is ALSO z_ref and ALSO every teacher's own pre-RL base. All three are the
# same checkpoint. Therefore at step 0
#
#     ||teacher_i - ref|| at token t  ==  how much RL changed teacher i here
#                                     ==  "this teacher learned something here"
#
# That is not a heuristic choice of metric; it follows from how the teachers were
# produced. `token_js` measures teacher-vs-student disagreement instead, which
# mixes "the teacher learned something" with "the student is uncertain here".
#
# 🔴 WHY THERE IS NO log1p AND NO TEMPERATURE
#
# Both are unnecessary. log1p / raw / power are all increasing in r, and
# dividing by a temperature T > 0 preserves order too, so NONE of them can
# change which teacher wins. They only change how PEAKED the weights are,
# and gamma already controls that. So the power form is kept: it is the only one
# of the three needing neither a log1p nor an extra parameter, and gamma = 1/T
# makes the temperature redundant rather than absent.
#
# 🔴 WHY s_i IS A MEAN AND NOT A MEDIAN
#
# `JsMedianTracker` uses a median because JS is heavy-tailed. For ||d|| the mean
# is used instead: a median gives the IF teacher a much smaller divisor, so the
# IF teacher wins too often and squeezes the maths and code rows flat. A mean
# also needs only two scalars (running sum, count) where a median needs a large
# sample buffer per teacher.
#
# NOT normalising at all cannot route: the criterion would then ask "which
# teacher moved most overall", which is a constant per teacher.


def compute_delta_norm(
    teacher_logprobs: list[torch.Tensor],
    ref_logprobs: torch.Tensor,
) -> torch.Tensor:
    """``||d_{i,t}||`` per teacher and token: ``[B, T, N]``.

    Args:
        teacher_logprobs: ``N`` tensors of ``[B, T, K]``, each the RL teacher's
            log-probs on the STUDENT's own top-K candidate ids.
        ref_logprobs: ``[B, T, K]``, the reference (MixSFT) model's log-probs on
            the same ids. Same ids for every model is what makes the difference
            well defined; the caller must pass ``top_k_strategy='only_stu'``.

    Three steps, none optional:

    1. **Renormalise on the K axis.** A top-K slice of a vocabulary distribution
       does not sum to 1, and subtracting two sub-probability vectors folds each
       one's missing mass into the result. This is what ``compute_token_js`` and
       ``build_multi_proxy_teacher_logprobs`` both do, for the same reason.
    2. **Centre on the K axis.** ``softmax(z + c) == softmax(z)`` for a per-token
       constant ``c``, so a task vector is only defined up to adding a multiple of
       the all-ones vector. Without centring ``||d_i||`` is not a property of the
       teacher at all: it can be inflated arbitrarily by a shift that changes
       nothing about the target distribution.
    3. **Then the L2 norm**, in float32 throughout. bf16 would quantise away a
       signal whose typical size is ~1e-3 relative to the values being
       subtracted.
    """
    if not teacher_logprobs:
        raise ValueError("compute_delta_norm needs at least one teacher")
    if ref_logprobs.dim() != 3:
        raise ValueError(
            f"ref_logprobs must be [B, T, K], got {tuple(ref_logprobs.shape)}"
        )

    r_lp = ref_logprobs.detach().float()
    r_lp = r_lp - torch.logsumexp(r_lp, dim=-1, keepdim=True)

    out = []
    for i, t in enumerate(teacher_logprobs):
        if t.shape != ref_logprobs.shape:
            raise ValueError(
                f"teacher {i} has shape {tuple(t.shape)} but ref has "
                f"{tuple(ref_logprobs.shape)}. Both must be scored on the "
                f"student's own top-K ids; a mismatch means the K axes are "
                f"different candidate sets and the difference is meaningless."
            )
        t_lp = t.detach().float()
        t_lp = t_lp - torch.logsumexp(t_lp, dim=-1, keepdim=True)
        d = t_lp - r_lp
        d = d - d.mean(dim=-1, keepdim=True)          # centre on the K axis
        out.append(torch.linalg.vector_norm(d, ord=2, dim=-1))

    dn = torch.stack(out, dim=-1)                     # [B, T, N]
    return torch.nan_to_num(dn, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)


# ===========================================================================
#  ABLATION: substituting the reliability proxy rho_{k,t}
# ===========================================================================
# TrustMOPD's rho is RL DISPLACEMENT, ||teacher_k - ref||. The component
# ablation asks whether the METHOD works because of that particular signal or
# would work with any per-token per-teacher scalar. Three substitutes are
# offered, each a quantity a reasonable person would reach for first:
#
#   confidence   rho = p_{T_k}(y_t) = 1/PPL   "trust the teacher that finds the
#                                              text least surprising"
#   negentropy   rho = log K - H(p_{T_k})     "trust the teacher that is peaked"
#   ts_kl        rho = KL(p_{T_k} || p_S)     "trust the teacher that disagrees
#                                              most with the student"
#
# 🔴 EVERYTHING ELSE IS HELD FIXED. Each substitute is fed through the SAME
# mu_k calibration and the SAME power normalisation softmax_k(gamma log(rho/mu_k)),
# at the same gamma, on the same data, with the same teachers. So a difference
# in the final score is attributable to the signal and to nothing else. That is
# the whole point, and it is why these live next to compute_delta_norm and
# return the same [B, T, N] contract rather than being separate weighting arms.
#
# 🔴 WHY `confidence` IS PERPLEXITY ON THE EMITTED TOKEN AND NOT max_v p_T(v).
# Peakedness, max_v p_T(v), mostly agrees with negentropy's per-token argmax,
# so it would duplicate `negentropy` rather than add a second substitute.
# Perplexity on the emitted token, rho = p_T(y_t), asks a
# genuinely different question -- "does this teacher predict what is actually
# being written" rather than "is this teacher sure of itself". A teacher can be
# sharply peaked and wrong, or flat and right.
#
# It also has the better reading as a ROUTER: low perplexity on this text means
# the text sits in that teacher's domain. That is a natural domain detector,
# which is exactly the job the weight is doing.
#
# 🔴 THE OTHER READING OF PERPLEXITY IS MATHEMATICALLY USELESS HERE.
# "PPL of the teacher's own distribution", exp(H(p_T)), gives rho = exp(-H),
# which is a strictly DECREASING function of H -- exactly like log K - H. Their
# per-token argmax over teachers is therefore identical by construction (up to
# float32 ties). Defining
# `confidence` that way would make it a literal duplicate of `negentropy`.
# Recorded because it is the obvious thing to reach for and it is wrong.
#
# 🔴 WHY NEGENTROPY IS SHIFTED BY log K AND NOT USED RAW.
# The power normalisation takes log(rho), so rho MUST be strictly positive.
# -H is <= 0 everywhere, so raw negative entropy cannot be passed through the
# shared machinery at all -- there is no "same normalisation" to compare against.
# log K - H = KL(p_T || Uniform_K) >= 0 is the unique additive shift that makes
# it non-negative while leaving it a strictly increasing function of -H, i.e.
# the ORDERING over teachers at every token is bit-identical to raw negative
# entropy. The shift does change the weights (log is not affine), but any
# positive-making transform would; this is the canonical one and it has an
# independent reading as divergence from uniform.
#
# 🔴 WHY ts_kl IS DIRECTED KL(p_T || p_S) AND NOT THE REVERSE.
# The OPD reward itself already contains -(log p_S - log p_T) weighted by p_S,
# i.e. a student-weighted expectation. Using the student-weighted direction as
# the WEIGHT too would make the weight and the reward the same functional of the
# same tensors, and a gain could not be read as "the weight is informative".
# KL(p_T || p_S) is teacher-weighted, so it is a genuinely different statistic.
#
# 🔴 SIGN. Each proxy is oriented so that a larger rho means more weight;
# feeding 1/rho instead is equivalent to negating gamma.
DNORM_PROXIES = ("displacement", "confidence", "negentropy", "ts_kl")

# Proxies that need the reference model / the student's own log-probs / the
# ids the student actually emitted. Declared as data so the trainer can assert
# its inputs BEFORE loading anything, instead of discovering a None three hours
# into a run.
DNORM_PROXY_NEEDS_REF = {"displacement"}
DNORM_PROXY_NEEDS_STUDENT = {"ts_kl"}
DNORM_PROXY_NEEDS_EMITTED = {"confidence"}


def emitted_token_column(
    student_top_k_ids: torch.Tensor,
    responses: torch.Tensor,
) -> torch.Tensor:
    """Where the emitted token sits inside the student's own top-K: ``[B, T]``.

    Returns ``-1`` at positions where the emitted token is NOT among the
    student's top-K candidates. Those positions carry no comparable
    per-teacher probability on this support, and ``compute_proxy_signal``
    turns them into a uniform weight rather than inventing a value.

    MEASURED offline on 1.55M real response tokens: 0.43% fall outside. Small,
    but not zero, and silently flooring them would bias whichever teacher
    happens to be flattest on exactly the tokens the student found unlikely.
    """
    if student_top_k_ids.dim() != 3:
        raise ValueError(
            f"student_top_k_ids must be [B, T, K], got "
            f"{tuple(student_top_k_ids.shape)}"
        )
    if responses.shape != student_top_k_ids.shape[:2]:
        raise ValueError(
            f"responses {tuple(responses.shape)} must be [B, T] matching "
            f"student_top_k_ids {tuple(student_top_k_ids.shape)}"
        )
    match = student_top_k_ids == responses.long().unsqueeze(-1)
    has = match.any(dim=-1)
    # argmax on a bool picks the FIRST True, which is what we want: top-K ids
    # are unique, so there is at most one.
    col = match.to(torch.uint8).argmax(dim=-1)
    return torch.where(has, col, torch.full_like(col, -1))


def _renorm_logp(x: torch.Tensor) -> torch.Tensor:
    """log-softmax on the K axis, in float32.

    A top-K slice of a vocabulary distribution does not sum to 1. Every
    consumer here (entropy, max-prob, KL) is only defined on a normalised
    distribution, and folding each model's own missing mass into the statistic
    is exactly the bug compute_delta_norm's step 1 exists to avoid.
    """
    z = x.detach().float()
    return z - torch.logsumexp(z, dim=-1, keepdim=True)


def compute_proxy_signal(
    proxy: str,
    teacher_logprobs: list[torch.Tensor],
    ref_logprobs: torch.Tensor | None = None,
    student_logprobs: torch.Tensor | None = None,
    emitted_col: torch.Tensor | None = None,
) -> torch.Tensor:
    """The reliability proxy ``rho_{k,t}`` as ``[B, T, N]``, non-negative.

    ``proxy='displacement'`` is TrustMOPD itself and simply delegates to
    ``compute_delta_norm``, so the ablation arms and the main arm cannot drift
    apart: there is ONE implementation of the default path.

    All tensors are ``[B, T, K]`` scored on the STUDENT's own top-K ids
    (``top_k_strategy='only_stu'``). A mismatch is refused rather than
    broadcast: two different candidate sets make every one of these statistics
    a comparison between different things while still producing a number.

    ``emitted_col`` is ``[B, T]`` from :func:`emitted_token_column` and is
    required by ``confidence`` only.
    """
    if proxy not in DNORM_PROXIES:
        raise ValueError(
            f"mt_opd.dnorm_proxy must be one of {list(DNORM_PROXIES)}, got {proxy!r}"
        )
    if not teacher_logprobs:
        raise ValueError("compute_proxy_signal needs at least one teacher")

    if proxy == "displacement":
        if ref_logprobs is None:
            raise ValueError(
                "dnorm_proxy='displacement' needs ref_logprobs (the MixSFT "
                "reference); ||teacher_k - ref|| is undefined without it"
            )
        return compute_delta_norm(
            teacher_logprobs=teacher_logprobs, ref_logprobs=ref_logprobs
        )

    if proxy == "ts_kl":
        if student_logprobs is None:
            raise ValueError(
                "dnorm_proxy='ts_kl' needs student_logprobs "
                "(batch['student_top_k_log_probs'])"
            )
        if student_logprobs.dim() != 3:
            raise ValueError(
                f"student_logprobs must be [B, T, K], got "
                f"{tuple(student_logprobs.shape)}"
            )
        s_lp = _renorm_logp(student_logprobs)

    ref_shape = tuple(teacher_logprobs[0].shape)
    n_k = ref_shape[-1]
    log_k = float(math.log(max(int(n_k), 2)))

    if proxy == "confidence":
        if emitted_col is None:
            raise ValueError(
                "dnorm_proxy='confidence' is the teacher's PERPLEXITY ON THE "
                "EMITTED TOKEN, p_T(y_t), so it needs emitted_col from "
                "emitted_token_column(student_top_k_ids, responses). Refused "
                "rather than silently falling back to max_v p_T(v): that "
                "fallback mostly agrees with the negentropy arm, "
                "so the run would quietly become a duplicate of another arm."
            )
        if tuple(emitted_col.shape) != ref_shape[:2]:
            raise ValueError(
                f"emitted_col {tuple(emitted_col.shape)} must be [B, T] "
                f"matching the teacher tensors {ref_shape[:2]}"
            )
        valid = emitted_col >= 0
        safe = emitted_col.clamp_min(0).long().unsqueeze(-1)     # [B, T, 1]

    out = []
    for i, t in enumerate(teacher_logprobs):
        if tuple(t.shape) != ref_shape:
            raise ValueError(
                f"teacher {i} has shape {tuple(t.shape)} but teacher 0 has "
                f"{ref_shape}. Every model must be scored on the student's own "
                f"top-K ids; a mismatch means the K axes are different candidate "
                f"sets and the proxy compares different things."
            )
        t_lp = _renorm_logp(t)
        if proxy == "confidence":
            # p_T(y_t) = 1 / PPL_t. In (0, 1].
            rho = t_lp.gather(-1, safe).squeeze(-1).exp()
            # Emitted token outside the student's top-K: no comparable value
            # exists on this support. Give every teacher the SAME constant, so
            # the softmax returns a uniform weight -- "no information here" is
            # true and is the only honest answer.
            rho = torch.where(valid, rho, torch.ones_like(rho))
        elif proxy == "negentropy":
            # log K - H = KL(p_T || Uniform_K) >= 0. See the header for why the
            # shift is not optional.
            h = -(t_lp.exp() * t_lp).sum(dim=-1)
            rho = (log_k - h).clamp_min(0.0)
        elif proxy == "ts_kl":
            if tuple(student_logprobs.shape) != ref_shape:
                raise ValueError(
                    f"student_logprobs {tuple(student_logprobs.shape)} does not "
                    f"match teacher shape {ref_shape}"
                )
            rho = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).clamp_min(0.0)
        else:                                            # unreachable
            raise AssertionError(proxy)
        out.append(rho)

    r = torch.stack(out, dim=-1)                          # [B, T, N]
    return torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)


def apply_response_level_weights(
    weights: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """ABLATION: replace per-token weights by their per-rollout average.

    ``w_resp_{i,k,t} = (1/|y_i|) sum_t w_{i,k,t}``, the same value at every
    token of rollout ``i``.

    This is the ALLOCATION-GRANULARITY ablation and it is deliberately
    conservative: because every ``w_{i,:,t}`` already sums to 1 over teachers,
    the average does too, so the arm keeps EXACTLY the total supervision mass
    each teacher receives inside each rollout and removes only its alignment
    with individual states. Anything else -- renormalising differently, or
    averaging the proxy instead of the weights -- would change the mass as well
    and the comparison would no longer isolate granularity.

    Padding is excluded from both the sum and the count: a prompt-side or
    padding position has no weight worth averaging, and including it would make
    the result depend on how long the batch's longest rollout happened to be.
    """
    if weights.dim() != 3:
        raise ValueError(f"weights must be [B, T, N], got {tuple(weights.shape)}")
    if response_mask.shape != weights.shape[:2]:
        raise ValueError(
            f"response_mask {tuple(response_mask.shape)} must be [B, T] matching "
            f"weights {tuple(weights.shape)}"
        )
    w = weights.float()
    m = response_mask.to(dtype=w.dtype).unsqueeze(-1)         # [B, T, 1]
    cnt = m.sum(dim=1, keepdim=True)                          # [B, 1, 1]
    avg = (w * m).sum(dim=1, keepdim=True) / cnt.clamp_min(1.0)

    # A rollout with no response tokens has no average to speak of. Uniform is
    # the only defined answer; leaving the zeros would hand a row a weight
    # vector that sums to 0 and silently zero its reward.
    n = w.shape[-1]
    empty = cnt <= 0
    if bool(empty.any()):
        avg = torch.where(empty.expand_as(avg), torch.full_like(avg, 1.0 / n), avg)

    avg = avg / avg.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return avg.expand_as(w).contiguous()


class DeltaScaleTracker:
    """Per-teacher scale ``s_i = mean_t ||d_{i,t}||``, frozen after a warmup.

    Mirrors ``JsMedianTracker``'s contract (``observe`` / ``is_ready`` /
    ``scale``) so the trainer's control flow keeps the same shape, but stores two
    scalars per teacher instead of a 200k-sample buffer: a mean needs only a
    running sum and a count.

    🔴 FREEZING IS THE POINT, NOT AN OPTIMISATION. ``s_i`` must NOT be recomputed
    per batch. The three teachers' scales differ by several times (see
    config/scales.json), and that spread is a property of how much RL training each teacher
    received -- a constant of the setup. A batch-local ``s_i`` would additionally
    fold THAT batch's domain composition into the divisor, cancelling exactly the
    per-token signal this weighting is built on. ``JsMedianTracker``'s docstring
    makes the same point for the median.

    Only response tokens are observed; padding would drag every mean toward
    whatever the pad position's log-probs happen to be.
    """

    def __init__(
        self,
        n_teachers: int,
        warmup_steps: int = 10,
        initial: Sequence[float] | None = None,
    ):
        if n_teachers < 1:
            raise ValueError("n_teachers must be >= 1")
        if initial is None and warmup_steps < 1:
            raise ValueError(
                "warmup_steps must be >= 1 when no initial scales are given: "
                "with no warmup and no calibration there is nothing to divide by"
            )
        self.n = int(n_teachers)
        self.warmup_steps = int(warmup_steps)
        self._sum = [0.0] * self.n
        self._cnt = [0] * self.n
        self.steps_seen = 0
        self.scale: torch.Tensor | None = None
        self.frozen_at_step: int | None = None

        if initial is not None:
            s = torch.as_tensor([float(x) for x in initial], dtype=torch.float32)
            if s.numel() != self.n:
                raise ValueError(
                    f"initial scales have {s.numel()} entries, expected {self.n}"
                )
            if not bool((s > 0).all()):
                raise ValueError(
                    f"initial scales must all be > 0 (they are divisors), got "
                    f"{s.tolist()}"
                )
            self.scale = s
            self.frozen_at_step = 0

    @property
    def is_ready(self) -> bool:
        return self.scale is not None

    def observe(self, delta_norm: torch.Tensor, response_mask: torch.Tensor) -> None:
        """Accumulate response-token values; freeze once ``warmup_steps`` seen."""
        if self.is_ready:
            return
        if delta_norm.dim() != 3 or delta_norm.shape[-1] != self.n:
            raise ValueError(
                f"delta_norm must be [B, T, {self.n}], got "
                f"{tuple(delta_norm.shape)}"
            )
        m = response_mask.bool()
        for i in range(self.n):
            v = delta_norm[..., i].detach()[m].float()
            if v.numel():
                self._sum[i] += float(v.sum().item())
                self._cnt[i] += int(v.numel())
        self.steps_seen += 1
        if self.steps_seen >= self.warmup_steps:
            self._freeze()

    def _freeze(self) -> None:
        s = []
        for i in range(self.n):
            if self._cnt[i] == 0:
                raise ValueError(
                    f"teacher {i} saw no response tokens during {self.steps_seen} "
                    f"warmup steps, so its scale is undefined. Refusing to freeze "
                    f"rather than substituting a value: a wrong divisor silently "
                    f"changes which teacher wins at every token."
                )
            m = self._sum[i] / self._cnt[i]
            if not (m > 0) or not np.isfinite(m):
                raise ValueError(
                    f"teacher {i} has mean ||d|| = {m}, which cannot be a divisor. "
                    f"That means the teacher is numerically identical to ref on "
                    f"every observed token -- check that the teacher checkpoint is "
                    f"not the reference checkpoint by mistake."
                )
            s.append(m)
        self.scale = torch.as_tensor(s, dtype=torch.float32)
        self.frozen_at_step = self.steps_seen
        self._sum = [0.0] * self.n
        self._cnt = [0] * self.n


def build_power_weights(
    delta_norm: torch.Tensor,
    scale: torch.Tensor,
    gamma: float = 5.0,
) -> torch.Tensor:
    """``w_{i,t} = r_{i,t}^gamma / sum_j r_{j,t}^gamma`` with ``r = ||d|| / s``.

    Computed in log space (``softmax(gamma * log r)``) rather than as a literal
    ratio of powers: ``r`` spans nearly two orders of magnitude, and at
    gamma = 7 a direct ``r ** gamma``
    overflows float32. The two forms are algebraically identical.

    ``gamma`` is the ONLY knob and it controls sharpness alone -- it cannot change
    which teacher wins, because ``x -> x^gamma`` is strictly increasing for gamma > 0.
    A larger gamma commits hard (close to one-hot) on more tokens.
    """
    if delta_norm.dim() != 3:
        raise ValueError(
            f"delta_norm must be [B, T, N], got {tuple(delta_norm.shape)}"
        )
    s = scale.to(device=delta_norm.device, dtype=torch.float32).reshape(1, 1, -1)
    if s.shape[-1] != delta_norm.shape[-1]:
        raise ValueError(
            f"scale has {s.shape[-1]} entries but delta_norm has "
            f"{delta_norm.shape[-1]} teachers"
        )
    if not bool((s > 0).all()):
        raise ValueError(f"scales must be > 0, got {scale.tolist()}")
    if not gamma > 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")

    # Floor before the log: a token where a teacher is numerically identical to
    # ref gives ||d|| = 0, and log(0) = -inf would zero that teacher's weight.
    # That is arguably right, but if it happened for ALL teachers at one token the
    # softmax would be 0/0. The floor sits far below the observed minimum of the
    # ratio, so it never binds on real data.
    r = (delta_norm.float() / s).clamp_min(1e-12)
    return torch.softmax(float(gamma) * torch.log(r), dim=-1)


def compute_delta_norm_metrics(
    delta_norm: torch.Tensor,
    weights: torch.Tensor,
    response_mask: torch.Tensor,
    domain_order: list[str] | None = None,
    scale: torch.Tensor | None = None,
) -> dict:
    """Diagnostics for the RL-displacement arm.

    ``eff_teachers = exp(entropy)`` is the sharpness reading to watch: continuous,
    threshold-free, and directly readable as "how many teachers are effectively
    being listened to" (1.0 = a hard choice, N = uniform). The two one-hot
    fractions are reported too because that is what "one-hot proportion" means in
    conversation, but a threshold statistic moves when the threshold moves.
    """
    m = response_mask.bool()
    if not m.any():
        return {}
    w = weights[m].float()                            # [M, N]
    dn = delta_norm[m].float()
    mx = w.max(dim=-1).values
    ent = -(w * torch.log(w.clamp_min(1e-12))).sum(dim=-1)

    out = {
        "mt_opd/dnorm/onehot_frac_090": float((mx >= 0.9).float().mean()),
        "mt_opd/dnorm/onehot_frac_099": float((mx >= 0.99).float().mean()),
        "mt_opd/dnorm/max_weight_mean": float(mx.mean()),
        "mt_opd/dnorm/eff_teachers": float(torch.exp(ent).mean()),
    }
    for i in range(w.shape[-1]):
        name = (
            domain_order[i]
            if domain_order is not None and i < len(domain_order)
            else str(i)
        )
        out[f"mt_opd/dnorm/weight_{name}"] = float(w[:, i].mean())
        out[f"mt_opd/dnorm/argmax_share_{name}"] = float(
            (w.argmax(dim=-1) == i).float().mean()
        )
        out[f"mt_opd/dnorm/norm_{name}"] = float(dn[:, i].mean())
        if scale is not None and i < scale.numel():
            out[f"mt_opd/dnorm/scale_{name}"] = float(scale[i])
    return out
