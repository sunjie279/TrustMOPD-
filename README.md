<div align="center">

# Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation

**TrustMOPD** &mdash; label-free, token-level supervision allocation for multi-teacher on-policy distillation

[![arXiv](https://img.shields.io/badge/arXiv-2609.23697-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2609.23697)
[![Hugging Face Papers](https://img.shields.io/badge/Hugging%20Face-Paper-yellow?logo=huggingface)](https://huggingface.co/papers/2609.23697)
[![PDF](https://img.shields.io/badge/PDF-arXiv-red.svg)](https://arxiv.org/pdf/2609.23697)

Jie Sun, Mao Zheng, Mingyang Song, Zeyuan Liu, Gengsheng Li, Houcheng Jiang, Yilin Cheng, Bichuan Feng, Yuchen Cai, Junfeng Fang, Xiang Wang

</div>

<p align="center">
  <img src="assets/overview.png" width="96%" alt="TrustMOPD overview">
</p>

> **TL;DR.** Domain-routed multi-teacher on-policy distillation (MOPD) picks *one*
> teacher per prompt from its domain label and keeps it for the whole response.
> TrustMOPD instead decides **at every token, without any domain label**, how much
> to listen to each teacher. It measures how far each RL specialist's next-token
> preferences have moved away from the shared pre-RL reference at the student's
> current prefix, calibrates that displacement per teacher with a fixed offline
> constant, and turns the calibrated scores into mixing weights. With three
> SmolLM3-3B specialists (math / code / instruction following) it closes
> **91.5 %** (SingleCap) and **98.0 %** (MultiCap) of the gap between the initial
> student and oracle-routed teachers, versus 54.4 % / 54.5 % for the strongest
> label-free baseline, and comes within 0.14 points of label-based MOPD on
> SingleCap.

## News

- **2026-10** &mdash; Training code released.
- **2026-09** &mdash; Paper available on [arXiv](https://arxiv.org/abs/2609.23697) and [Hugging Face Papers](https://huggingface.co/papers/2609.23697).

## Contents

- [Paper key points](#paper-key-points)
  - [1. The problem: example-level routing is the wrong granularity](#kp1-the-problem-example-level-routing-is-the-wrong-granularity)
  - [2. The observation: specialists move away from the reference most on their own domain](#kp2-the-observation-specialists-move-away-from-the-reference-most-on-their-own-domain)
  - [3. The method](#kp3-the-method)
  - [4. Implementation: one mixed log-target, not K losses](#kp4-implementation-one-mixed-log-target-not-k-losses)
  - [5. Theory](#kp5-theory-what-the-displacement-measures)
  - [6. Experimental setup](#kp6-experimental-setup)
  - [7. Main results](#kp7-main-results)
  - [8. Where the supervision goes](#kp8-where-the-supervision-goes)
  - [9. Ablations](#kp9-ablations-which-component-matters)
  - [10. Sensitivity and transfer](#kp10-sensitivity-and-transfer)
  - [11. Cost and limitations](#kp11-cost-and-limitations)
- [From the paper to the code](#from-the-paper-to-the-code)
- [Reproducing the SingleCap run](#reproducing-the-singlecap-run)
  - [1. What you need](#1-what-you-need) &middot; [2. Run it](#2-run-it) &middot; [3. The settings](#3-the-settings-and-which-of-them-are-the-objective) &middot; [4. `s_i` / `µ_k`](#4-s_i-is-part-of-the-configuration-not-a-free-parameter) &middot; [5. Health checks](#5-is-the-run-healthy) &middot; [6. Things that look wrong](#6-things-that-look-wrong-and-are-not) &middot; [7. Layout](#7-layout) &middot; [8. Datasets](#8-the-datasets-and-how-to-regenerate-them)
- [Citation](#citation) &middot; [Acknowledgements](#acknowledgements) &middot; [License](#license)

---

# Paper key points

Notation follows the paper: $\pi_\theta$ is the student, $\pi_1,\dots,\pi_K$ are
the $K=3$ teachers, $\pi_{\mathrm{ref}}$ is the shared pre-RL checkpoint they were
all RL-trained from, $s_t=(x,y_{<t})$ is a **student-generated** state, and
$p_{\theta,t}$, $q_{k,t}$, $q_{\mathrm{ref},t}$ are the next-token distributions of
the student, teacher $k$ and the reference at $s_t$.

<a id="kp1-the-problem-example-level-routing-is-the-wrong-granularity"></a>
## KP1. The problem: example-level routing is the wrong granularity

On-policy distillation (OPD) trains the student on its own rollouts and queries
the teacher at the prefixes the student actually visits. Multi-teacher OPD
extends this to several complementary specialists. The standard domain-routed
objective uses the prompt's label $d(x)$ to select one teacher for the entire
response:

$$
\mathcal{L}_{\mathrm{MOPD}}(\theta)=\mathbb{E}_{x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}\Bigg[\frac{1}{|y|}\sum_{t=1}^{|y|} D_{\mathrm{KL}}\big(p_{\theta,t} \Vert q_{d(x),t}\big)\Bigg].
$$

This silently assumes that **(i)** a domain label exists and identifies a
suitable teacher, and **(ii)** that teacher stays suitable for every token. Both
break in practice:

- Mixed training corpora often carry **no reliable domain label**.
- **Supervision needs change inside a response.** A prompt that asks to *derive*
  a math result, *verify* it with code and *return JSON* needs a math expert,
  then a code expert, then a format expert &mdash; one fixed teacher cannot fit
  every token (Figure above, panel a).
- **Global expertise is not local reliability.** What a teacher is good at
  overall does not say whether its signal is worth transferring *at the current
  student prefix*.
- **Teacher&ndash;student disagreement is not a reliability measure either**: a large
  discrepancy can reflect real expertise, but also style or idiosyncrasies the
  student need not learn.

What is needed is a reliability estimate that is **state-dependent**,
**comparable across teachers**, and **label-free**.

<a id="kp2-the-observation-specialists-move-away-from-the-reference-most-on-their-own-domain"></a>
## KP2. The observation: specialists move away from the reference most on their own domain

<img src="assets/displacement_calibration.png" width="40%" align="right" alt="Displacement and calibration">

When the teachers are domain-specific RL fine-tunes of a common
$\pi_{\mathrm{ref}}$, the amount by which a teacher's next-token preferences have
moved away from $\pi_{\mathrm{ref}}$ is a direct trace of what its RL run
specialised it for. Measured on SingleCap rollouts (paper Fig. 3a), the mean raw
displacement $\rho_k$ is:

| teacher \ prompt domain | Math | Code | IF |
|---|:-:|:-:|:-:|
| RL-Math | **4.08** | 3.59 | 1.97 |
| RL-Code | 6.33 | **10.05** | 3.53 |
| RL-IF   | 1.24 | 1.23 | **11.83** |

- Every teacher moves **most on its own domain** (row-wise maximum on the
  diagonal) &rarr; displacement is a usable, label-free *proxy for local
  reliability*.
- But raw magnitudes are **not comparable across teachers**: on math prompts the
  code teacher (6.33) moves more than the math teacher (4.08). Independent RL
  runs differ in reward scale, KL strength, update magnitude and length, so a
  per-teacher **calibration** is required (panel b on the right).

Unlike teacher&ndash;student divergence, teacher&ndash;*reference* displacement
isolates the change induced by specialist training, rather than mixing expertise
gaps with stylistic differences between teacher and student.

<br clear="right"/>

<a id="kp3-the-method"></a>
## KP3. The method

TrustMOPD has three steps: **displacement &rarr; calibration &rarr; allocation**.

**(a) Centered reference-relative displacement** (paper Eq. 2). At every
student-generated state,

$$
d_{k,t}(v)=\log\frac{q_{k,t}(v)}{q_{\mathrm{ref},t}(v)}-\frac{1}{|\mathcal{V}|}\sum_{v'\in\mathcal{V}}\log\frac{q_{k,t}(v')}{q_{\mathrm{ref},t}(v')},\qquad
\rho_{k,t}=\lVert d_{k,t}\rVert_2 .
$$

- *Centering* removes the token-independent part of the log-ratio, which carries
  no information about relative preferences (a softmax is invariant to adding a
  constant). The centered vector is the unique minimum-norm representative of
  the log-ratio up to such shifts, and it preserves every pairwise log-odds change
  exactly: $d_{k,t}(v)-d_{k,t}(u)$ is the teacher-minus-reference change in the
  log odds of $v$ versus $u$ (Prop. 1).
- The *L2 norm* keeps the magnitude and drops the direction, giving one
  non-negative score per teacher and token.
- Because both distributions are conditioned on the student's prefix,
  $\rho_{k,t}$ **varies along the trajectory**.
- In practice everything is computed on the student's **top-$C$ candidate set**
  ($C=128$), with teacher and reference renormalised on that set; the properties
  above hold exactly on the candidate set.

**(b) Fixed offline calibration** (Eq. 3). Before training, roll out the
*initial* student on unlabeled calibration prompts (8 batches) and record each
teacher's token-weighted mean displacement:

$$
\mu_k=\frac{\mathbb{E}_{\mathrm{cal}}\big[\sum_{t=1}^{|y|}\rho_{k,t}\big]}{\mathbb{E}_{\mathrm{cal}}\big[|y|\big]},\qquad r_{k,t}=\frac{\rho_{k,t}}{\mu_k}.
$$

Every teacher then has unit mean score on the calibration distribution, and
$r_{k,t}>1$ means "this teacher is moved more than usual here". The division
cancels any teacher-specific multiplicative factor (e.g. the KL coefficient, see
KP5). $\mu_k$ is **frozen** for the whole run while $\rho_{k,t}$ is recomputed on
the evolving student: a batch-local divisor would force every batch's mean to 1
and erase exactly the signal being measured (App. A.3). No domain labels are
used. The constants used in the paper (Table 7) are

| prompt set | $\mu_{\mathrm{math}}$ | $\mu_{\mathrm{code}}$ | $\mu_{\mathrm{IF}}$ |
|---|:-:|:-:|:-:|
| SingleCap | 3.640 | 7.482 | 1.722 |
| MultiCap  | 3.809 | 8.223 | 1.269 |

Before any distillation, the calibrated score already picks the matching
specialist in every domain on held-out prompts (Table 6): math prompts
1.120 vs 0.846 / 0.719, code prompts 1.343 vs 0.987 / 0.714, IF prompts
6.868 vs 0.541 / 0.472.

**(c) Power-normalised allocation and the weighted objective** (Eqs. 4&ndash;6).

$$
w_{k,t}=\frac{r_{k,t}^{\gamma}}{\sum_{j=1}^{K} r_{j,t}^{\gamma}},\qquad
\mathcal{L}_{\mathrm{TrustMOPD}}(\theta)=\mathbb{E}\Bigg[\frac{1}{|y|}\sum_{t=1}^{|y|}\sum_{k=1}^{K} w_{k,t} D_{\mathrm{KL}}\big(p_{\theta,t} \Vert q_{k,t}\big)\Bigg].
$$

- $\gamma>1$ sharpens the allocation towards higher-scoring teachers; the default
  is $\gamma=7$. Since $z\mapsto z^\gamma$ is strictly increasing, $\gamma$ only
  controls **sharpness**, never *which* teacher ranks first.
- Setting $w_{k,t}=\mathbb{I}\lbrace k=d(x)\rbrace$ recovers domain-routed MOPD exactly;
  TrustMOPD replaces this label-based one-hot by label-free, per-token weights.
- Weights are computed on each sampled rollout and treated as constants
  (stop-gradient) during the update. No learned router, verifier or debate is
  involved.

<a id="kp4-implementation-one-mixed-log-target-not-k-losses"></a>
## KP4. Implementation: one mixed log-target, not K losses

Reverse KL is affine in the teacher log-probabilities, so the weighted sum of
$K$ distillation losses collapses into **one** loss against a normalised weighted
geometric mean of the teachers (Prop. 2, App. A.4):

$$
\sum_{k} w_{k,t} D_{\mathrm{KL}}(p_{\theta,t} \Vert q_{k,t})=D_{\mathrm{KL}}\big(p_{\theta,t} \Vert \tilde q_{\mathrm{mix},t}\big)-\log Z_{\mathrm{mix},t},
\qquad \tilde q_{\mathrm{mix},t}\propto\prod_k q_{k,t}^{w_{k,t}} .
$$

$Z_{\mathrm{mix}}$ does not depend on $\theta$, so the gradient is identical. The
code therefore **mixes the teachers' log-probs first and computes the OPD reward
once** on that mixture. Per step this costs one extra forward pass (the
reference) on top of the three teachers that uniform weighting already scores.

Training loop (paper Algorithm 2, per token): take the student's top-$C$ set
&rarr; score teachers and reference on it &rarr; $\rho_{k,t}$ &rarr;
$w_{k,t}=\mathrm{stopgrad}\big((\rho_{k,t}/\mu_k)^\gamma/\sum_j(\rho_{j,t}/\mu_j)^\gamma\big)$
&rarr; $\tilde q_{\mathrm{mix},t}=\mathrm{softmax}_{A_t}\big(\sum_k w_{k,t}\log q_{k,t}\big)$
&rarr; $D_{\mathrm{KL}}(p_{\theta,t} \Vert \tilde q_{\mathrm{mix},t})$, averaged within each
response and then over the batch.

<a id="kp5-theory-what-the-displacement-measures"></a>
## KP5. Theory: what the displacement measures

- **Model-free fact.** For positive distributions, $d_{k,t}(v)-d_{k,t}(u)$ is
  exactly the change in log odds between tokens $v$ and $u$ that teacher $k$'s
  training introduced relative to the reference &mdash; independent of how the
  teacher was trained.
- **Theorem 1 (utility-contrast recovery).** If teacher $k$ is the
  Bellman-optimal policy of a finite-horizon objective with a per-state KL
  penalty (coefficient $\beta_k$) towards $\pi_{\mathrm{ref}}$, then
  $d_{k,t}(v)=\big(Q^\star_k(s_t,v)-\bar Q^\star_{k,t}\big)/\beta_k$ and
  $\rho_{k,t}=\lVert Q^\star_k(s_t,\cdot)-\bar Q^\star_{k,t}\mathbf{1}\rVert_2/\beta_k$.
  The displacement measures **how strongly the teacher's continuation utility
  varies across next-token choices** at this state: large when the choice
  matters to the teacher's objective, small when it does not.
- **Corollary 1 (relative-utility allocation).** Calibration cancels the unknown
  $1/\beta_k$: $r_{k,t}=\sigma_{k,t}/\bar\sigma_k$ with
  $\sigma_{k,t}=\lVert Q^\star_k(s_t,\cdot)-\bar Q^\star_{k,t}\mathbf 1\rVert_2$, so
  supervision goes to the teacher whose utility contrast is largest *relative to
  its own baseline*.
- **Scope.** The utility reading assumes idealised optimal teachers. Centering
  (Prop. 1), the frozen-divisor analysis (App. A.3) and the exact aggregation
  identity (Prop. 2) hold without that assumption, also for teachers trained
  without a KL penalty.

<a id="kp6-experimental-setup"></a>
## KP6. Experimental setup

| | |
|---|---|
| Student init & reference | [`Open-MOPD-SmolLM3-3B-MixSFT`](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT) (the same checkpoint plays both roles) |
| Teachers ($K=3$) | `Open-MOPD-SmolLM3-3B-RL-Math`, `-RL-Code`, `-RL-IF` (RL fine-tunes of MixSFT) |
| **SingleCap** (7,458 prompts) | math 1,540 / code 1,870 / IF 4,048; one capability per prompt, so a unique domain label exists |
| **MultiCap** (7,458 prompts) | math 256 / code 256 / IF 1,579 / math+IF 2,131 / code+IF 2,980 / math+code 256 &mdash; 72.0 % combine two capabilities and have **no** unique label |
| Training | 116 steps, 64 prompts/step, 1 rollout/prompt, temperature 0.6, prompt &le; 4096, response &le; 8192, AdamW lr $10^{-6}$ (3 % warm-up, then constant), bf16, $C=128$, $\gamma=7$ |
| Baselines | Uniform ($1/K$), Random (per-token Dirichlet(1,&hellip;,1)), three single-teacher OPD runs, label-based MOPD (SingleCap only) |
| References (no training) | initial student, parameter average of the teachers, **oracle-routed teachers** (the matching specialist answers each benchmark) |
| Evaluation | Math: AIME 25/26 (16 samples); Code: LiveCodeBench v5/v6 (5 samples); IF: IFEval / IFBench (1 sample); temperature 0.6. Overall = mean of the three domain scores |
| Protocol | 5 training seeds, **final** checkpoint, no evaluation-based checkpoint selection; evaluation data removed from both training sets |

<a id="kp7-main-results"></a>
## KP7. Main results

Paper Table 1 (mean &plusmn; std over 5 seeds for trained methods; best
label-free method per block in bold):

| Data | Method | Math (AIME 25/26) | Code (LCB v5/v6) | IF (IFEval/IFBench) | **Overall** | $\Delta_{\mathrm{Init}}$ |
|---|---|:-:|:-:|:-:|:-:|:-:|
| &mdash; | Student initialisation | 17.02 | 15.97 | 41.66 | 24.89 | 0.00 |
| &mdash; | Math teacher alone | 22.50 | 17.26 | 41.16 | 26.97 | +2.08 |
| &mdash; | Code teacher alone | 20.62 | 21.34 | 41.55 | 27.84 | +2.95 |
| &mdash; | IF teacher alone | 15.83 | 14.92 | 47.73 | 26.16 | +1.27 |
| &mdash; | Oracle-routed teachers | 22.50 | 21.34 | 47.73 | 30.52 | +5.63 |
| &mdash; | Parameter-averaged teacher | 19.29 | 16.84 | 43.86 | 26.66 | +1.77 |
| SingleCap | MOPD (uses labels) | 22.58 &plusmn;0.77 | 20.48 &plusmn;0.39 | 47.49 &plusmn;1.37 | 30.18 &plusmn;0.25 | +5.29 |
| SingleCap | Uniform | 20.14 &plusmn;0.23 | 18.67 &plusmn;0.38 | 45.04 &plusmn;1.23 | 27.95 &plusmn;0.59 | +3.06 |
| SingleCap | Random | 20.22 &plusmn;0.95 | 18.31 &plusmn;0.59 | 44.62 &plusmn;0.99 | 27.72 &plusmn;0.72 | +2.83 |
| SingleCap | Single teacher: math | 21.80 &plusmn;0.61 | 17.01 &plusmn;0.45 | 40.80 &plusmn;0.73 | 26.54 &plusmn;0.29 | +1.65 |
| SingleCap | Single teacher: code | 20.44 &plusmn;1.48 | 20.77 &plusmn;0.56 | 42.17 &plusmn;0.71 | 27.79 &plusmn;0.55 | +2.90 |
| SingleCap | Single teacher: IF | 16.41 &plusmn;0.50 | 15.60 &plusmn;0.51 | 48.33 &plusmn;0.53 | 26.78 &plusmn;0.13 | +1.89 |
| SingleCap | **TrustMOPD** | 21.91 &plusmn;0.61 | 20.67 &plusmn;0.75 | 47.56 &plusmn;0.48 | **30.04 &plusmn;0.47** | **+5.15** |
| MultiCap | Uniform | 20.20 &plusmn;0.43 | 18.87 &plusmn;0.52 | 43.88 &plusmn;1.42 | 27.65 &plusmn;0.53 | +2.76 |
| MultiCap | Random | 20.24 &plusmn;1.13 | 18.95 &plusmn;0.66 | 44.69 &plusmn;1.20 | 27.96 &plusmn;0.49 | +3.07 |
| MultiCap | Single teacher: math | 21.88 &plusmn;0.66 | 17.20 &plusmn;0.70 | 41.80 &plusmn;1.28 | 26.96 &plusmn;0.55 | +2.07 |
| MultiCap | Single teacher: code | 20.18 &plusmn;0.94 | 21.25 &plusmn;0.37 | 41.83 &plusmn;1.71 | 27.75 &plusmn;0.69 | +2.86 |
| MultiCap | Single teacher: IF | 15.52 &plusmn;0.87 | 14.70 &plusmn;0.80 | 46.98 &plusmn;0.80 | 25.73 &plusmn;0.38 | +0.84 |
| MultiCap | **TrustMOPD** | 22.92 &plusmn;1.40 | 20.69 &plusmn;0.50 | 47.62 &plusmn;1.41 | **30.41 &plusmn;0.60** | **+5.52** |

- **Approaches label-based routing without labels (SingleCap).** 30.04 overall,
  0.14 below MOPD and 2.09 above the best label-free baseline (Uniform). Gap
  recovery $\Delta_{\mathrm{Init}}/(30.52-24.89)$: **91.5 %** vs 54.4 %.
- **Stays effective when prompts mix capabilities (MultiCap).** 30.41 overall,
  2.45 above the best label-free baseline (Random); gap recovery **98.0 %** vs
  54.5 %. Here label-based MOPD is not even defined.
- TrustMOPD improves over the initial student in **all three domains** in both
  settings, which no single-teacher run does.

<a id="kp8-where-the-supervision-goes"></a>
## KP8. Where the supervision goes

<p align="center">
  <img src="assets/allocation_analysis.png" width="96%" alt="Allocation analysis">
</p>

Domain labels are used below **only for analysis**, never for allocation.

- **Domain alignment on SingleCap** (panels b, c). The matching teacher receives
  mean weight 0.69 (math), 0.65 (code) and 0.99 (IF), and has the largest
  rollout-averaged weight on **98 % / 91 % / 100 %** of rollouts.
- **Relevant teachers on MultiCap** (panel d). The two composition-matched
  teachers jointly receive 0.89 (math+IF), 0.75 (code+IF) and 0.73 (math+code)
  of the weight, all above the 2/3 that uniform weighting would give. On math+IF
  prompts: math 0.51, IF 0.38, code 0.11.
- **Allocation changes within a response** (panel e). In a math+IF answer, the
  math teacher dominates around the operands "7", "13", "91" and their sum;
  once "111" is obtained the IF teacher takes over the concluding sentence and
  the `\boxed{111}` formatting, and the code teacher stays weak throughout.
- **Case studies (App. E).**
  *Arithmetic*: at "1558 &minus; 594 =", only the math teacher's top-1 is the
  correct "964" (the others say "962"); it receives $w=0.999$ and the token-level
  target puts 0.537 on the correct continuation versus 0.344 with response-level
  weights. *No-comma constraint*: only the IF teacher's top-1 avoids a comma; its
  weight rises to 0.602 at that token (response mean 0.486), lowering the
  target's comma mass from 0.406 to 0.390.

<a id="kp9-ablations-which-component-matters"></a>
## KP9. Ablations: which component matters

Each variant changes one component; everything else (student, teachers, data,
$\gamma$, protocol) is fixed. Overall score, with the difference to full
TrustMOPD (paper Fig. 4 / Table 9):

| Variant | SingleCap | MultiCap |
|---|:-:|:-:|
| **TrustMOPD (full)** | **30.04** | **30.41** |
| proxy &rarr; teacher likelihood $q_{k,t}(y_t)$ | 28.41 (&minus;1.63) | 28.33 (&minus;2.08) |
| proxy &rarr; negative entropy $\log C - H(q_{k,t})$ | 28.41 (&minus;1.63) | 28.93 (&minus;1.48) |
| proxy &rarr; teacher&ndash;student $D_{\mathrm{KL}}(q_{k,t} \Vert p_{\theta,t})$ | 27.96 (&minus;2.08) | 27.35 (&minus;3.06) |
| without calibration ($\mu_k=1$) | 29.73 (&minus;0.31) | 29.13 (&minus;1.28) |
| response-level weights (rollout mean of $w_{k,t}$) | 29.99 (&minus;0.05) | 29.49 (&minus;0.92) |
| Uniform $1/K$ (control) | 27.95 (&minus;2.09) | 27.65 (&minus;2.76) |

- **Displacement is the best proxy** among those tested, each alternative being
  calibrated separately and passed through the same power normalisation.
  Teacher&ndash;student divergence is no better than Uniform.
- **Calibration and token-level granularity matter most when prompts combine
  capabilities**: removing $\mu_k$ costs 1.28 points on MultiCap (0.31 on
  SingleCap); response-level weights, which keep each teacher's total weight per
  rollout but remove its variation across tokens, cost 0.92 (0.05 on SingleCap).

<a id="kp10-sensitivity-and-transfer"></a>
## KP10. Sensitivity to γ and transfer

**Sharpness $\gamma$** (Table 10; overall score, with $\mathbb{E}[\max_k w_{k,t}]$
in parentheses):

| | Uniform | $\gamma=3$ | $\gamma=5$ | $\gamma=7$ (default) | $\gamma=9$ |
|---|:-:|:-:|:-:|:-:|:-:|
| SingleCap | 27.95 (0.33) | 30.04 (0.66) | 30.00 (0.76) | 30.04 (0.83) | 30.29 (0.86) |
| MultiCap  | 27.65 (0.33) | 29.31 (0.56) | 29.74 (0.67) | **30.41** (0.74) | 29.76 (0.78) |

TrustMOPD beats Uniform at every $\gamma$. SingleCap is flat across $\gamma$;
MultiCap peaks at $\gamma=7$ &mdash; sharper allocation helps mixed-capability
training up to a point, not indefinitely.

**Transfer** (Table 11; overall score, gain over the matched Uniform run):

| Setting | SingleCap | MultiCap |
|---|:-:|:-:|
| Backbone &rarr; DeepSeek-R1-Distill-Qwen-7B with public RL teachers (AceMath-RL-Nemotron-7B, AceReason-Nemotron-7B, R1-Distill-Qwen-7B-VerIF) | 38.90 vs 37.50 (**+1.40**) | 38.68 vs 37.53 (**+1.15**) |
| Prompt source &rarr; DeepMath-103K / KodCode-V1 / Tülu 3 persona IF (same models) | 29.44 vs 27.22 (**+2.22**) | 29.62 vs 27.67 (**+1.95**) |

The advantage carries over to a different backbone and teacher pool, and to
independently sourced and decontaminated prompts.

<a id="kp11-cost-and-limitations"></a>
## KP11. Cost and limitations

**Cost** (8 &times; H20, Table 12): relative to Uniform, which already scores
all three teachers, TrustMOPD adds the reference forward pass and the weight
computation: **+7.3 % GPU-hours** (192 vs 179, five seeds including evaluation)
and **+5.8 % peak memory** (92.6 vs 87.5 GB/GPU). Calibration is a one-off
1.3 GPU-hours per prompt set, shared across seeds. **Inference cost is
unchanged**: only the distilled student is deployed.

**Limitations.** Results are on 3B and 7B backbones with math, code and
instruction-following specialists. MultiCap is constructed programmatically
and covers only part of how real requests blend capabilities. The utility
interpretation assumes optimal KL-regularised teachers. The method assumes the
teachers share a pre-RL reference; extending it to teachers of different origin
is future work.

---

# From the paper to the code

**Notation clash, read this first.** In the code, `K` / `TOP_K` is the
*candidate-set size* (the paper's $C=128$), and the teacher axis is `N` (the
paper's $K=3$). The per-teacher calibration constant $\mu_k$ is called `s_i` /
`scale` / `dnorm_scales` in the code and in the sections below.

| Paper | Code |
|---|---|
| $\pi_{\mathrm{ref}}$, the shared pre-RL reference | MixSFT; `TEACHER_REF_PATH` in `train_trustmopd.sh` (defaults to the student initialisation, as in the paper) |
| candidate set $A_t=\mathrm{Top}C(\pi_\theta(\cdot\mid s_t))$, $C=128$ | `TOP_K=128`; all models are scored on the **student's** top-K ids |
| displacement $\rho_{k,t}$ (Eq. 2) | `compute_delta_norm` in `training/verl/verl/workers/actor/mt_opd.py`: renormalise on the candidate axis &rarr; subtract the reference &rarr; centre &rarr; L2, in float32 |
| calibration $\mu_k$ (Eq. 3, Algorithm 1) | `calibrate_scales.sh` (student frozen, 8 steps) &rarr; `config/scales.json`; `DeltaScaleTracker` in `mt_opd.py`; passed to the trainer as `+mt_opd.dnorm_scales` |
| weights $w_{k,t}$ (Eq. 4), $\gamma=7$ | `build_power_weights` in `mt_opd.py`, computed as $\mathrm{softmax}_k(\gamma\log(\rho_{k,t}/\mu_k))$, which equals Eq. 4 but cannot overflow; `GAMMA=7`, `WEIGHTING=delta_norm_pow` |
| mixed log-target $\tilde q_{\mathrm{mix}}$ (Prop. 2) | `select_routed_teacher_logprobs` in `mt_opd.py`: $\sum_k w_{k,t}\log q_{k,t}$, then log-normalised over the candidate set |
| reverse-KL distillation on the candidate set | `dp_actor.py`: `rm_scores = -(log p_S - ℓ_mix) · softmax_K(log p_S)`; `core_algos.py` (`token_reward_direct`): advantage = `rm_scores · response_mask` &mdash; the OPD policy-gradient form inherited from Open-MOPD |
| stop-gradient on $w_{k,t}$ | all scores are computed from detached log-probs in `mt_opd.py` |
| proxy ablations (App. C.4, Eqs. 31&ndash;33) | `compute_proxy_signal` in `mt_opd.py`, `mt_opd.dnorm_proxy` &isin; {`displacement` (default), `confidence`, `negentropy`, `ts_kl`} |
| response-level ablation (Eq. 35) | `apply_response_level_weights` in `mt_opd.py`, `mt_opd.dnorm_response_level` |

The end-to-end data flow is shown in [§7](#the-weight-computation-end-to-end).

**Scope of this repository.** It reproduces the **TrustMOPD run on SingleCap at
$\gamma=7$** end to end: environment check, dataset regeneration, pinned model
download, calibration and training. The MultiCap generator is included, but
training on MultiCap needs its own calibration (`scales.json` is bound to the
dataset name and is checked). The ablation code paths listed above live in the
trainer but are not exposed by the entry point, which runs exactly one
configuration. The evaluation harness (AIME / LiveCodeBench / IFEval / IFBench)
is not part of this repository.

---

# Reproducing the SingleCap run

Multi-teacher on-policy distillation from three domain-specialist RL teachers
(math / code / instruction-following) back into the shared SFT checkpoint they
all started from, using per-token mixing weights that **read no domain label**:

$$w_{i,t} \propto \left(\frac{\lVert \log p_{T_i} - \log p_{\mathrm{ref}}\rVert_{i,t}}{s_i}\right)^{\gamma},\qquad \gamma = 7$$

The three teachers' log-probs are mixed **first**, and the OPD reward is
computed **once** on that mixture &mdash; it is not three rewards computed
separately and then averaged. The resulting token reward is used directly as
the advantage.

## 1. What you need

| | |
|---|---|
| GPUs | 8, with ≥ 90 GB each, on one machine (verified on 8 × H20, sm_90) |
| Driver / CUDA | CUDA ≥ 12.8 from the driver (verified: kernel driver 535.161.08 + `cuda-compat-12-9` ⇒ CUDA 12.9) |
| Dataset | **SingleCap** — 7458 rows, 116 steps at batch 64, every row a single capability (math 1540 / code 1870 / IF 4048). Rebuilt from the public [`BytedTsinghua-SIA/Open-MOPD-Data`](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data) by `prepare_singlecap.py` |
| Checkpoints | 4 × ~6.3 GB from the Hugging Face Hub, at the commits pinned in `config/assets.json`: [`BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT`](https://huggingface.co/BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-MixSFT), `…-RL-Math`, `…-RL-Code`, `…-RL-IF` (Apache-2.0) |
| Runtime | Python 3.12, torch 2.9.1+cu128, vLLM 0.11.2, flash-attn 2.8.3, transformers 4.57.1, Ray, FSDP1 |

`MixSFT` is used **twice**: as the student's initialisation *and* as the
reference `z_ref` that every teacher is measured against. The published `Final`
checkpoint is not needed — it is the result, not an input.

**Environment: see [`INSTALL.md`](INSTALL.md)**, and check any machine with

```bash
python3 check_env.py     # READY, or a numbered list of what is wrong
```

The trainer itself is vendored in `training/verl/` and put ahead of any
installed copy on `PYTHONPATH`, so verl is not installed — but its dependencies
(torch, vLLM, flash-attn, …) are, and their versions are load-bearing.

## 2. Run it

```bash
git clone https://github.com/sunjie279/TrustMOPD-.git && cd TrustMOPD-

# 0. the environment (INSTALL.md). Changes nothing.
python3 check_env.py

# 1. the dataset: generated from the public release with seed 42 (downloads
#    935 MB once, then checks the result against the training file's digest)
python3 prepare_singlecap.py --out /local/disk/SingleCap

# 2. the checkpoints (downloaded from Hugging Face at pinned commits, ~26 GB --
#    use a local disk) and the data/ + models/ links
DATA_SRC=/local/disk/SingleCap MODELS_DIR=/local/disk/models bash setup_links.sh
#    ... or, with copies you already have:  MODELS_SRC=/path/to/models

# 3. check the configuration. Takes no GPU, writes nothing.
bash train_trustmopd.sh --dry

# 4. a short run first: 20 steps, ~1h, saves one checkpoint
STEPS=20 bash train_trustmopd.sh

# 5. the real thing: 116 steps = one epoch, ~4.5h
nohup bash train_trustmopd.sh > logs/nohup.out 2>&1 &
```

Weights land in
`runs/trustmopd_singlecap/checkpoints/global_step_<N>/actor/huggingface/`,
ready to load directly. For reference, the paper reports an overall score of
30.04 ± 0.47 for this configuration (mean over 5 training seeds, final
checkpoint; see [KP7](#kp7-main-results)).

To stop a run completely: `bash stop_trustmopd.sh --kill`. It is only done when
it prints `CLEAN: no processes, all 8 cards free.`

### If `os.remove` has been replaced

`train_trustmopd.sh` refuses to start if something in the shell has installed a
Python import hook. Launch from a plain login shell; the hook is delivered
through `PYTHONPATH`, so this also works:

```bash
env -u PYTHONPATH bash train_trustmopd.sh
```

This is not a formality. Some interactive shells wrap `os.remove` in a
per-deletion helper process under a short timeout. The trainer's kernel
compilation deletes many cache files at model init, from eight workers at once,
which blows that timeout — and the only symptom is an opaque Ray
`ActorDiedError … exit code 1` about six minutes in.

## 3. The settings, and which of them are the objective

| | value | |
|---|---|---|
| weighting | `delta_norm_pow` | per-token, label-free |
| γ | 7 | **sharpness only** — `r → r^γ` is order-preserving, so it cannot change *which* teacher wins a token. Measured: the one-hot fraction goes 0.006 / 0.087 / 0.286 / 0.464 for γ = 1 / 3 / 5 / 7 while routing accuracy is bit-identical |
| K (the paper's C) | 128 | **Part of the objective.** The reward lives on the student's own top-K ids; tokens outside K get no gradient at all |
| response window | 8192 | **Part of the objective**, and part of `s_i`'s definition |
| prompt window | 4096 | over-length prompts are dropped, not truncated |
| steps | 116 | = 7458 / 64, exactly one epoch |
| batch | 64 global, mini 64, micro 4/GPU | mini == batch ⇒ strictly on-policy, which OPD requires |
| `s_i` (the paper's µ_k) | `[3.575282, 7.382895, 1.671933]` | from `config/scales.json`; measured by `calibrate_scales.sh` under this configuration (see §4) |
| `data.seed` | 1234 | pinned so sample order is not a second variable |
| validation | off | there is no held-out split; see §6 |

**A run at a different K or a different window is not comparable to this one.**
Both change what the objective is, not merely how well it is optimised.
`micro_bsz` is the opposite: it is pure gradient-accumulation granularity, so
changing it leaves the optimisation identical (it is 4 rather than 8 only
because the advantage tensor is `[micro_bsz, response_len, K]`, and at 8192 a
micro-batch of 8 dies with `Tried to allocate 26.46 GiB` inside
`loss.backward()`).

## 4. `s_i` is part of the configuration, not a free parameter

`config/scales.json` holds the calibration this repository trains with. `s_i` is
the per-teacher divisor (the paper's $\mu_k$, Eq. 3) and it enters the weights
directly, while the estimator's residual spread is 20–30 % (data sampling noise,
not estimator variance). So a fresh calibration gives a slightly **different
configuration**: do not recalibrate unless you also retrain.

**Relation to the paper.** Table 7 of the paper reports
µ = (3.640, 7.482, 1.722) for SingleCap. The shipped `scales.json`,
(3.575, 7.383, 1.672), is a re-measurement with this repository's exact
pipeline and is within 3 % of the reported values.

The student is **frozen** while the constants are accumulated (`actor.optim.lr`
is forced to 0 in calibration mode), so every calibration rollout comes from the
initial student and the divisors describe one fixed policy rather than a moving
one.

`calibrate_scales.sh` refuses to overwrite an existing file. Rerun it when you
change the dataset or the window, because `s_i` is
**not** a property of the teacher — it is a property of
(teacher × data distribution × response window):

- across domains, because a teacher's displacement is large on the prompts its
  own RL run specialised it for and small elsewhere
- across windows, because `s_i` is a mean over *response tokens* and the IF
  signal is front-loaded — `‖d_if‖` is largest in the first few hundred tokens,
  so a longer window admits more low-`‖d_if‖` tokens and pulls `s_if` down

`train_trustmopd.sh` therefore asserts both the dataset name and the window
recorded in `scales.json` and refuses to start on a mismatch — a copied
`scales.json` cannot go unnoticed.

```bash
bash calibrate_scales.sh --dry    # show the command
bash calibrate_scales.sh          # 8 steps, ~11 min
```

## 5. Is the run healthy?

Two signals, both read straight out of `logs/trustmopd_singlecap.train.log`:

| signal | healthy | why |
|---|---|---|
| `actor/entropy` | roughly flat | A steady **rise** is the OPD probability leak and it does not recover. It can appear *while* `pg_loss` and `rm_scores` still look to be improving. `train_trustmopd.sh` watches this and aborts after 3 consecutive samples above 2× the run's own early baseline. |
| `mt_opd/rm_scores_mean` | **negative**, always | It is `-(log p_S - log p_T)` weighted by the student's own probabilities, so it is negative whenever the teacher assigns lower probability than the student to the student's top tokens. A **positive** mean means a positive per-token reward is being summed over a variable-length sequence, which pays for writing longer and ends in degenerate repetition. |

```bash
grep -oE 'actor/entropy:[0-9.]+' logs/trustmopd_singlecap.train.log | tail -20
grep -oE 'mt_opd/rm_scores_mean:[-0-9.e+]+' logs/trustmopd_singlecap.train.log | tail -20
```

The allocation itself is logged too: `mt_opd/dnorm/weight_{math,code,if}`,
`mt_opd/dnorm/max_weight_mean` (the paper's $\mathbb{E}[\max_k w_{k,t}]$) and
`mt_opd/dnorm/eff_teachers` (exp of the weight entropy: 1 = a hard choice,
3 = uniform).

**Judge success by the artifact, never by the exit code.** verl exits non-zero
during DataLoader teardown even on a clean finish, and prints a
`destroy_process_group() was not called` warning that is harmless. The run is
complete when `…/global_step_116/actor/huggingface/*.safetensors` exists — note
that a `global_step_N` *directory* is not a checkpoint, since an interrupted
save leaves one holding a config and no weights.

## 6. Things that look wrong and are not

**`data.val_files` points at the training file, and validation is off.** There
is no held-out split by design: checkpoints are evaluated on separate
benchmarks after training. Upstream requires the path to exist, so it is pointed at the
training file *and* `val_before_train=0` / `test_freq=-1` are set. Those two
always travel together — validating on the training file would be worse than
not validating.

**`trustmopd_reward.py` returns NaN for everything.** It looks removable and is
not. With `reward_model.enable=True` the trainer calls the reward function every
step regardless of `rm_scores` being present, and with no custom function it
falls back to a dispatch table that *raises* on this dataset's code rows. Every
one of the 7458 rows has `reward_kind = "none"` — no rule verifier exists for
any of them — so NaN is the honest value, and NaN rather than 0.0 because 0.0 is
indistinguishable from "answered and was wrong". It never reaches the loss: the
advantage comes from `rm_scores`.

**`reward_model.model.input_tokenizer=null` is load-bearing.** It defaults to
the student's path, *not* `None`, which switches on a per-step re-templating
path: the student's response is decoded to text and re-tokenised with the
teacher's tokenizer. Both tokenizers are identical here, so the round trip is
pure loss — and the teacher ends up scoring a different token sequence than the
student sampled. Measured: 17.9 nats per-token KL against 0.023 offline on the
same two models, a 780× inflation that drove entropy 0.66 → 8.8 and turned the
output to word salad by step 25. It is also why changing K, batch or
micro-batch never helped: none of them touch the misalignment.

**A dirty run directory is refused.** verl's `resume_mode=auto` silently
continues from the highest checkpoint present. A leftover 3-step smoke run once
made a real run start at step 4 with a polluted init and step numbering
comparable to nothing. Continuing is therefore a deliberate act:
`RESUME_FROM=<step> bash train_trustmopd.sh`, which also verifies that all
per-rank optimiser state is present (a checkpoint can be *evaluatable* but not
*resumable*).

**GPU idleness is judged by memory, not utilisation.** A GPU-reservation helper
can pin utilisation at 100 % on all eight cards while they are in fact free, so
utilisation carries no information here.

## 7. Layout

```
README.md              this file: the paper's key points + how to reproduce
INSTALL.md             the environment: verified versions, CUDA/driver, steps
check_env.py           checks an environment against it; changes nothing
train_trustmopd.sh     the one entry point: config, preflight, watchdog, verdict
mt_opd_launcher.sh     builds the Hydra overrides, execs the trainer
calibrate_scales.sh    measures s_i = µ_k (see §4 before running it)
prepare_singlecap.py   generates SingleCap (seed 42) from the public Open-MOPD-Data release
prepare_multicap.py    generates MultiCap, the six-class set (§8). Not trained here
setup_links.sh         fetches the models (pinned HF commits), creates and
                       verifies data/ and models/
stop_trustmopd.sh      stops a run completely, and proves it
trustmopd_reward.py    the all-NaN reward hook (see §6)
config/scales.json     s_i, plus the dataset and window it was measured at
config/assets.json     pinned HF repositories + commits, and SingleCap's seed and digests
config/eval_blocklist.json  hashed eval problems, for decontamination (§8)
datagen/               what prepare_multicap.py drives; nothing here is used by
                       training
training/verl/         the trainer; TrustMOPD's weights are in
                       verl/workers/actor/mt_opd.py
scripts/local/         upstream launcher, unmodified
assets/                figures used in this README (from the paper)
data/  models/         symlinks, created by setup_links.sh
runs/  logs/           outputs
```

<a id="the-weight-computation-end-to-end"></a>
### The weight computation, end to end

```
teacher_logps[3] + ref_logp(MixSFT)
 → compute_delta_norm               mt_opd.py
     renormalise over K → subtract → centre over K → L2        ⇒ ρ [B,T,3]
 → build_power_weights              mt_opd.py
     softmax_k( γ · log(ρ / s) )                               ⇒ w [B,T,3]
 → select_routed_teacher_logprobs   mt_opd.py
     (w * stacked).sum(dim=0)                                  ⇒ ℓ_mix
 → ray_trainer.py     batch["teacher_on_student_log_probs"] = ℓ_mix
 → dp_actor.py        rm_scores = -(log p_S - ℓ_mix) · softmax_K(log p_S)
 → core_algos.py      advantage = rm_scores · response_mask   (token_reward_direct)
 → pg_loss
```

### Provenance

Every configuration value this repository sets is listed in §3, and the ones that
matter are asserted against the trainer's real command line before a run starts
(`--dry`). Print the full set and read it yourself:

```bash
bash train_trustmopd.sh --dry          # the assertions
bash train_trustmopd.sh --print-cmd    # one override per line, on stdout
```

Two overrides are not hyperparameters at all — they cannot change what is
computed:

- `++actor_rollout_ref.nccl_timeout=1800` raises an NCCL collective timeout from
  the 600 s default. A timeout bounds how long a rank waits and cannot change
  what is computed. (`nccl_timeout` is a *config key*; the environment variable
  `NCCL_TIMEOUT_SEC` has no effect here, so it is not a substitute.)
- `hydra.run.dir` keeps the resolved-config dump with the run instead of inside
  the trainer's source tree.

## 8. The datasets, and how to regenerate them

Neither dataset is redistributed. Both are generated from the public
[`BytedTsinghua-SIA/Open-MOPD-Data`](https://huggingface.co/datasets/BytedTsinghua-SIA/Open-MOPD-Data)
`rl_prompt_mix` prompt pool (86931 prompts), at the commit pinned in
`config/assets.json`, by a script and a fixed seed:

```bash
python3 prepare_singlecap.py --out /local/disk/SingleCap   # what this repository trains
python3 prepare_multicap.py  --out /local/disk/MultiCap    # provided, not trained here
```

| | SingleCap | MultiCap |
|---|---|---|
| Rows | 7458 = 116 steps × batch 64 | 7458 = 116 steps × batch 64 |
| Classes | 3, one capability per row — math 1540 / code 1870 / IF 4048 | 6 — math 256 / code 256 / IF 1579 / math+IF 2131 / code+IF 2980 / math+code 256 |
| Seed | 42 | 20260831 (stage 1), 20260914 (stage 2) |
| Built by | one pass: length filter → deduplicate → stratified sample → shuffle | two stages, one command (see below) |

Both scripts **refuse to write** a result that does not match the dataset this
repository is built around — SingleCap on a content digest and the Arrow schema,
MultiCap on the six class counts. A mismatch means a library computes something differently, so
the most likely cause is a version drift from
[`INSTALL.md`](INSTALL.md): **numpy** decides the sampling, and **transformers**
plus MixSFT's chat template decide which prompts pass the 4096-token filter.
`--no-verify` overrides the refusal; the data is then not this dataset.

**Why MultiCap takes two stages.** Stage 1 builds a three-class set
(math+IF / code+IF / IF) at the pool's own capability shares. Stage 2 builds the
six-class set, reusing stage 1's problems where it can (6498 of 7458 rows) and
drawing 960 further pure-IF rows from the pool. Stage 2 needs stage 1's problem
selection as an input — that is what makes the two sets differ in how rows are
*arranged* rather than in which problems they use. `prepare_multicap.py` runs
both, writes the intermediate to a temporary directory and deletes it, so only
MultiCap remains (`--keep-intermediate` keeps it).

**Decontamination.** Problems appearing in any of thirteen evaluation sets are
removed from the pool before selection. The benchmarks are not shipped:
`config/eval_blocklist.json` carries a one-way hash of each normalised problem
statement. The filter's only operation is an exact lookup of that normalised
text, so hashing both sides leaves its decision bit-for-bit identical while
redistributing none of the benchmarks' content — and seven of the thirteen are
not in the public Open-MOPD release, so the file-reading version could not have
run anywhere else.

The IF constraints on MultiCap's combined rows are **synthesised** with the
official checker registry vendored at
`datagen/third_party/verifiable-instructions`, not copied from anywhere. It
needs `nltk` (with the `punkt` corpus) and `langdetect`; see
[`INSTALL.md`](INSTALL.md) §5.

MultiCap's `data_source` values keep the `multicap_*` prefix the published file
uses, so a regenerated copy is byte-identical to it rather than merely
equivalent.

---

# Citation

If you find TrustMOPD useful, please cite:

```bibtex
@article{sun2026distill,
  title   = {Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation},
  author  = {Sun, Jie and Zheng, Mao and Song, Mingyang and Liu, Zeyuan and Li, Gengsheng and
             Jiang, Houcheng and Cheng, Yilin and Feng, Bichuan and Cai, Yuchen and
             Fang, Junfeng and Wang, Xiang},
  journal = {arXiv preprint arXiv:2609.23697},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.23697}
}
```

# Acknowledgements

This code builds on the [Open-MOPD](https://huggingface.co/BytedTsinghua-SIA)
release (checkpoints, prompt pool and MOPD training code) and on
[verl](https://github.com/volcengine/verl). MultiCap's instruction-following
constraints are synthesised with
[verifiable-instructions](https://github.com/abukharin-nv/verifiable-instructions),
derived from AllenAI's open-instruct. The default models are based on
[SmolLM3](https://huggingface.co/blog/smollm3). We thank the authors of all of
these projects.

# License

The vendored trainer under `training/verl/` keeps verl's Apache-2.0 license
(`training/verl/LICENSE`), and the code under `datagen/third_party/` keeps the
license of its upstream project. The Open-MOPD SmolLM3-3B checkpoints are
released under Apache-2.0; datasets and checkpoints used in the transfer
experiments carry their own licenses (see Appendix B of the paper).
