#!/usr/bin/env bash
# =============================================================================
#  mt_opd_launcher.sh -- assemble the Hydra overrides, then exec the trainer
# =============================================================================
#
# This is the middle layer. `train_trustmopd.sh` decides WHAT to run and
# verifies it; this file turns that decision into a command line;
# `scripts/local/mt_opd.sh` (upstream, unmodified) adds the arguments that
# define multi-teacher OPD itself and execs `verl.trainer.main_ppo`.
#
# NOT meant to be called by hand -- it inherits its whole configuration from the
# caller and refuses to guess. Run `train_trustmopd.sh` instead.
#
# Without `--run` the chain PRINTS the command and does not execute it. That is
# what the preflight consumes, so the preflight asserts on the trainer's OWN
# command line rather than on a second derivation of it.
#
# 🔴 THE OVERRIDE SET BELOW *IS* THE EXPERIMENT.
# Every entry is either required for the method to be what it is, or required
# for the run to fit in memory; each one carries the reason it is there. Change
# anything here and you are running a different configuration than the one this
# directory documents.
# =============================================================================
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------
#  everything this file requires from the caller
# ---------------------------------------------------------------------------
# `:?` rather than a default on every one of these: a default here would be a
# second, silent definition of the experiment competing with the caller's, and
# that is precisely the class of bug this repository is built to avoid.
: "${MODEL_PATH:?must be set by train_trustmopd.sh}"
: "${TRAIN_FILE:?must be set by train_trustmopd.sh}"
: "${VAL_FILE:?must be set by train_trustmopd.sh}"
: "${TEACHER_MODEL_PATHS:?must be set by train_trustmopd.sh}"
: "${TEACHER_REF_PATH:?must be set by train_trustmopd.sh}"
: "${WEIGHTING:?must be set by train_trustmopd.sh}"
: "${GAMMA:?must be set by train_trustmopd.sh}"
: "${DATA_SEED:?must be set by train_trustmopd.sh}"

# CALIBRATE=1 is the ONLY supported way to measure s_i, and the two modes are
# mutually exclusive by construction below.
#
# 🔴 Why they cannot both be on: the trainer passes dnorm_scales to the scale
# tracker as its `initial` value, which FREEZES the tracker at step 0. So a run
# given scales measures nothing and would write back the very numbers it was
# handed. The trainer says so itself where it rejects the analogous combination:
# "supplied scales freeze the tracker at step 0, so nothing would ever be
# measured and the run would write out the values it was given."
CALIBRATE="${CALIBRATE:-0}"

# 🔴 Calibration must not train the student. The constants are defined as an
# expectation over rollouts from the INITIAL student, so if the student were
# updated while they were being accumulated, only the first batch would come
# from the model the definition names, and the measured value would drift with
# the very training it is supposed to precede.
#
# lr = 0 is how the run is frozen: AdamW scales BOTH its step and its decoupled
# weight decay by the learning rate, so at zero no parameter moves, while the
# rollout / teacher-scoring path is otherwise byte-for-byte the training path.
# That matters more than saving the backward pass: the constants have to be
# measured under the same window, candidate set and micro-batch the run uses.
if [[ "$CALIBRATE" == 1 ]]; then
    ACTOR_LR=0.0
else
    ACTOR_LR=1e-6
fi

if [[ "$CALIBRATE" == 1 ]]; then
    if [[ -n "${DNORM_SCALES_CSV:-}" ]]; then
        echo "[launcher] FATAL: CALIBRATE=1 and DNORM_SCALES_CSV are mutually" >&2
        echo "  exclusive. Supplied scales freeze the tracker at step 0, so the" >&2
        echo "  calibration would measure nothing and write back its own input." >&2
        exit 1
    fi
else
    : "${DNORM_SCALES_CSV:?must be set by train_trustmopd.sh (or use CALIBRATE=1)}"
fi
: "${TOP_K:?must be set by train_trustmopd.sh}"
: "${STEPS:?must be set by train_trustmopd.sh}"
: "${SAVE_FREQ:?must be set by train_trustmopd.sh}"
: "${MAX_PROMPT_LENGTH:?must be set by train_trustmopd.sh}"
: "${MAX_RESPONSE_LENGTH:?must be set by train_trustmopd.sh}"
: "${MICRO_BSZ:?must be set by train_trustmopd.sh}"
: "${MINI_BSZ:?must be set by train_trustmopd.sh}"
: "${N_RESPONSES:?must be set by train_trustmopd.sh}"
: "${GPUS:?must be set by train_trustmopd.sh}"
# These are read by the UPSTREAM launcher, not by this file, and every one of
# them has a default there that is wrong for this experiment and would apply
# SILENTLY: TRAIN_BATCH_SIZE would become 1, MAX_PROMPT_LENGTH 1024,
# MAX_RESPONSE_LENGTH 2048, OUTPUT_DIR a generic `runs/local/mt_opd`, and the
# project and experiment names generic placeholders. Required here so the
# failure is a one-line message instead of a run that trains the wrong shape
# into the wrong directory.
: "${TRAIN_BATCH_SIZE:?must be set by train_trustmopd.sh}"
: "${TOTAL_EPOCHS:?must be set by train_trustmopd.sh}"
: "${NODES:?must be set by train_trustmopd.sh}"
: "${OUTPUT_DIR:?must be set by train_trustmopd.sh}"
: "${PROJECT_NAME:?must be set by train_trustmopd.sh}"
: "${EXPERIMENT_NAME:?must be set by train_trustmopd.sh}"

# Order must match TEACHER_MODEL_PATHS: `teacher_domains` indexes the teacher
# list and `dnorm_scales` is a list PARALLEL to it, so a different order
# silently divides the wrong teacher by the wrong constant.
export TEACHER_DOMAINS="${TEACHER_DOMAINS:-math,code,if}"

# --- knobs that are memory/speed only, never the objective ------------------
# FORWARD_PREFETCH overlaps the NEXT layer's all-gather with the CURRENT layer's
# compute, for the frozen teachers. FSDP wraps per transformer layer, so each
# teacher forward issues one collective per layer to rebuild that layer from all
# 8 GPUs; without prefetch the GPUs sit idle waiting on those collectives.
#
# The three teachers stay `param_offload=True`, as upstream mt_opd.sh sets them.
# FULL_SHARD keeps only 1/8 of each model per GPU, so the host<->device traffic
# is ~0.77GB per model per step -- small next to the collective wait.
FORWARD_PREFETCH="${FORWARD_PREFETCH:-True}"
RM_MICRO_BSZ="${RM_MICRO_BSZ:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.5}"
# `nccl_timeout` is a CONFIG KEY, not an environment variable -- exporting
# NCCL_TIMEOUT_SEC does nothing here, so setting it in the environment is not a
# substitute for this line. It raises the collective timeout from the 600s
# default, so a rank that is slow to reach a collective does not abort the run.
# A timeout bounds how long a rank waits; it cannot change what is computed.
NCCL_TIMEOUT="${NCCL_TIMEOUT:-1800}"

# --- vLLM attention backend -------------------------------------------------
# SmolLM3 has no SGLang implementation, so rollout must be vLLM, and vLLM runs
# on the Triton backend: an xformers build that does not match the installed
# torch asserts during KV-cache init.
#
# FORCE-ASSIGNED, not `${VLLM_ATTENTION_BACKEND:-TRITON_ATTN}`: if the
# environment already exports VLLM_ATTENTION_BACKEND, a `:-` default would
# never fire. Set ATTN_BACKEND to override on purpose.
export VLLM_ATTENTION_BACKEND="${ATTN_BACKEND:-TRITON_ATTN}"

# --- Ray: never inherit a dead cluster's address ----------------------------
# main_ppo calls ray.init() with NO address, so Ray falls back to whatever
# /tmp/ray/ray_current_cluster names -- and that file outlives the cluster it
# names, so a stale one makes the trainer retry a dead GCS until it raises
# ConnectionError. "local" is Ray's documented sentinel for "always start a
# fresh local cluster".
#
# Force-assigned for the same reason as the backend: a `${VAR:-local}` would be
# defeated by an inherited RAY_ADDRESS, which is precisely the broken state.
export RAY_ADDRESS="${RAY_ADDRESS_OVERRIDE:-local}"

# ===========================================================================
#  the overrides
# ===========================================================================
EXTRA=(
    # --- the weighting -------------------------------------------------------
    # TrustMOPD: per-token, LABEL-FREE weights
    #     w_{i,t} ∝ ( ||log p_T_i - log p_ref||_{i,t} / s_i )^gamma
    # realised as compute_delta_norm -> build_power_weights ->
    # select_routed_teacher_logprobs. Note the order: the three teachers'
    # log-probs are MIXED FIRST and the OPD reward is computed ONCE on that
    # mixture. It is NOT three rewards computed separately and then averaged.
    --extra "+mt_opd.domain_weighting=${WEIGHTING}"
    # gamma controls SHARPNESS, not routing: r -> r^gamma is order-preserving, so it
    # cannot change which teacher wins at a token, only how close the weights are
    # to one-hot.
    --extra "+mt_opd.dnorm_gamma=${GAMMA}"
    # Pinned: a different sample ORDER is a second uncontrolled variable,
    # independent of s_i. It matters in BOTH modes -- during calibration because
    # the measured s_i depends on which rows were seen, and during training
    # because the run must be reproducible.
    --extra "data.seed=${DATA_SEED}"
)

if [[ "$CALIBRATE" == 1 ]]; then
    # Let the tracker accumulate over exactly these steps and then freeze. The
    # frozen value appears in the metrics as mt_opd/dnorm/scale_<name>, which is
    # what calibrate_scales.sh scrapes.
    EXTRA+=(--extra "+mt_opd.dnorm_warmup_steps=${STEPS}")
else
    # Calibrated ONCE, offline, and shared -- deliberately NOT measured per run.
    # `data.shuffle` is on and `data.seed` defaults to null, so without a pinned
    # seed different machines see different data orders and would each freeze a
    # different s_i. Passing frozen values also removes the warmup window, so
    # every step trains with the same s_i.
    EXTRA+=(--extra "+mt_opd.dnorm_scales=[${DNORM_SCALES_CSV}]")
fi

EXTRA+=(

    # --- z_ref: the model every teacher is measured against -------------------
    # ||teacher_i - ref|| means "how far RL moved this teacher" ONLY because all
    # three teachers started from this exact checkpoint -- which is also the
    # student's initialisation. A different ref silently turns the quantity into
    # something else, so the caller asserts this path names a MixSFT checkpoint.
    --extra "+teacher_ref_reward_model.model.path=${TEACHER_REF_PATH}"
    # Same trap as reward_model.model.input_tokenizer below, and it matters here
    # too: z_ref must be scored on the student's own sampled ids, or
    # teacher_i - ref is a difference between two different candidate sets.
    --extra "+teacher_ref_reward_model.model.input_tokenizer=null"
    --extra "+teacher_ref_reward_model.model.use_remove_padding=True"
    --extra "+teacher_ref_reward_model.model.fsdp_config.forward_prefetch=${FORWARD_PREFETCH}"
    --extra "+teacher_ref_reward_model.micro_batch_size_per_gpu=${RM_MICRO_BSZ}"

    # --- K: the SUPPORT SET of the reward, not a memory knob ------------------
    # The reward is -(log p_S - log p_T) * softmax(log p_S) over the student's
    # OWN top-K ids, so tokens outside K receive no gradient at all. rm_scores is
    # systematically negative (the teacher assigns LOWER probability than the
    # student to the student's own top tokens), so the update pushes those tokens
    # down and the displaced probability mass can only flow OUTSIDE K -- which is
    # why too small a K makes entropy climb.
    # NEVER shrink this to save memory; reduce micro_batch instead. A run at a
    # different K is not comparable to this one, because K changes the objective.
    --extra "+actor_rollout_ref.rollout.log_prob_top_k=${TOP_K}"

    # --- the window ----------------------------------------------------------
    # Serving-side batch cap only: it bounds tokens per prefill step, not what
    # the model sees and not the objective. vLLM REFUSES TO START when
    # max_num_batched_tokens < max_model_len with chunked prefill on, and the
    # shipped default (8192) is below this run's max_model_len (12288).
    --extra "actor_rollout_ref.rollout.max_num_batched_tokens=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))"
    # Prompts longer than the window are DROPPED, not truncated: a truncated
    # prompt loses its trailing constraint block, which is the very thing the
    # teacher is being asked to demonstrate. `truncation=error` makes any
    # remaining over-length case loud instead of silent. (Upstream sets both as
    # well; repeating them is harmless and keeps the intent local.)
    --extra "data.filter_overlong_prompts=True"
    --extra "data.truncation=error"
    # 🔴 REQUIRED, and it looks optional. The teacher scorer re-applies the chat
    # template to score the student's response under the teacher's own
    # formatting, so it needs the original MESSAGE LIST, not just the tokenised
    # prompt. Without this the dataset never emits it and scoring dies on
    # `KeyError: 'raw_prompt'`.
    --extra "data.return_raw_chat=True"

    # --- batch shapes --------------------------------------------------------
    # verl's validate_config requires an explicit micro-batch size for every
    # module that runs a forward pass, and all of them default to null in the
    # shipped yaml, so the trainer cannot start without these three.
    #
    # NOTE THE UNITS: ppo_mini_batch_size is GLOBAL, micro_batch_size_per_gpu is
    # PER GPU. verl normalises the former as mini * rollout.n / n_gpus and then
    # asserts the result is divisible by the latter.
    --extra "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BSZ}"
    --extra "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MICRO_BSZ}"
    --extra "reward_model.micro_batch_size_per_gpu=${MICRO_BSZ}"
    # mini == train_batch_size means one mini-batch per step, i.e. strictly
    # on-policy -- which is what OPD requires: the reward is the teacher/student
    # gap on the student's OWN samples, so a stale mini-batch would score tokens
    # the current policy would no longer emit.
    --extra "actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BSZ}"
    # The three teachers already run with use_remove_padding=True upstream; the
    # actor defaults to False, which left the student as the only model paying
    # for padding (measured: ~46% of its activations and logits were padding).
    # Turning it on is what makes room for the micro-batch, and it makes the
    # student and teacher paths symmetric.
    --extra "actor_rollout_ref.model.use_remove_padding=True"

    # --- optimisation and sampling -------------------------------------------
    # 🔴 Three of these five are NOT the upstream default, so without these
    # lines the run would silently train a different configuration than the
    # documented one -- which is precisely the failure this block exists to
    # prevent. All five are pinned rather than inherited, so that an upstream
    # default changing cannot move them.
    #
    #   temperature       1.0. This is also the temperature at which the
    #                     student's log-probs are recomputed for the loss, so
    #                     the sampled and the scored distribution stay the same
    #                     one. It equals the upstream default; pinned because
    #                     s_i is measured from rollouts, so changing it changes
    #                     the calibration and not just the sampling.
    #   weight_decay      0.0 (upstream: 0.01).
    #   warmup ratio      0.03. Combined with lr_scheduler_type=constant (the
    #                     upstream default) this is "constant after linear
    #                     warmup": get_constant_schedule_with_warmup. At 116
    #                     steps it is 3 warmup steps.
    #   loss_agg_mode     "mean of per-response token means", i.e. average the
    #                     token losses WITHIN each response, then average those
    #                     across the batch (upstream token-mean averages over
    #                     every token in the batch instead, which weights long
    #                     responses more heavily).
    #   lr                1e-6, which happens to equal the upstream default;
    #                     pinned because it is a headline hyperparameter. Forced
    #                     to 0 in calibration mode -- see ACTOR_LR above.
    --extra "actor_rollout_ref.rollout.temperature=1.0"
    --extra "actor_rollout_ref.actor.optim.weight_decay=0.0"
    --extra "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03"
    --extra "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean"
    --extra "actor_rollout_ref.actor.optim.lr=${ACTOR_LR}"

    # --- 🔴 teacher 0 must score the student's own token ids ----------------
    # reward_model.model.input_tokenizer defaults to
    # ${actor_rollout_ref.model.path} -- NOT None -- and the worker sets
    # _do_switch_chat_template=True whenever it is not None. That then runs every
    # step: the student's response is DECODED to text and RE-TOKENIZED with the
    # teacher's tokenizer. Here both tokenizers are the identical one, so the
    # round-trip is pure loss -- token boundaries need not survive it, and the
    # teacher ends up scoring a DIFFERENT token sequence than the student
    # sampled, which inflates the reward and drives entropy up.
    #
    # null is the semantically correct value anyway: OPD scores the teacher on
    # the student's own sampled ids, so no re-templating should ever happen.
    # Upstream sets it for the EXTRA teachers but not for the first one, which
    # goes through the plain reward_model section -- hence this line.
    --extra "reward_model.model.input_tokenizer=null"

    # --- the reward hook -----------------------------------------------------
    # All-NaN by construction, and it does NOT feed the loss (the advantage comes
    # from rm_scores). It still cannot be omitted: with reward_model.enable=True
    # the trainer calls it EVERY step, and with no custom function it falls back
    # to a dispatch table that raises on this dataset's code rows. The full
    # argument, with the code path, is in trustmopd_reward.py's docstring.
    --extra "custom_reward_function.path=${ROOT}/trustmopd_reward.py"
    --extra "custom_reward_function.name=reward_func"

    # --- checkpoints ---------------------------------------------------------
    # `hf_model` writes an eval-ready HF directory next to the FSDP shards, so
    # anything downstream can point straight at it. Without it a checkpoint is
    # shards that need a separate merge step first -- an extra failure point
    # between "training finished" and "weights exist".
    --extra "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]"
    --extra "trainer.total_training_steps=${STEPS}"
    --extra "trainer.save_freq=${SAVE_FREQ}"

    # --- no validation, stated explicitly ------------------------------------
    # There is no held-out split (see VAL_FILE in train_trustmopd.sh), so
    # validating would mean evaluating on the training file. Checkpoints are
    # evaluated on separate benchmarks after training instead.
    --extra "trainer.val_before_train=0"
    --extra "trainer.test_freq=-1"

    # See NCCL_TIMEOUT above. Survival only; cannot change the objective.
    --extra "++actor_rollout_ref.nccl_timeout=${NCCL_TIMEOUT}"

    # Keep Hydra's own run directory with the run.
    #
    # Upstream chdir's into training/ before launching, so Hydra's default
    # `outputs/<date>/<time>/` lands INSIDE the trainer's source tree. That
    # directory holds a .hydra/ dump of the fully resolved config -- useful, but
    # it is a run ARTIFACT, and leaving artifacts among the sources means the
    # source tree accumulates absolute paths in files that look like code. Putting
    # it under the run directory also means the resolved config is archived next
    # to the checkpoints it produced, which is where anyone auditing the run
    # would look for it.
    --extra "hydra.run.dir=${OUTPUT_DIR}/hydra"

    # --- the attention backend must reach the Ray WORKERS --------------------
    # The vLLM engine runs inside a Ray worker and the runtime env only forwards
    # a hard-coded allowlist, so exporting the variable in this shell alone
    # leaves the worker on the broken backend, where it asserts during KV-cache
    # init.
    --extra "+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND}"

    # vLLM's share of each GPU, at the shipped default. Kept as an explicit knob
    # because the teachers' residency and this number compete for the same
    # memory.
    --extra "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}"
)

# `++` not `+`: Hydra REJECTS `+` on a key that already exists, and upstream
# already sets the extra teachers' fsdp_config. Teacher 0 goes through the plain
# reward_model section, so it is named separately below.
_n_teachers=$(awk -F, '{print NF}' <<< "$TEACHER_DOMAINS")
for (( _i=1; _i<_n_teachers; _i++ )); do
    EXTRA+=(--extra "++mt_reward_model_${_i}.model.fsdp_config.forward_prefetch=${FORWARD_PREFETCH}")
done
EXTRA+=(--extra "reward_model.model.fsdp_config.forward_prefetch=${FORWARD_PREFETCH}")

# ---------------------------------------------------------------------------
#  replicate verl's own worker-side batch assertions
# ---------------------------------------------------------------------------
# These live inside a Ray actor's __init__: validate_config passes, Hydra
# composes, all eight workers spin up, and only THEN does one of them die. That
# path costs about four minutes to learn about an arithmetic mistake.
_norm=$(( MINI_BSZ * N_RESPONSES / GPUS ))
if (( _norm < 1 )); then
    echo "[launcher] ppo_mini_batch_size=${MINI_BSZ} x rollout.n=${N_RESPONSES} / GPUS=${GPUS}" >&2
    echo "           normalises to ${_norm} (< 1). ppo_mini_batch_size is GLOBAL;" >&2
    echo "           it must be at least GPUS/rollout.n = $(( GPUS / N_RESPONSES ))." >&2
    exit 1
fi
if (( _norm % MICRO_BSZ != 0 )); then
    echo "[launcher] normalized ppo_mini_batch_size ${_norm}" \
         "(= ${MINI_BSZ} x ${N_RESPONSES} / ${GPUS})" >&2
    echo "           is not divisible by micro_batch_size_per_gpu ${MICRO_BSZ}." >&2
    echo "           ppo_mini_batch_size is GLOBAL, micro_batch_size_per_gpu is PER GPU." >&2
    echo "           For ${MICRO_BSZ} sequences per GPU set MINI_BSZ=$(( MICRO_BSZ * GPUS / N_RESPONSES ))." >&2
    exit 1
fi

for f in "$MODEL_PATH" "$TRAIN_FILE" "$VAL_FILE" "$TEACHER_REF_PATH"; do
    [[ -e "$f" ]] || { echo "[launcher] missing: $f" >&2; exit 1; }
done

if [[ "$CALIBRATE" == 1 ]]; then
    echo "[launcher] CALIBRATION MODE: measuring s_i over ${STEPS} steps (tracker then freezes)"
    echo "[launcher]   student frozen: actor lr = ${ACTOR_LR}"
else
    echo "[launcher] weighting=${WEIGHTING}  gamma=${GAMMA}  s_i=[${DNORM_SCALES_CSV}]"
fi
echo "[launcher] student=$(basename "$MODEL_PATH")  teachers=${TEACHER_DOMAINS}  z_ref=$(basename "$TEACHER_REF_PATH")"
echo "[launcher] window=${MAX_PROMPT_LENGTH}+${MAX_RESPONSE_LENGTH}  K=${TOP_K}  micro_bsz=${MICRO_BSZ}  steps=${STEPS}"
echo "[launcher] teachers param_offload=True (upstream)  forward_prefetch=${FORWARD_PREFETCH}  vllm_gpu_mem=${GPU_MEM_UTIL}"
echo

# Upstream, unmodified. It adds algorithm.adv_estimator=token_reward_direct,
# +actor_rollout_ref.rollout.reward_mode=mt_opd, +mt_opd.teacher_domains,
# +mt_opd.n_additional_teachers and the per-teacher reward-model sections, then
# execs verl.trainer.main_ppo. It also prepends training/verl to PYTHONPATH,
# which is how the vendored trainer takes precedence over any installed verl.
exec bash "$ROOT/scripts/local/mt_opd.sh" "${EXTRA[@]}" "$@"
