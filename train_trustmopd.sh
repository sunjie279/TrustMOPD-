#!/usr/bin/env bash
# =============================================================================
#  train_trustmopd.sh -- the ONE entry point. TrustMOPD, SingleCap, gamma = 7.
# =============================================================================
#
#   bash train_trustmopd.sh --dry        # preflight only; takes no GPU
#   STEPS=20 bash train_trustmopd.sh     # short run, ~1h, saves one checkpoint
#   bash train_trustmopd.sh              # the full 116 steps, ~4.5h
#
# WHAT THIS RUNS
#   Multi-teacher on-policy distillation from three domain-specialist RL
#   teachers (math / code / instruction-following) into the shared SFT
#   checkpoint they all started from, with TrustMOPD's per-token, LABEL-FREE
#   mixing weights:
#
#       w_{i,t} ∝ ( ||log p_{T_i} - log p_ref||_{i,t} / s_i )^gamma,   gamma = 7
#
#   The three teachers' log-probs are mixed FIRST and the OPD reward is computed
#   ONCE on that mixture; the token reward is used directly as the advantage.
#   No domain label is read at any point.
#
#   Data: single-domain rows (math 1540 / code 1870 / pure IF 4048), 7458 rows,
#   116 steps at batch 64, response window 8192, reward support K = 128.
#
# WHY EVERY CONSTANT IS WRITTEN OUT HERE RATHER THAN LAYERED
#   Every value is assigned once, in one place, so no sourced file can override
#   it. The command-line assertions in the preflight additionally guard that
#   Hydra's `+` / `++` prefixes were
#   chosen correctly, that z_ref is the shared pre-RL base, and that no
#   domain_choices leaked in.
#
# 🔴 EXPORTING A VARIABLE IS NOT EVIDENCE THAT IT ARRIVED.
#   That is why the preflight runs the launcher chain WITHOUT `--run` -- which
#   makes it print the command instead of executing it -- and greps the real
#   thing, rather than re-deriving what the command "should" be.
# =============================================================================
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ===========================================================================
#  the configuration -- one place, no layering
# ===========================================================================
ARM_TAG="trustmopd_singlecap"

# --- the method ------------------------------------------------------------
export WEIGHTING=delta_norm_pow   # TrustMOPD's per-token, label-free weights
export GAMMA=7                    # the weighting exponent
export TOP_K=128                  # reward support set; changing it changes the objective
export DATA_SEED=1234             # pinned: sample ORDER must not be a second variable

# --- the window ------------------------------------------------------------
# 8192 is not a default, it is part of the experiment's definition: it decides
# how much of each answer is supervised. s_i is calibrated at this window and
# the calibration is asserted against it below.
export MAX_PROMPT_LENGTH=4096
export MAX_RESPONSE_LENGTH=8192

# --- batch shapes ----------------------------------------------------------
# MINI_BSZ is GLOBAL and defines the optimiser step. MICRO_BSZ is PER GPU and is
# pure gradient-accumulation granularity, so changing it leaves the optimisation
# identical.
#
# MICRO_BSZ=4, not 8: the OPD advantage tensor is
# [micro_bsz, response_len, top_k], so doubling the window doubles it. At 8192
# with micro_bsz 8 this dies with `Tried to allocate 26.46 GiB` inside
# loss.backward().
export TRAIN_BATCH_SIZE=64
export MINI_BSZ=64                # == train_batch_size -> strictly on-policy
export MICRO_BSZ=4
export N_RESPONSES=1
export GPUS=8
export NODES=1
export TOTAL_EPOCHS=1

# --- steps and checkpoints -------------------------------------------------
# The full experiment is 116 steps = 7458 rows / batch 64, i.e. exactly one
# epoch. Asserted against the dataset's manifest below rather than trusted: rows
# silently dropped by a length filter would shorten the epoch without an error.
#
# A number LARGER than one epoch is unreachable: the loop runs out of data,
# `is_last_step` never becomes true, the final save never fires, and the run
# looks like a hang.
WANT_STEPS=116
export STEPS="${STEPS:-$WANT_STEPS}"
export SAVE_FREQ="${SAVE_FREQ:-20}"

# --- entropy watchdog ------------------------------------------------------
# actor/entropy is the reliable health signal on this objective: a steady RISE
# can appear while pg_loss and rm_scores still look to be improving.
# The baseline is this run's OWN first samples, so it does not depend on a
# constant that may not transfer.
ENTROPY_FACTOR="${ENTROPY_FACTOR:-2.0}"
ENTROPY_PATIENCE="${ENTROPY_PATIENCE:-3}"

# --- paths, all derived from this file's own location ----------------------
DATA_DIR="$ROOT/data"
MODELS_DIR="$ROOT/models"
SCALES_JSON="${SCALES_JSON:-$ROOT/config/scales.json}"
# The dataset this repository is built for. Its identity is the `name` field of
# the dataset's own manifest.json (asserted below), and config/scales.json must
# declare the same name -- never a directory name, so nothing depends on where
# the data happens to live.
WANT_DATASET="SingleCap"

_MP="Open-MOPD-SmolLM3-3B"
# Student init = the SFT checkpoint, NOT one of the RL teachers.
export MODEL_PATH="$MODELS_DIR/$_MP-MixSFT"
# Order is parallel to TEACHER_DOMAINS and to the scales list. Do not reorder
# one without the others.
export TEACHER_MODEL_PATHS="$MODELS_DIR/$_MP-RL-Math,$MODELS_DIR/$_MP-RL-Code,$MODELS_DIR/$_MP-RL-IF"
export TEACHER_DOMAINS="math,code,if"
# 🔴 z_ref must be the SAME MixSFT that is the student's init and every
# teacher's pre-RL base. ||teacher_i - ref|| means "how far RL moved this
# teacher" only because all three started from this exact checkpoint.
export TEACHER_REF_PATH="${TEACHER_REF_PATH:-$MODEL_PATH}"

export TRAIN_FILE="$DATA_DIR/train.parquet"
# No held-out split by design: checkpoints are evaluated on separate benchmarks
# after training. Pointing val at the training file while validation is DISABLED is
# deliberate -- upstream checks the path exists. Calling the training file
# "validation" and actually validating on it would be worse than having none, so
# these two always travel together.
export VAL_FILE="$DATA_DIR/train.parquet"

OUT_DIR="$ROOT/runs/$ARM_TAG"
export OUTPUT_DIR="$OUT_DIR"
export PROJECT_NAME="TrustMOPD"
export EXPERIMENT_NAME="trustmopd-singlecap-k${TOP_K}"

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"
MAIN_LOG="$LOG_DIR/00_run.log"
TRAIN_LOG="$LOG_DIR/${ARM_TAG}.train.log"

# 🔴 Set here as well as in the launcher, because the preflight is a separate
# subprocess that must see the same value -- otherwise its own stale-cluster
# check reports a false failure and refuses a perfectly good run.
export RAY_ADDRESS="${RAY_ADDRESS_OVERRIDE:-local}"

# --- NCCL: survive and diagnose a stuck collective -------------------------
# These are environment variables, unlike the collective timeout itself, which
# is a CONFIG key (see the note by nccl_timeout in mt_opd_launcher.sh).
#
# 🔴 The heartbeat timeout has to move WITH that config key. Raising the
# collective timeout to 1800s while PyTorch's monitor thread still gives up at
# its ~480s default means the monitor aborts the rank first and the raised
# timeout never takes effect -- the mitigation would look applied and do
# nothing.
#
# The other two only make a hang DIAGNOSABLE (they dump NCCL's flight
# recorder). None of the three can change what is computed.
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2048}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"

# --- resuming --------------------------------------------------------------
# RESUME_FROM=<step> is an EXPLICIT statement that a checkpoint at that step
# exists and is meant to be continued. Without it a non-empty run directory is
# REFUSED, and that refusal has to stay: verl's resume_mode=auto silently
# continues from the highest checkpoint present, so a leftover short run would
# make a new run start part-way through, from a polluted init.
RESUME_FROM="${RESUME_FROM:-}"

DRY=0
[[ "${1:-}" == "--dry" || "${1:-}" == "--dry-run" ]] && DRY=1
# --print-cmd emits ONLY the trainer's Hydra command, one override per line, and
# exits. It exists so the configuration can be diffed against a reference
# instead of being read by eye. Implies --dry.
PRINT_CMD=0
[[ "${1:-}" == "--print-cmd" ]] && { PRINT_CMD=1; DRY=1; }

# Under --print-cmd the progress commentary goes to stderr, so stdout carries
# ONLY the override lines and can be diffed directly.
if (( PRINT_CMD )); then
    say() { echo "[trustmopd $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$MAIN_LOG" >&2; }
else
    say() { echo "[trustmopd $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$MAIN_LOG"; }
fi
_hm() { awk -v s="$1" 'BEGIN{ if (s<0) s=0; printf "%dh%02dm", int(s/3600), int((s%3600)/60) }'; }

# ===========================================================================
#  the s_i calibration -- read it, and assert on it
# ===========================================================================
# Every failure here is fatal rather than falling back to an online tracker: a
# silent fallback would put this run on a different s_i from the one in
# config/scales.json.
dnorm_scales_csv() {
    [[ -f "$SCALES_JSON" ]] || {
        echo "FATAL: no s_i calibration at $SCALES_JSON." >&2
        echo "  Either restore config/scales.json or measure one:" >&2
        echo "    bash calibrate_scales.sh" >&2
        return 1; }
    WANT_RESP_LEN="$MAX_RESPONSE_LENGTH" WANT_DATASET="$WANT_DATASET" \
    python3 - "$SCALES_JSON" <<'PYEOF'
import json, math, os, sys
p = sys.argv[1]
try:
    d = json.load(open(p))
except Exception as e:
    sys.exit(f"FATAL: cannot read {p}: {e}")
s = d.get("scales")
if not isinstance(s, list) or len(s) != 3:
    sys.exit(f"FATAL: {p} scales={s!r} must be a list of 3")
for i, x in enumerate(s):
    if not isinstance(x, (int, float)) or isinstance(x, bool) \
       or not math.isfinite(x) or x <= 0:
        sys.exit(f"FATAL: {p} scales[{i}]={x!r} is not a finite positive "
                 "divisor. s_i is a DIVISOR: a zero, NaN or inf makes every "
                 "weight garbage AND the run still completes and still "
                 "produces a plausible-looking number.")
if d.get("teacher_domains") != ["math", "code", "if"]:
    sys.exit(f"FATAL: {p} teacher_domains={d.get('teacher_domains')}, expected "
             "[math, code, if]. dnorm_scales is a PARALLEL list, so a different "
             "order silently divides the wrong teacher.")
# s_i is a property of (teacher x DATA DISTRIBUTION), not of the teacher alone.
# Compared by name (a trailing path, if any, is ignored) so the check never
# depends on where the data lives.
want_ds = os.environ["WANT_DATASET"]
got_ds = str(d.get("dataset", "")).rstrip("/").split("/")[-1]
if got_ds != want_ds:
    sys.exit(f"FATAL: {p} was calibrated on '{got_ds}' but this run uses "
             f"'{want_ds}'. s_i depends on the data distribution -- recalibrate.")
# s_i is a mean over RESPONSE TOKENS, so the window is part of its definition,
# not metadata.
want_len = os.environ["WANT_RESP_LEN"]
if str(d.get("max_response_length")) != want_len:
    sys.exit(f"FATAL: {p} was calibrated at max_response_length="
             f"{d.get('max_response_length')} but this run trains at "
             f"{want_len}. Recalibrate: bash calibrate_scales.sh")
# 6 decimals: enough that the printed value round-trips to the same float.
print(",".join(f"{x:.6f}" for x in s))
PYEOF
}

# ===========================================================================
#  preflight -- assert on the ACTUAL hydra command, before any GPU is taken
# ===========================================================================
preflight() {
    local cmd rc=0 bad=0
    cmd=$( bash "$ROOT/mt_opd_launcher.sh" ) 2>&1 || rc=1
    if (( rc )); then
        say "  PREFLIGHT FAILED: the launcher could not even build a command"
        printf '%s\n' "$cmd" | tail -25 | sed 's/^/      /' | tee -a "$MAIN_LOG"
        return 1
    fi

    # The dry output is shell-quoted, so brackets and commas arrive escaped as
    # \[math\,code\,if\]. Some checks want the literal escaped form, others the
    # plain value. Keeping both copies is cheaper than guessing which characters
    # bash chose to escape -- and a preflight that cannot fail is worse than no
    # preflight at all.
    local cmd_u="${cmd//\\/}"
    check()  { if grep -qE -- "$2" <<<"$cmd";   then say "    ok   $1"; else say "    BAD  $1  (expected /$2/)";           bad=1; fi; }
    checku() { if grep -qE -- "$2" <<<"$cmd_u"; then say "    ok   $1"; else say "    BAD  $1  (expected /$2/ unescaped)"; bad=1; fi; }
    refute() { if grep -qE -- "$2" <<<"$cmd_u"; then say "    BAD  $1  (found /$2/)"; bad=1; else say "    ok   $1"; fi; }

    say "  preflight: TrustMOPD / SingleCap / gamma=${GAMMA}"

    # --- identity: this run must land in its own directory, on its own data ---
    check  "run dir is runs/$ARM_TAG"  "trainer\.default_local_dir=${OUT_DIR}/checkpoints( |$)"
    check  "experiment name"           "trainer\.experiment_name=${EXPERIMENT_NAME}( |$)"
    # The run must read THIS repository's data/, not some other parquet that got
    # exported into the environment. Deliberately NOT asserted by dataset NAME:
    # data/ is a link, so the trainer's command line carries the link path and
    # not the target's name -- which is the point (no foreign path is baked into
    # a run). Dataset identity is pinned by CONTENT instead, above: the manifest
    # must report 7458 rows / 116 steps, and config/scales.json must declare it
    # was calibrated on ${WANT_DATASET}. A name match would be weaker than
    # either.
    check  "train file is this repository's" "data\.train_files=${TRAIN_FILE}( |$)"
    check  "val file is this repository's"   "data\.val_files=${VAL_FILE}( |$)"

    # --- the shape of the run ------------------------------------------------
    check  "window=${MAX_RESPONSE_LENGTH}"    "data\.max_response_length=${MAX_RESPONSE_LENGTH}( |$)"
    check  "prompt window=${MAX_PROMPT_LENGTH}" "data\.max_prompt_length=${MAX_PROMPT_LENGTH}( |$)"
    check  "max_model_len=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))" \
           "max_model_len=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))( |$)"
    check  "vllm batched tokens >= max_model_len" \
           "max_num_batched_tokens=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH ))( |$)"
    check  "micro_bsz=${MICRO_BSZ}"     "ppo_micro_batch_size_per_gpu=${MICRO_BSZ}( |$)"
    check  "mini_bsz=${MINI_BSZ}"       "ppo_mini_batch_size=${MINI_BSZ}( |$)"
    check  "batch=${TRAIN_BATCH_SIZE}"  "data\.train_batch_size=${TRAIN_BATCH_SIZE}( |$)"
    check  "${STEPS} steps"             "trainer\.total_training_steps=${STEPS}( |$)"
    check  "top_k=${TOP_K}"             "log_prob_top_k=${TOP_K}( |$)"
    check  "8 GPUs"                     "trainer\.n_gpus_per_node=${GPUS}( |$)"

    # --- the method ----------------------------------------------------------
    checku "weighting=${WEIGHTING}"     "\+mt_opd\.domain_weighting=${WEIGHTING}( |$)"
    checku "gamma=${GAMMA}"             "\+mt_opd\.dnorm_gamma=${GAMMA}( |$)"
    checku "scales from calibration"    "\+mt_opd\.dnorm_scales=\[[0-9.]+,[0-9.]+,[0-9.]+\]( |$)"
    check  "data.seed pinned"           "data\.seed=${DATA_SEED}( |$)"
    checku "3 teachers"                 "\+mt_opd\.teacher_domains=\[math,code,if\]( |$)"
    checku "2 extra teachers"           "\+mt_opd\.n_additional_teachers=2( |$)"
    check  "student=MixSFT"             "actor_rollout_ref\.model\.path=.*MixSFT( |$)"
    check  "token-level advantage"      "algorithm\.adv_estimator=token_reward_direct( |$)"

    # --- the hyperparameters that are pinned ---------------------------------
    # Asserted, not merely exported: three of these five differ from the
    # upstream default, so if one failed to reach the trainer the run would look
    # normal and train a different configuration than the documented one.
    check  "rollout temperature=1.0"    "actor_rollout_ref\.rollout\.temperature=1\.0( |$)"
    check  "weight decay=0"             "optim\.weight_decay=0\.0( |$)"
    check  "lr warmup ratio=0.03"       "optim\.lr_warmup_steps_ratio=0\.03( |$)"
    check  "peak lr=1e-6"               "optim\.lr=1e-6( |$)"
    check  "loss = per-response token means" \
           "actor\.loss_agg_mode=seq-mean-token-mean( |$)"
    # Constant after the warmup. Upstream's default, so this asserts it has not
    # been overridden into a decaying schedule, which this configuration
    # does not use.
    refute "no lr decay"                "lr_scheduler_type=cosine"
    checku "reward_mode=mt_opd"         "\+actor_rollout_ref\.rollout\.reward_mode=mt_opd( |$)"

    # --- z_ref: required, and required to be MixSFT --------------------------
    checku "z_ref teacher"              "\+teacher_ref_reward_model\.model\.path=.*MixSFT( |$)"
    checku "z_ref on student ids"       "\+teacher_ref_reward_model\.model\.input_tokenizer=null( |$)"

    # --- teacher 0 must score the student's own token ids --------------------
    check  "teacher0 input_tokenizer=null" "reward_model\.model\.input_tokenizer=null( |$)"
    # Every teacher AND ref must be scored on the student's OWN top-K ids, or
    # teacher_i - ref is a difference between two different candidate sets. The
    # flag is never passed: the trainer defaults it to only_stu and raises
    # otherwise. So the assertion is that nothing OVERRODE it -- checking for its
    # PRESENCE would fail on a correct command.
    refute "top_k strategy not overridden" "top_k_strategy=(union|per_teacher|only_tea)"

    # --- things that must NOT be there ---------------------------------------
    # The trainer raises if domain_choices is set for any weighting but
    # domain_random, and this dataset's manifest DOES carry a domain_choices key,
    # so this is load-bearing rather than theoretical.
    refute "no domain_choices"          "domain_choices"
    # Alternative weighting schemes the trainer also implements. None belongs
    # to this configuration, so any of them arriving through a stray environment
    # variable would silently change the objective.
    refute "no proxy args"              "proxy_alphas|proxy_mode|proxy_anchor"
    refute "no js args"                 "js_temperature|js_medians|js_warmup"
    # The calibration is passed as frozen values; a warmup here would re-measure
    # s_i on this run's own data order and silently change the configuration.
    refute "no dnorm warmup"            "dnorm_warmup_steps"
    # No KL pull-back: the standard OPD objective has no such term, and adding
    # one changes what is being measured.
    refute "no KL loss"                 "use_kl_loss=(True|true|1)"
    # Validation would mean evaluating on the training file.
    check  "validation off"             "trainer\.test_freq=-1( |$)"
    checku "no val before train"        "trainer\.val_before_train=(0|False)( |$)"

    # --- the reward hook, and that it is OURS --------------------------------
    check  "reward hook is this repository's" \
           "custom_reward_function\.path=${ROOT}/trustmopd_reward\.py( |$)"

    (( bad )) && return 1
    return 0
}

# ===========================================================================
#  artifacts, GPUs
# ===========================================================================
# 🔴 A DIRECTORY IS NOT A CHECKPOINT: an interrupted save leaves global_step_N
# holding a config and no weights, and treating that as done makes whatever
# reads it later load a model that cannot load -- which reads as a model bug.
last_complete_ckpt() {
    local outdir="$1" d
    for d in "$outdir"/checkpoints/global_step_*; do
        compgen -G "$d/actor/huggingface/*.safetensors" >/dev/null 2>&1 \
            && echo "${d##*global_step_}"
    done 2>/dev/null | sort -n | tail -1
}

# Only free MEMORY proves a card is idle; utilisation can read high on a card
# that holds no memory and is free to use.
free_gpu_count() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
        | awk '$1 < 2000' | wc -l
}
wait_for_gpus() {
    local waited=0 n
    while :; do
        n=$(free_gpu_count)
        (( n >= GPUS )) && { say "GPUs: $n/$GPUS free"; return 0; }
        (( waited == 0 )) && say "waiting for GPUs ($n/$GPUS free); checking every 60s"
        (( waited >= 360 )) && { say "FATAL: only $n/$GPUS GPUs free after 6h"; return 1; }
        sleep 60; waited=$(( waited + 1 ))
    done
}

# ===========================================================================
#  main
# ===========================================================================
say "================================================================"
say "TrustMOPD  --  SingleCap (single-capability rows), gamma=${GAMMA}"
say "  repo       $ROOT"
say "  weighting  ${WEIGHTING}   (per-token, no domain label)"
say "  window     ${MAX_PROMPT_LENGTH} + ${MAX_RESPONSE_LENGTH}   K=${TOP_K}"
say "  batch      ${TRAIN_BATCH_SIZE} global / micro ${MICRO_BSZ} per GPU / ${GPUS} GPUs"
say "  steps      ${STEPS}   save_freq ${SAVE_FREQ}"
say "  run dir    runs/$ARM_TAG"
say "  pgid       $(ps -o pgid= -p $$ | tr -d ' ')"
say "================================================================"

# --- the environment must not be booby-trapped ----------------------------
# Some interactive shells install a Python import hook that replaces os.remove
# with a wrapper running a helper process per deletion under a short timeout.
# The trainer's kernel compilation deletes many cache files at model init, from
# eight workers at once, which blows that timeout; the worker then exits 1 and
# the only symptom is an opaque Ray ActorDiedError about six minutes in. Detect
# it here, where it is cheap to explain, rather than there.
_osremove=$(python3 -c 'import os; print(os.remove)' 2>/dev/null)
if [[ "$_osremove" != "<built-in function remove>" ]]; then
    say "FATAL: python's os.remove has been replaced: $_osremove"
    say "  Something in this shell has installed an import hook. The eight Ray"
    say "  workers will inherit it and die during model init with an opaque"
    say "  'ActorDiedError ... exit code 1' about six minutes from now."
    say "  Launch from a plain login shell instead. If that is not possible,"
    say "  the hook is delivered through PYTHONPATH, so this works:"
    say "    env -u PYTHONPATH bash train_trustmopd.sh${DRY:+ --dry}"
    say "  Verify with: python3 -c 'import os; print(os.remove)'"
    exit 1
fi
say "env ok: os.remove is the builtin (no import hook installed)"

# --- links and data -------------------------------------------------------
for p in "$DATA_DIR" "$MODELS_DIR"; do
    if [[ ! -d "$p" ]]; then
        say "FATAL: $(basename "$p")/ is missing. Create the links first:"
        say "  DATA_SRC=<dataset dir> MODELS_SRC=<models dir> bash setup_links.sh"
        exit 1
    fi
done
[[ -f "$TRAIN_FILE" ]] || { say "FATAL: no $TRAIN_FILE"; exit 1; }

# 🔴 Verify the LINK TARGETS' CONTENTS here, on the training path -- not only
# when the links were created. The realistic failure is a half-copied model
# directory, which `[ -d ]` and `-e` both sail straight past and which then
# fails hours later inside a Ray worker as a confusing safetensors error.
# setup_links.sh --check is the single definition of "these targets are usable",
# so it is reused rather than reimplemented: a second copy of the rule would
# eventually disagree with the first.
if ! bash "$ROOT/setup_links.sh" --check >/dev/null 2>&1; then
    say "FATAL: data/ or models/ did not verify. Details:"
    bash "$ROOT/setup_links.sh" --check 2>&1 | sed 's/^/    /' | tee -a "$MAIN_LOG"
    say "  Training must not start against an unverified model or dataset."
    exit 1
fi
say "links ok: data/ and models/ targets verified (contents, not just presence)"

# The manifest is the identity of the dataset, and all three fields are
# asserted, not printed. `steps_per_epoch` alone is not enough: this repository's
# data/ is a symlink, so the trainer's command line carries the link path and
# never the dataset's name (which is the point -- no foreign path is baked into
# a run). Content is therefore the only identity available, and it must be
# checked HERE, because a hand-made `ln -s` never went through setup_links.sh.
_ds_report=$(python3 - "$DATA_DIR/manifest.json" "$WANT_STEPS" <<'PYEOF'
import json, sys
p, want_steps = sys.argv[1], int(sys.argv[2])
try:
    m = json.load(open(p))
except Exception as e:
    sys.exit(f"cannot parse manifest: {e}")
want = {"name": "SingleCap", "steps_per_epoch": want_steps, "rows": 7458,
        "batch_size": 64,
        "domain_counts": {"math": 1540, "code": 1870, "if": 4048}}
for k, v in want.items():
    got = m.get(k)
    if k == "domain_counts":
        got = {kk: got.get(kk) for kk in v} if isinstance(got, dict) else got
    if got != v:
        sys.exit(f"FATAL: manifest {k}={got!r}, this experiment is defined at "
                 f"{v!r}.\n  A different dataset means nothing measured here "
                 f"can be attributed to the method.")
print(f"data ok: {m['rows']} rows / {m['steps_per_epoch']} steps / batch "
      f"{m['batch_size']} / domains {m['domain_counts']}")
PYEOF
) || {
    say "FATAL: the dataset behind data/ is not the one this repository is built for."
    printf '%s\n' "$_ds_report" | sed 's/^/    /' | tee -a "$MAIN_LOG"
    exit 1
}
say "$_ds_report"
if [[ "$STEPS" != "$WANT_STEPS" ]]; then
    say "NOTE: STEPS=$STEPS is a SHORT RUN, not the full experiment ($WANT_STEPS"
    say "      steps = one epoch). Its checkpoints are for checking that training"
    say "      is healthy; they are not the full-epoch result."
fi

# --- z_ref ----------------------------------------------------------------
if [[ ! -f "$TEACHER_REF_PATH/config.json" ]]; then
    say "FATAL: z_ref not found at $TEACHER_REF_PATH (no config.json)."
    say "  delta_norm_pow subtracts this model from every teacher; without it"
    say "  the method cannot run."
    exit 1
fi
case "$TEACHER_REF_PATH" in
    *MixSFT*) : ;;
    *) say "FATAL: TEACHER_REF_PATH=$TEACHER_REF_PATH is not a MixSFT checkpoint."
       say "  ||teacher_i - ref|| only measures RL displacement when ref is the"
       say "  shared pre-RL base of all three teachers."
       exit 1 ;;
esac

# --- the calibration ------------------------------------------------------
DNORM_SCALES_CSV=$(dnorm_scales_csv) || exit 1
export DNORM_SCALES_CSV
say "s_i ok: [$DNORM_SCALES_CSV]  from $(basename "$(dirname "$SCALES_JSON")")/$(basename "$SCALES_JSON")"

# --- just print the command, for diffing ----------------------------------
if (( PRINT_CMD )); then
    bash "$ROOT/mt_opd_launcher.sh" 2>/dev/null \
        | sed -n 's/^\[local\] //p' \
        | tr ' ' '\n' | sed 's/\\//g' \
        | grep -E '^[+]{0,2}[a-z_]+[._]' \
        | grep -vx 'verl.trainer.main_ppo' \
        | sort -u
    exit 0
fi

# --- preflight ------------------------------------------------------------
say ""
say "### PREFLIGHT (no GPU used; asserts on the real hydra command)"
if ! preflight; then
    say "PREFLIGHT FAILED -- nothing launched."
    exit 1
fi
say "preflight: all checks ok"

if (( DRY )); then
    say ""
    say "DRY RUN -- nothing launched. To train:"
    say "  STEPS=20 bash train_trustmopd.sh    # short run, ~1h"
    say "  bash train_trustmopd.sh             # full ${WANT_STEPS} steps, ~4.5h"
    exit 0
fi

# --- the run directory must belong to THIS configuration ------------------
# 🔴 A run key that is written but never read is not a guard. The failure it
# prevents: a directory whose NAME matches this configuration but whose CONTENTS
# came from a different one, which "a complete checkpoint already exists" would
# otherwise accept.
#
# The dirty-directory check below is NOT a substitute, because it only looks at
# COMPLETE checkpoints. A run that died before its first save, or
# an interrupted save that left a directory with a config and no weights, leaves
# `have` empty -- and without this check the run would proceed and overwrite the
# provenance record of whatever was there.
RUN_KEY="TRUSTMOPD_RUN_KEY=singlecap:${WEIGHTING}:g${GAMMA}:w${MAX_RESPONSE_LENGTH}:k${TOP_K}:steps${STEPS}"
if [[ -d "$OUT_DIR" ]]; then
    if [[ ! -f "$OUT_DIR/README_RUN.md" ]]; then
        # Only complain if there is actually something in there. An empty
        # directory is harmless and happens routinely (mkdir -p, aborted start).
        if [[ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ]]; then
            say "REFUSED: runs/$ARM_TAG exists with contents but no README_RUN.md,"
            say "  so its provenance is unknown -- it may be from another"
            say "  configuration. Inspect it, then move it aside or remove it."
            exit 1
        fi
    elif ! grep -qF "$RUN_KEY" "$OUT_DIR/README_RUN.md"; then
        say "REFUSED: runs/$ARM_TAG was produced by a DIFFERENT configuration."
        say "  wanted: $RUN_KEY"
        say "  found : $(grep -m1 'TRUSTMOPD_RUN_KEY=' "$OUT_DIR/README_RUN.md" 2>/dev/null || echo '<no key at all>')"
        say "  Mixing two configurations' checkpoints under one name errors"
        say "  nowhere and corrupts every number read out of it afterwards."
        # The overwhelmingly common case: a short run was done first, and this is
        # the real one. Name it, so the refusal is not a puzzle.
        if grep -qE "TRUSTMOPD_RUN_KEY=singlecap:${WEIGHTING}:g${GAMMA}:w${MAX_RESPONSE_LENGTH}:k${TOP_K}:steps[0-9]+" \
             "$OUT_DIR/README_RUN.md" 2>/dev/null; then
            say "  Only the STEP COUNT differs, so this is almost certainly the"
            say "  short run finishing and the full run starting. The short run's"
            say "  checkpoints must not be mixed into the full run's directory:"
            say "    rm -rf runs/$ARM_TAG && bash train_trustmopd.sh"
        else
            say "    To start over:  rm -rf runs/$ARM_TAG"
        fi
        exit 1
    else
        say "run dir ok: existing runs/$ARM_TAG carries this configuration's key"
    fi
fi

# --- refuse a dirty directory --------------------------------------------
have=$(last_complete_ckpt "$OUT_DIR")
if [[ -n "$have" ]]; then
    if [[ "$have" == "$STEPS" ]]; then
        say "SKIP: runs/$ARM_TAG is already complete at step $have."
        say "  To start over: rm -rf runs/$ARM_TAG"
        exit 0
    elif [[ -n "$RESUME_FROM" ]]; then
        # Assert the claim against the artifact. An FSDP resume needs optimiser
        # and extra state for EVERY rank, not just the huggingface weights.
        ck="$OUT_DIR/checkpoints/global_step_${RESUME_FROM}"
        if [[ "$RESUME_FROM" != "$have" ]]; then
            say "REFUSED: RESUME_FROM=$RESUME_FROM but the newest complete"
            say "  checkpoint is step $have. resume_mode=auto always takes the"
            say "  HIGHEST one, so it would resume from $have while the log"
            say "  claimed $RESUME_FROM."
            exit 1
        fi
        n_st=$(ls "$ck/actor/" 2>/dev/null \
               | grep -cE '^(model|optim|extra_state)_world_size_'"${GPUS}"'_rank_[0-9]+\.pt$')
        if [[ "$n_st" != "$(( 3 * GPUS ))" ]]; then
            say "REFUSED: step $RESUME_FROM has $n_st/$(( 3 * GPUS )) FSDP state files"
            say "  (need model+optim+extra_state for all $GPUS ranks). That"
            say "  checkpoint can be EVALUATED but not resumed."
            exit 1
        fi
        say "RESUME: continuing from step $RESUME_FROM ($n_st/$(( 3 * GPUS )) state files verified)"
        [[ -f "$TRAIN_LOG" ]] && mv "$TRAIN_LOG" "${TRAIN_LOG%.log}.upto${RESUME_FROM}.log"
    else
        say "REFUSED: runs/$ARM_TAG already has checkpoints up to step $have"
        say "  (this run wants $STEPS). resume_mode=auto would silently continue"
        say "  from step $have, and a run resumed from a leftover short run has a"
        say "  polluted init and step numbering comparable to nothing."
        say "    To CONTINUE it:  RESUME_FROM=$have bash train_trustmopd.sh"
        say "    To start over:   rm -rf runs/$ARM_TAG"
        exit 1
    fi
elif [[ -n "$RESUME_FROM" ]]; then
    say "REFUSED: RESUME_FROM=$RESUME_FROM but no complete checkpoint exists."
    exit 1
fi
mkdir -p "$OUT_DIR"

# --- provenance next to the run, not only in this script ------------------
# The identity of a run must be readable from the run itself, so the run key
# above is written next to the checkpoints.
cat > "$OUT_DIR/README_RUN.md" <<EOF
# TrustMOPD -- SingleCap, gamma = ${GAMMA}

${RUN_KEY}

Per-token, label-free teacher mixing:
w_{i,t} ∝ ( ||log p_T_i - log p_ref||_{i,t} / s_i )^${GAMMA}

| | |
|---|---|
| data | ${WANT_DATASET} ($(python3 -c "
import json;m=json.load(open('$DATA_DIR/manifest.json'));print(m['rows'],'rows, domains',m['domain_counts'])" 2>/dev/null)) |
| student init | $(basename "$MODEL_PATH") |
| teachers | ${TEACHER_DOMAINS} |
| z_ref | $(basename "$TEACHER_REF_PATH") (= student init = every teacher's pre-RL base) |
| s_i | [${DNORM_SCALES_CSV}] |
| window | max_prompt ${MAX_PROMPT_LENGTH}, max_response ${MAX_RESPONSE_LENGTH} |
| K | ${TOP_K} (reward support set) |
| batch | ${TRAIN_BATCH_SIZE} global, mini ${MINI_BSZ}, micro ${MICRO_BSZ}/GPU, ${GPUS} GPUs |
| steps | ${STEPS}$([[ "$STEPS" != "$WANT_STEPS" ]] && echo "  ⚠️ SHORT RUN -- the full experiment is ${WANT_STEPS}") |
| save_freq | ${SAVE_FREQ} |
| started | $(date -Is) |

## Reading the numbers this produces
K and the response window are both part of the OBJECTIVE, not tuning knobs, so a
run at a different K or a different window is not comparable to this one.
$([[ "$STEPS" != "$WANT_STEPS" ]] && cat <<'SHORT'

This run stopped short of one epoch. Use it to confirm training is healthy
(entropy flat, rm_scores negative); do not quote its checkpoints as a result.
SHORT
)

## Health signals
\`actor/entropy\` must not climb steadily -- that is the probability leak,
and it does not recover. \`mt_opd/rm_scores_mean\` must stay NEGATIVE; a positive
value is the reward-hacking signature (a positive per-token reward summed over a
variable-length sequence pays for writing longer).
EOF

# --- models, GPUs ---------------------------------------------------------
say ""
wait_for_gpus || exit 1

# ===========================================================================
#  train
# ===========================================================================
say ""
say "=== TRAIN (${STEPS} steps) ==="
say "    log: $TRAIN_LOG"
T0=$(date +%s)

# Plain `&`, deliberately no setsid: the whole chain stays in this process group
# so a single `kill -TERM -<pgid>` reaches all of it (bash -> launcher ->
# main_ppo -> ray -> vLLM workers), while the watchdog below can still poll the
# log. `nohup` from the caller provides terminal detachment; setsid would break
# the group and orphan the vLLM engines.
( exec bash "$ROOT/mt_opd_launcher.sh" --run ) > "$TRAIN_LOG" 2>&1 &
child=$!
say "    pid $child"

# --- entropy watchdog ------------------------------------------------------
base_sum=0; base_n=0; baseline=""; thresh=""; breaches=0; aborted=0
while kill -0 "$child" 2>/dev/null; do
    sleep 60
    ent=$(grep -oE "actor/entropy:[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1 | cut -d: -f2)
    [[ -z "$ent" ]] && continue
    if [[ -z "$baseline" ]]; then
        base_sum=$(awk -v a="$base_sum" -v b="$ent" 'BEGIN{print a+b}')
        base_n=$(( base_n + 1 ))
        if (( base_n >= 10 )); then
            baseline=$(awk -v s="$base_sum" -v n="$base_n" 'BEGIN{print s/n}')
            thresh=$(awk -v b="$baseline" -v f="$ENTROPY_FACTOR" 'BEGIN{print b*f}')
            say "    entropy baseline $baseline, abort above $thresh"
        fi
        continue
    fi
    if awk -v e="$ent" -v t="$thresh" 'BEGIN{ exit !(e > t) }'; then
        breaches=$(( breaches + 1 ))
        say "    entropy $ent > $thresh ($breaches/$ENTROPY_PATIENCE)"
        if (( breaches >= ENTROPY_PATIENCE )); then
            say "    ABORT: entropy above threshold $ENTROPY_PATIENCE times running."
            say "           This is the OPD probability leak; it does not recover."
            cpgid=$(ps -o pgid= -p "$child" 2>/dev/null | tr -d ' ')
            # TERM, not KILL: SIGKILL gives Ray no teardown window and leaves
            # eight vLLM engine processes orphaned onto init, each still holding
            # its share of GPU memory.
            [[ -n "$cpgid" ]] && kill -TERM -"$cpgid" 2>/dev/null
            sleep 20
            [[ -n "$cpgid" ]] && kill -9 -"$cpgid" 2>/dev/null
            aborted=1; break
        fi
    elif (( breaches > 0 )); then
        say "    entropy back under threshold, streak reset"; breaches=0
    fi
done
wait "$child" 2>/dev/null
ELAPSED=$(( $(date +%s) - T0 ))

# ===========================================================================
#  verdict -- from the ARTIFACT, never the exit code
# ===========================================================================
# verl exits non-zero during DataLoader teardown even on a clean finish, and it
# prints a `destroy_process_group() was not called` warning that is harmless:
# a clean, complete run prints it too. Judge the products.
got=$(last_complete_ckpt "$OUT_DIR")

say ""
say "### RESULT after $(_hm "$ELAPSED")"

# The reward-hacking signature. rm_scores is -(log p_S - log p_T) weighted by the
# student's own probabilities, so it is negative whenever the teacher assigns
# lower probability than the student to the student's top tokens -- i.e. almost
# always. A POSITIVE mean means a positive per-token reward is being summed over
# a variable-length sequence, which pays for writing longer and ends in
# degenerate repetition.
rms=$(grep -oE "mt_opd/rm_scores_mean:-?[0-9.e+-]+" "$TRAIN_LOG" 2>/dev/null | tail -1 | cut -d: -f2)
if [[ -n "$rms" ]]; then
    if awk -v r="$rms" 'BEGIN{ exit !(r > 0) }'; then
        say "  🔴 rm_scores_mean=$rms is POSITIVE -- reward-hacking signature."
        say "     A positive token reward summed over a variable-length sequence"
        say "     pays for writing longer. Do not use these weights."
    else
        say "  ok  rm_scores_mean=$rms (negative, as it must be)"
    fi
else
    say "  ?   rm_scores_mean not found in the log"
fi
ent_last=$(grep -oE "actor/entropy:[0-9.]+" "$TRAIN_LOG" 2>/dev/null | tail -1 | cut -d: -f2)
ent_first=$(grep -oE "actor/entropy:[0-9.]+" "$TRAIN_LOG" 2>/dev/null | head -1 | cut -d: -f2)
[[ -n "$ent_first" ]] && say "  entropy: first $ent_first -> last ${ent_last:-?}"

rc=1
if (( aborted )); then
    say "  ABORTED by the entropy watchdog (last checkpoint: ${got:-none})"
elif [[ -z "$got" ]]; then
    say "  FAILED: no complete checkpoint was written."
    grep -iE "Traceback|ValueError|RuntimeError|out of memory|FATAL|Error executing job" \
        "$TRAIN_LOG" 2>/dev/null | head -8 | sed 's/^/      /' | tee -a "$MAIN_LOG"
    say "  full log: $TRAIN_LOG"
elif [[ "$got" == "$STEPS" ]]; then
    say "  OK: reached step $got in $(_hm "$ELAPSED")"
    say "  weights: runs/$ARM_TAG/checkpoints/global_step_$got/actor/huggingface/"
    rc=0
else
    say "  PARTIAL: stopped at step $got of $STEPS"
    grep -iE "Traceback|ValueError|RuntimeError|out of memory|FATAL" \
        "$TRAIN_LOG" 2>/dev/null | head -8 | sed 's/^/      /' | tee -a "$MAIN_LOG"
fi

say ""
say "checkpoints present: $(ls -d "$OUT_DIR"/checkpoints/global_step_* 2>/dev/null | wc -l)"
say "stop anything left behind: bash stop_trustmopd.sh --kill"
exit $rc
