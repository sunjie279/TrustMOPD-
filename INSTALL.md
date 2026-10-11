# Installing the environment

```bash
python3 check_env.py        # run this FIRST, and again after every step below
```

It changes nothing and ends with `READY` or a numbered list of problems. It is
the authority on whether an environment is usable; this document explains how
to get to `READY` and why each step is the way it is.

> **What has and has not been verified.** The 20-step training run was executed
> on the environment in §1, and `check_env.py` reports `READY` on it. The steps
> in §3 are the procedure that produced that environment, transcribed from the
> installer — they have **not** been re-run from a bare image as part of
> preparing this repository. If you follow them and `check_env.py` disagrees,
> believe `check_env.py`.

---

## 1. The verified environment

### Hardware and driver

| | verified value | notes |
|---|---|---|
| GPU | 8 × **NVIDIA H20**, 97871 MiB each, one node | compute capability **sm_90**; bf16 required (sm_80+) |
| Kernel-mode driver | **535.161.08** | reported by `nvidia-smi` / `/proc/driver/nvidia/version` |
| CUDA driver API | **12.9** | supplied by the **`cuda-compat-12-9`** package (user-mode `libcuda.so.575.57.08`) — see below |
| CUDA toolkit (`nvcc`) | 12.9 (`/usr/local/cuda-12.9`) | **not used at runtime**: every CUDA library comes from pip wheels. Only needed if you compile something |
| OS | Ubuntu 22.04.5 LTS (in Docker), glibc 2.35 | |
| Host RAM | 2.2 TB | not a requirement; the teachers are not CPU-offloaded, so ~64 GB is plenty |

**Why the kernel driver says 535 but CUDA says 12.9.** Driver 535 natively
supports CUDA 12.2. The image carries NVIDIA's *forward-compatibility* package
`cuda-compat-12-9`, which installs a newer user-mode driver
(`libcuda.so.575.57.08`) that the process loads instead, and that is what reports
CUDA 12.9. torch's `cu128` build needs CUDA ≥ 12.8 from the driver, so **on a
535 driver without the compat package this stack will not start**. Check with:

```bash
nvidia-smi | grep 'CUDA Version'                     # want >= 12.8
dpkg -l | grep cuda-compat                           # present if driver < 570
python3 check_env.py | grep 'CUDA driver API'
```

On a driver ≥ 570 the compat package is not needed.

### CUDA libraries (all from pip, bundled with torch)

| | version |
|---|---|
| torch CUDA runtime | **12.8** (`torch.version.cuda`) |
| cuDNN | **9.10.2** (`nvidia-cudnn-cu12 9.10.2.21`) |
| NCCL | **2.27.5** (`nvidia-nccl-cu12`) |
| cuBLAS | 12.9.1.4 |

### Python packages

Python **3.12.13**, system interpreter, packages in the system site-packages.
No conda / venv (it was not used; it is not known to be a problem either).

| package | version | pinned because |
|---|---|---|
| torch / torchvision / torchaudio | **2.9.1+cu128** / 0.24.1+cu128 / 2.9.1+cu128 | vLLM's compiled extension is built against this ABI |
| triton | 3.5.1 | comes with the torch pin |
| **vllm** | **0.11.2** | the only version whose `_C` matches torch 2.9.1; the rollout engine |
| xgrammar | 0.1.33 | imported by vLLM |
| **flash-attn** | **2.8.3** | its `flash_attn_2_cuda` extension must match the torch ABI |
| **transformers** / huggingface-hub | **4.57.1** / **0.34.0** | ≥ 5.0 breaks `import verl` |
| tokenizers / safetensors / accelerate / peft | 0.22.2 / 0.7.0 / 1.13.0 / 0.18.1 | |
| ray | 2.54.0 | |
| tensordict | 0.10.0 | the trainer requires `>=0.8, <=0.10, !=0.9` |
| hydra-core / omegaconf | 1.3.2 / 2.3.0 | |
| numpy / pandas / pyarrow / datasets | 2.2.6 / 2.3.3 / 23.0.1 / 3.6.0 | the trainer's `setup.py` says `numpy<2`; 2.2.6 is what actually ran |
| codetiming / torchdata | 1.4.0 / 0.11.0 | |

`check_env.py` checks every row of this table.

### Not needed

The vendored trainer (`training/verl`) is put first on `PYTHONPATH` by the
launcher, so **verl itself is not installed** — any installed copy is simply
shadowed (and `check_env.py` fails if one manages to win, which an editable
install's import hook can do).

Also not needed, although the environment this was extracted from installs them:
`tree-sitter` + grammars, `emoji`, `syllapy`, `pyphen`, `nltk` + corpora,
`evalscope`, `math-verify`, `sglang`. They were imported at module level by the
per-step rule-based graders, which this repository replaces with a stub
(see README §6). Measured: none of them is imported on this training path.
`xformers` may be present and broken — that is fine, it is never selected (the
launcher forces `VLLM_ATTENTION_BACKEND=TRITON_ATTN`).

---

## 2. Before you start: what goes wrong, and how it looks

Every step in §3 exists because of one of these. They are listed first because
the symptoms are misleading.

| mistake | what you actually see |
|---|---|
| torch ≠ 2.9.x | vLLM dies during **KV-cache initialisation**, with an error that reads like **out-of-memory**. The real cause is an `undefined symbol` in `vllm/_C.abi3.so` |
| `pip install vllm` (or letting pip resolve its deps) | its metadata pins `torch==2.9.0`; pip silently replaces torch and breaks flash-attn's ABI at the same time |
| `pip install flash-attn` | resolves a wheel built for a different torch ABI; `import flash_attn` fails or `flash_attn_2_cuda` has undefined symbols |
| transformers ≥ 5.0 | `import verl` dies on `AutoModelForVision2Seq` before any training code runs |
| `nvidia-nccl-cu13` installed | NCCL initialisation fails |
| launching from a shell that hooks `os.remove` | about six minutes in, Ray reports `ActorDiedError ... exit code 1`. See README §2 |

A wall of pip "dependency conflict" warnings after step 1 below is **expected**:
the packages it names are replaced by steps 2–4. Success is decided by
`check_env.py`, never by pip's warnings.

---

## 3. Installing, starting from an image with a newer stack

The order is load-bearing. Each step is safe to re-run.

```bash
# 1. torch 2.9.1 for CUDA 12.8 -- MUST be first; it also pins triton 3.5.1.
#    The +cu128 index is required: plain PyPI does not reliably give this build.
pip install --no-cache-dir \
    "torch==2.9.1+cu128" "torchvision==0.24.1+cu128" "torchaudio==2.9.1+cu128" \
    --index-url https://download.pytorch.org/whl/cu128

# 2. no CUDA-13 NCCL next to torch's CUDA-12 build
pip uninstall -y nvidia-nccl-cu13 2>/dev/null || true

# 3. vLLM 0.11.2, WITHOUT its dependencies -- see §2 for why --no-deps is
#    load-bearing. The verified environment installed it from a local copy of
#    the file vllm-0.11.2-cp38-abi3-manylinux1_x86_64.whl; this is that wheel's
#    PyPI name. check_env.py's ABI line is what confirms you got the right one.
pip install --no-cache-dir --no-deps "vllm==0.11.2"
#    Only if check_env.py then reports xgrammar missing:
#    pip install --no-cache-dir --no-deps "xgrammar==0.1.33"
#
#    Note: the original installer additionally pinned outlines_core 0.2.11,
#    compressed-tensors 0.12.2 and xgrammar 0.1.25 as vLLM 0.11.2's own
#    requirements. The environment the 20-step run actually executed on has
#    0.2.11 / 0.14.0.1 / 0.1.33. The values in the section 1 table are the ones
#    that ran; of the three, only xgrammar is imported on this training path.

# 4. transformers + hub, also without dependencies (4.57.1's metadata would
#    otherwise pull huggingface-hub >= 1.0 straight back in)
pip install --no-cache-dir --no-deps --force-reinstall \
    "transformers==4.57.1" "huggingface-hub==0.34.0"

# 5. flash-attn 2.8.3 built against THIS torch -- see below
```

**Step 5, flash-attn.** It is the one step that cannot be written as a single
reliable command, because what has to match is the compiled
`flash_attn_2_cuda*.so`, and it must be built against torch 2.9.1's ABI. In
order of preference:

1. **A known-good build you already have.** The verified environment installs it
   by extracting a tarball of a previous working build straight into
   site-packages:
   ```bash
   tar xzf flash_attn-2.8.3.tar.gz -C "$(python3 -c 'import site; print(site.getsitepackages()[0])')"
   ```
   This is what the environment in §1 used.
2. **A prebuilt wheel whose filename matches exactly**: flash-attn 2.8.3, torch
   2.9, cu12, cp312, `cxx11abiTRUE`. Install it with `--no-deps`.
3. **Build from source** against the installed torch (needs `nvcc` ≥ 12.8,
   which the verified image has at `/usr/local/cuda-12.9`; takes a long time):
   ```bash
   MAX_JOBS=16 pip install --no-cache-dir --no-deps --no-build-isolation "flash-attn==2.8.3"
   ```

Whichever you use, the test is `check_env.py`'s `import flash_attn_2_cuda` line
— a matching version string is not enough.

The remaining packages in the §1 table (ray, tensordict, hydra-core, datasets,
…) were already present in the image at those versions and were not
reinstalled. If `check_env.py` reports one missing, install that exact version
with `--no-deps`.

---

## 4. Models and data

Neither is installed; both are fetched from the public Open-MOPD release on the
Hugging Face Hub at the commits pinned in `config/assets.json`, then **linked**
(README §2):

```bash
python3 prepare_singlecap.py --out /local/disk/SingleCap
DATA_SRC=/local/disk/SingleCap MODELS_DIR=/local/disk/models bash setup_links.sh
bash setup_links.sh --check        # re-verify later without changing anything
```

- **Models**: `BytedTsinghua-SIA/Open-MOPD-SmolLM3-3B-{MixSFT,RL-Math,RL-Code,RL-IF}`,
  ~6.3 GB each, downloaded as-is. The pinned commits fix every file exactly
  (weight shards, tokenizer, chat template), so no later change upstream can
  move them. Already have them? Use `MODELS_SRC=<dir>` instead of
  `MODELS_DIR`.
- **Data**: SingleCap is not redistributed. `prepare_singlecap.py` generates it
  from `rl_prompt_mix` with a fixed seed (length filter → deduplicate →
  stratified sample → shuffle, seed 42) and refuses to write unless the result
  matches the content digest and schema recorded in `config/assets.json`.
  Generated with the versions in §1 it is byte-identical to the file this
  repository trains on.
  The two libraries that decide the result are **numpy** (the sampler) and
  **transformers** together with MixSFT's chat template (which prompts pass the
  4096-token filter); keep them at the versions in §1.
- **Put both on a local disk.** Loading 4 × 6.3 GB over a network filesystem at
  every start was measured at more than 10× slower.
- Downloads are anonymous (no token is sent). `https_proxy` is honoured; if
  `HF_ENDPOINT` points at a mirror that lacks these repositories, unset it.

Each model directory must contain `chat_template.jinja`. The template lives in
that file, *not* inside `tokenizer_config.json`, and this project's version
deliberately differs from upstream SmolLM3 — replacing it with the upstream one
changes the prompt the model is trained on.

---

## 5. Only for regenerating MultiCap

Nothing in this section is needed to train. `prepare_multicap.py` synthesises
MultiCap's IF constraints with the official checker registry vendored at
`datagen/third_party/verifiable-instructions`, which needs four packages the
trainer does not:

```bash
pip install 'nltk>=3.8' 'langdetect>=1.0.9' 'absl-py>=1.0.0' 'immutabledict>=2.0.0'
python3 -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

Verified with `nltk 3.9.4`, `immutabledict 4.3.1`, `absl-py 2.4.0`. The `punkt`
corpus is a separate download and is **not** installed by pip; without it the
word-counting constraints raise at synthesis time.

`prepare_singlecap.py` needs none of this — only `pandas`, `pyarrow`,
`numpy`, `transformers` and `huggingface_hub`, all of which the trainer already
requires.

---

## 6. Done

```bash
python3 check_env.py                  # READY
bash train_trustmopd.sh --dry         # preflight, no GPU
```
