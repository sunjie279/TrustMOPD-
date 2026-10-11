#!/usr/bin/env python3
"""check_env.py -- is this machine able to run train_trustmopd.sh?

    python3 check_env.py

Takes no GPU memory worth mentioning, writes nothing, changes nothing. Prints one
line per check and ends with READY or a numbered list of what is wrong.

Three verdicts, and the difference between the last two matters:

    OK    matches the environment this repository was verified on
    WARN  differs from it, and nothing specific is known to break -- UNTESTED
    FAIL  differs in a way that is known to break the run (the reason is printed)

Exit status is 1 if anything FAILed, else 0. WARNs do not fail the check, because
"different" is not "broken" -- but a run on a WARN environment is a run on an
environment nobody has tested, and should be read that way.

INSTALL.md section 2 describes how each FAIL shows up.
"""
from __future__ import annotations

import ctypes
import importlib
import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERL_DIR = ROOT / "training" / "verl"

# The environment this repository was verified on.
# `verified` is what was installed at the time -- not a lower bound, not a
# recommendation beyond "this is known to work".
VERIFIED = {
    "python": "3.12.13",
    "torch": "2.9.1+cu128",
    "torchvision": "0.24.1+cu128",
    "triton": "3.5.1",
    "vllm": "0.11.2",
    "flash-attn": "2.8.3",
    "transformers": "4.57.1",
    "huggingface-hub": "0.34.0",
    "tokenizers": "0.22.2",
    "safetensors": "0.7.0",
    "accelerate": "1.13.0",
    "peft": "0.18.1",
    "ray": "2.54.0",
    "tensordict": "0.10.0",
    "hydra-core": "1.3.2",
    "omegaconf": "2.3.0",
    "numpy": "2.2.6",
    "pandas": "2.3.3",
    "pyarrow": "23.0.1",
    "datasets": "3.6.0",
    "codetiming": "1.4.0",
    "torchdata": "0.11.0",
    "xgrammar": "0.1.33",
    "nvidia-nccl-cu12": "2.27.5",
    "nvidia-cudnn-cu12": "9.10.2.21",
}
VERIFIED_HW = {
    "gpu": "NVIDIA H20",
    "gpu_mem_mib": 97871,
    "n_gpus": 8,
    "kernel_driver": "535.161.08",
    "cuda_driver_api": (12, 9),   # via the cuda-compat-12-9 forward-compat package
    "torch_cuda": "12.8",
    "cudnn": 91002,
    "nccl": (2, 27, 5),
    "compute_capability": (9, 0),
}

results: list[tuple[str, str, str]] = []  # (verdict, label, detail)


def ok(label: str, detail: str = "") -> None:
    results.append(("OK", label, detail))


def warn(label: str, detail: str) -> None:
    results.append(("WARN", label, detail))


def fail(label: str, detail: str) -> None:
    results.append(("FAIL", label, detail))


def version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


def vtuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:3])


def compare_soft(dist: str) -> None:
    """OK if equal to the verified version, WARN if different, FAIL if absent."""
    want = VERIFIED[dist]
    got = version(dist)
    if got is None:
        fail(dist, f"not installed (verified with {want})")
    elif got == want:
        ok(dist, got)
    else:
        warn(dist, f"{got}, verified with {want} -- untested")


# ===========================================================================
#  1. python and the packages whose version is load-bearing
# ===========================================================================
def check_python() -> None:
    v = platform.python_version()
    if v == VERIFIED["python"]:
        ok("python", v)
    elif sys.version_info[:2] == (3, 12):
        warn("python", f"{v}, verified with {VERIFIED['python']} -- same minor, untested")
    else:
        warn("python", f"{v}, verified with 3.12 -- untested. Prebuilt C extensions "
                       "(flash-attn in particular) are per-Python-version; the import "
                       "checks below are what actually decide")


def check_pinned() -> None:
    # torch: vLLM 0.11.2's compiled _C needs torch 2.9's C++ ABI. torch 2.10
    # exports a different mangled symbol, and the failure surfaces inside vLLM's
    # KV-cache init where it reads exactly like out-of-memory.
    t = version("torch")
    if t is None:
        fail("torch", "not installed")
    elif not t.startswith("2.9."):
        fail("torch", f"{t}; need 2.9.x (+cu128). vLLM 0.11.2's compiled extension "
                      "is built against torch 2.9's ABI; other versions fail during "
                      "KV-cache init with an error that looks like OOM")
    elif t != VERIFIED["torch"]:
        warn("torch", f"{t}, verified with {VERIFIED['torch']} -- untested")
    else:
        ok("torch", t)

    v = version("vllm")
    if v is None:
        fail("vllm", "not installed")
    elif v != "0.11.2":
        fail("vllm", f"{v}; need exactly 0.11.2. It is the only version whose compiled "
                     "extension matches torch 2.9.1, and SmolLM3 has no implementation "
                     "in the SGLang versions available for this torch")
    else:
        ok("vllm", v)

    tr = version("transformers")
    if tr is None:
        fail("transformers", "not installed")
    elif vtuple(tr) >= (5,):
        fail("transformers", f"{tr}; >=5.0 removed AutoModelForVision2Seq, which the "
                             "trainer imports unconditionally, so `import verl` dies")
    elif tr != VERIFIED["transformers"]:
        warn("transformers", f"{tr}, verified with {VERIFIED['transformers']} -- untested")
    else:
        ok("transformers", tr)

    h = version("huggingface-hub")
    if h is None:
        fail("huggingface-hub", "not installed")
    elif vtuple(h) >= (1,):
        fail("huggingface-hub", f"{h}; transformers 4.57.x needs huggingface-hub < 1.0")
    elif h != VERIFIED["huggingface-hub"]:
        warn("huggingface-hub", f"{h}, verified with {VERIFIED['huggingface-hub']} -- untested")
    else:
        ok("huggingface-hub", h)

    # The vendored trainer's own constraint (training/verl/setup.py).
    td = version("tensordict")
    if td is None:
        fail("tensordict", "not installed")
    else:
        tt = vtuple(td)
        if not ((0, 8) <= tt[:2] <= (0, 10)) or tt[:2] == (0, 9):
            fail("tensordict", f"{td}; the trainer requires >=0.8, <=0.10, != 0.9")
        elif td != VERIFIED["tensordict"]:
            warn("tensordict", f"{td}, verified with {VERIFIED['tensordict']} -- untested")
        else:
            ok("tensordict", td)

    # A cu13 NCCL alongside torch's cu12 build makes NCCL initialisation fail.
    if version("nvidia-nccl-cu13") is not None:
        fail("nvidia-nccl-cu13", f"{version('nvidia-nccl-cu13')} is installed; it breaks "
                                 "NCCL init against the cu12 torch. `pip uninstall -y "
                                 "nvidia-nccl-cu13`")
    else:
        ok("nvidia-nccl-cu13", "absent (as required)")

    for d in ("triton", "flash-attn", "tokenizers", "safetensors", "accelerate", "peft",
              "ray", "hydra-core", "omegaconf", "numpy", "pandas", "pyarrow",
              "datasets", "codetiming", "torchdata", "xgrammar",
              "nvidia-nccl-cu12", "nvidia-cudnn-cu12"):
        compare_soft(d)


# ===========================================================================
#  2. the compiled extensions -- importing them is the real test
# ===========================================================================
def check_abi_symbols() -> None:
    """Informational pair of `nm` greps. The import test below is authoritative;
    this one explains a failure when it happens."""
    nm = shutil.which("nm")
    try:
        import torch  # noqa: F401
        tdir = Path(sys.modules["torch"].__file__).parent / "lib" / "libc10_cuda.so"
        import vllm  # noqa: F401
        vdir = Path(sys.modules["vllm"].__file__).parent / "_C.abi3.so"
    except Exception as e:  # noqa: BLE001
        warn("ABI symbols", f"skipped ({type(e).__name__}: {e})")
        return
    if nm is None or not tdir.exists() or not vdir.exists():
        warn("ABI symbols", "skipped (no `nm`, or library not where expected); "
                            "the import checks below still decide")
        return
    # The character class MUST include `_`. The mangled suffix is `...EiPKcS2_ib`;
    # without `_` the match stops at `S2`, which is identical for torch 2.9 and
    # 2.10 -- a check that cannot fail.
    pat = re.compile(r"c10_cuda_check_implementationE[A-Za-z0-9_]*")

    def sym(args: list[str]) -> str:
        try:
            out = subprocess.run([nm, "-D", *args], capture_output=True, text=True,
                                 timeout=60).stdout
        except Exception:  # noqa: BLE001
            return ""
        m = pat.search(out)
        return m.group(0) if m else ""

    t_sym = sym(["--defined-only", str(tdir)])
    v_sym = sym(["-u", str(vdir)])
    if t_sym and t_sym == v_sym:
        ok("ABI symbols", f"torch defines and vllm needs the same symbol (...{t_sym[-6:]})")
    else:
        fail("ABI symbols", f"torch defines '...{t_sym[-8:] or '<none>'}', vllm needs "
                            f"'...{v_sym[-8:] or '<none>'}'. vLLM will fail inside "
                            "KV-cache init")


def check_imports() -> None:
    # Forced, exactly as the launcher forces it: an xformers build that does not
    # match the installed torch must never be selected.
    os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"

    def attempt(label: str, fn) -> None:
        try:
            ok(label, str(fn()))
        except Exception as e:  # noqa: BLE001
            fail(label, f"{type(e).__name__}: {str(e)[:200]}")

    def _vllm():
        import vllm
        import vllm._C  # noqa: F401  the ABI-sensitive part
        from vllm import LLM, SamplingParams  # noqa: F401
        return f"vllm {vllm.__version__} + _C"

    def _flash():
        import flash_attn
        import flash_attn_2_cuda  # noqa: F401  the ABI-sensitive part
        return f"flash_attn {flash_attn.__version__} + flash_attn_2_cuda"

    def _vision2seq():
        from transformers import AutoModelForVision2Seq
        return AutoModelForVision2Seq.__name__

    attempt("import vllm._C", _vllm)
    attempt("import flash_attn_2_cuda", _flash)
    attempt("transformers.AutoModelForVision2Seq", _vision2seq)
    attempt("import ray", lambda: __import__("ray").__version__)


# ===========================================================================
#  3. the vendored trainer must be the one that gets imported
# ===========================================================================
def check_vendored_trainer() -> None:
    """Imported in a CHILD process, with PYTHONPATH set exactly as the launcher
    sets it. An installed verl -- especially an editable install, whose import
    hook can outrank PYTHONPATH -- must not win, or the run silently trains with
    a trainer that has no TrustMOPD weighting in it."""
    if not (VERL_DIR / "verl" / "workers" / "actor" / "mt_opd.py").is_file():
        fail("vendored trainer", "training/verl is missing or incomplete")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(VERL_DIR)
    code = (
        "import verl, verl.workers.actor.mt_opd as m, verl.trainer.main_ppo\n"
        "import verl.trainer.ppo.ray_trainer as rt, inspect\n"
        "need = ('compute_delta_norm','build_power_weights','select_routed_teacher_logprobs')\n"
        "miss = [f for f in need if not hasattr(m, f)]\n"
        "assert not miss, f'mt_opd is missing {miss}'\n"
        "assert 'delta_norm_pow' in inspect.getsource(rt), 'ray_trainer has no delta_norm_pow'\n"
        "print(verl.__file__)\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                           text=True, timeout=600, cwd=str(VERL_DIR))
    except Exception as e:  # noqa: BLE001
        fail("vendored trainer", f"{type(e).__name__}: {e}")
        return
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["<no output>"]
        fail("vendored trainer", f"does not import: {tail[0][:200]}")
        return
    got = Path(r.stdout.strip().splitlines()[-1]).resolve()
    if VERL_DIR.resolve() in got.parents:
        ok("vendored trainer", "training/verl wins on PYTHONPATH and carries the "
                               "TrustMOPD weighting")
    else:
        fail("vendored trainer", "a DIFFERENT verl was imported even with "
                                 "PYTHONPATH=training/verl (an editable install's "
                                 "import hook can do this). Uninstall it or it will "
                                 "silently replace the trainer")


# ===========================================================================
#  4. GPU, driver, CUDA
# ===========================================================================
def _smi(query: str) -> list[str]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        out = subprocess.run([exe, f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def check_gpu() -> None:
    rows = _smi("name,memory.total,driver_version")
    if not rows:
        fail("GPUs", "nvidia-smi not found or reported nothing")
        return
    names = {r.split(",")[0].strip() for r in rows}
    mems = [int(float(r.split(",")[1])) for r in rows]
    drv = rows[0].split(",")[2].strip()
    n = len(rows)
    if n < VERIFIED_HW["n_gpus"]:
        fail("GPU count", f"{n}; the run is data-parallel over exactly 8 GPUs on one node")
    else:
        ok("GPU count", str(n))
    label = ", ".join(sorted(names))
    if names == {VERIFIED_HW["gpu"]} and min(mems) >= VERIFIED_HW["gpu_mem_mib"]:
        ok("GPU model", f"{label}, {min(mems)} MiB")
    elif min(mems) < VERIFIED_HW["gpu_mem_mib"]:
        warn("GPU model", f"{label}, {min(mems)} MiB; verified on {VERIFIED_HW['gpu']} "
                          f"with {VERIFIED_HW['gpu_mem_mib']} MiB -- smaller memory is "
                          "untested")
    else:
        warn("GPU model", f"{label}, {min(mems)} MiB; verified on {VERIFIED_HW['gpu']} "
                          "-- untested")
    if drv == VERIFIED_HW["kernel_driver"]:
        ok("kernel driver", drv)
    else:
        warn("kernel driver", f"{drv}, verified with {VERIFIED_HW['kernel_driver']} -- untested")


def _cuda_driver_api() -> tuple[int, int] | None:
    """Version of the user-mode driver (libcuda) the process actually loads. With
    a forward-compatibility package this is NEWER than the kernel driver."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        v = ctypes.c_int()
        if lib.cuDriverGetVersion(ctypes.byref(v)) != 0:
            return None
        return v.value // 1000, (v.value % 1000) // 10
    except OSError:
        return None


def check_cuda() -> None:
    api = _cuda_driver_api()
    if api is None:
        fail("CUDA driver API", "could not load libcuda.so.1")
    elif api >= VERIFIED_HW["cuda_driver_api"]:
        ok("CUDA driver API", f"{api[0]}.{api[1]}")
    else:
        warn("CUDA driver API", f"{api[0]}.{api[1]}, verified with "
                                f"{VERIFIED_HW['cuda_driver_api'][0]}."
                                f"{VERIFIED_HW['cuda_driver_api'][1]} -- untested with "
                                "torch's cu128 build")
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        fail("torch.cuda", f"cannot import torch: {e}")
        return
    if not torch.cuda.is_available():
        fail("torch.cuda", "torch cannot see CUDA")
        return
    cc = torch.cuda.get_device_capability(0)
    if cc < (8, 0):
        fail("compute capability", f"sm_{cc[0]}{cc[1]}; flash-attn 2 and bf16 training "
                                   "need sm_80 or newer")
    elif cc == VERIFIED_HW["compute_capability"]:
        ok("compute capability", f"sm_{cc[0]}{cc[1]}")
    else:
        warn("compute capability", f"sm_{cc[0]}{cc[1]}, verified on sm_90 -- untested")
    if torch.cuda.is_bf16_supported():
        ok("bf16", "supported")
    else:
        fail("bf16", "not supported; the actor, the teachers and the rollout all run bf16")
    tc = torch.version.cuda or "?"
    (ok if tc == VERIFIED_HW["torch_cuda"] else warn)(
        "torch CUDA runtime", tc if tc == VERIFIED_HW["torch_cuda"]
        else f"{tc}, verified with {VERIFIED_HW['torch_cuda']} -- untested")
    cud = torch.backends.cudnn.version()
    (ok if cud == VERIFIED_HW["cudnn"] else warn)(
        "cuDNN", str(cud) if cud == VERIFIED_HW["cudnn"]
        else f"{cud}, verified with {VERIFIED_HW['cudnn']} -- untested")
    nc = tuple(torch.cuda.nccl.version())
    (ok if nc == VERIFIED_HW["nccl"] else warn)(
        "NCCL", ".".join(map(str, nc)) if nc == VERIFIED_HW["nccl"]
        else f"{'.'.join(map(str, nc))}, verified with "
             f"{'.'.join(map(str, VERIFIED_HW['nccl']))} -- untested")


# ===========================================================================
#  5. the shell this is being run from
# ===========================================================================
def check_shell() -> None:
    """Not an installation problem, but it kills runs: an import hook that
    replaces os.remove is inherited by every Ray worker, and the trainer's
    kernel-cache cleanup then dies inside it during model init."""
    if os.remove.__module__ in ("posix", "nt") or type(os.remove).__name__ == "builtin_function_or_method":
        ok("os.remove", "builtin (no import hook)")
    else:
        warn("os.remove", f"replaced by {os.remove!r}: an import hook is installed "
                          "in this shell. Launch from a plain login shell, or with "
                          "`env -u PYTHONPATH` (train_trustmopd.sh refuses otherwise)")


# ===========================================================================
def main() -> int:
    print("TrustMOPD environment check")
    print(f"  python  {sys.executable}")
    print(f"  system  {platform.platform()}")
    print()
    for fn in (check_python, check_pinned, check_abi_symbols, check_imports,
               check_vendored_trainer, check_gpu, check_cuda, check_shell):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            fail(fn.__name__, f"the check itself crashed: {type(e).__name__}: {e}")

    width = max(len(label) for _, label, _ in results)
    for verdict, label, detail in results:
        print(f"  {verdict:4s}  {label:<{width}}  {detail}")

    fails = [(label, d) for v, label, d in results if v == "FAIL"]
    warns = [label for v, label, _ in results if v == "WARN"]
    print()
    if fails:
        print(f"NOT READY -- {len(fails)} problem(s):")
        for i, (label, d) in enumerate(fails, 1):
            print(f"  {i}. {label}: {d}")
        print("See INSTALL.md.")
        return 1
    if warns:
        print(f"READY, with {len(warns)} difference(s) from the verified environment "
              f"({', '.join(warns)}).")
        print("Nothing known to break; but that combination is UNTESTED.")
    else:
        print("READY -- identical to the environment this repository was verified on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
