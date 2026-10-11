#!/usr/bin/env python3
"""prepare_multicap.py -- generate the MultiCap dataset from the public release.

    python3 prepare_multicap.py --out DIR
    python3 prepare_multicap.py --out DIR --source-parquet FILE --tokenizer DIR

MultiCap is NOT used by the training in this repository, which trains SingleCap
(see prepare_singlecap.py and README section 1). It is provided so the six-class
dataset can be regenerated.

WHAT MULTICAP IS
  7458 prompts -- 116 steps at batch 64, the same budget as SingleCap -- in six
  capability classes, three single and three combined:

      math 256    code 256    if 1579    math_if 2131    code_if 2980    math_code 256

  Every problem comes from the public `rl_prompt_mix` pool of
  BytedTsinghua-SIA/Open-MOPD-Data, the same pool SingleCap is drawn from. The
  IF constraints on the combined rows are SYNTHESISED with the official
  checker registry (datagen/third_party/verifiable-instructions), not copied
  from anywhere.

HOW IT IS BUILT -- two stages, one command
  Stage 1 builds a three-class intermediate (math_if / code_if / if) at the
  pool's own capability shares. Stage 2 builds the six-class set, REUSING stage
  1's problems wherever it can (6498 of 7458 rows) and drawing 960 further pure
  IF rows from the pool.

  Stage 2 needs stage 1's problem selection as an input: that is how MultiCap
  reuses the same problems, arranged into six classes.
  The intermediate is written to a temporary directory and deleted, so only
  MultiCap remains. Pass --keep-intermediate to inspect it.

  Both stages take fixed seeds (20260831 and 20260914). With the library
  versions in INSTALL.md this reproduces the dataset byte for byte; the
  acceptance check below is on the six class counts.

DECONTAMINATION
  Problems that appear in any of thirteen evaluation sets are removed from the
  pool before selection. The benchmarks themselves are not shipped -- 
  config/eval_blocklist.json carries a one-way hash of each normalised problem
  statement, which makes the filter's decision identical without
  redistributing any benchmark's content. See datagen/eval_blocklist.py.

  Downloads are anonymous: no Hugging Face token is sent even if one is stored.
  https_proxy / HTTPS_PROXY are honoured.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATAGEN = ROOT / "datagen"
PINS = ROOT / "config" / "assets.json"

# The MultiCap composition. Asserted, not printed: a build that silently comes
# out with a different mix is the failure worth catching, and every downstream
# number would inherit it.
WANT_COUNTS = {"math": 256, "code": 256, "if": 1579,
               "math_if": 2131, "code_if": 2980, "math_code": 256}
WANT_ROWS = 7458
BATCH = 64

STAGE1_SEED = 20260831
STAGE2_SEED = 20260914
N_NEW = 256           # rows for EACH of pure math / pure code / math_code
MAX_PROMPT_TOKENS = 4096


def say(msg: str) -> None:
    print(f"[multicap] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"[multicap] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def get_source_dir(src: dict, given: Path | None, cache: Path) -> Path:
    """The pool directory: train.parquet + manifest.json, both required.

    The manifest is an INPUT, not documentation: its `rows_per_domain` defines
    the capability shares the six classes are matched to.
    """
    if given is not None:
        d = given.parent if given.is_file() else given
        say(f"source: {d}")
    else:
        d = cache / os.path.dirname(src["file"])
        parquet = cache / src["file"]
        if not (parquet.is_file() and parquet.stat().st_size == src["size"]):
            from huggingface_hub import hf_hub_download

            say(f"source: downloading {src['repo']}@{src['revision'][:12]} "
                f"({src['size'] / 1e6:.0f} MB)")
            try:
                for fn in (src["file"], os.path.join(os.path.dirname(src["file"]),
                                                     "manifest.json")):
                    hf_hub_download(repo_id=src["repo"], repo_type=src["repo_type"],
                                    revision=src["revision"], filename=fn,
                                    local_dir=str(cache), token=False)
            except Exception as e:  # noqa: BLE001
                die(f"download failed: {type(e).__name__}: {e}\n"
                    "  If HF_ENDPOINT points at a mirror that lacks this repository, unset it.")
    parquet, manifest = d / "train.parquet", d / "manifest.json"
    if not parquet.is_file():
        die(f"no train.parquet in {d}")
    if not manifest.is_file():
        die(f"no manifest.json in {d}. It is an input: the capability shares "
            f"are read from its rows_per_domain.")
    if parquet.stat().st_size != src["size"]:
        die(f"{parquet} is {parquet.stat().st_size} bytes, the pinned file is {src['size']}")
    if sha256_file(parquet) != src["sha256"]:
        die(f"{parquet} is not the pinned release (sha256 differs)")
    say("source: size and sha256 match the pinned release")
    return d


def counts_of(parquet: Path) -> dict[str, int]:
    import pandas as pd

    return dict(collections.Counter(pd.read_parquet(parquet, columns=["domain"])["domain"]))


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate MultiCap (six capability classes) from the public Open-MOPD-Data release.")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--source-parquet", type=Path,
                    help="a local rl_prompt_mix/train.parquet (its manifest.json must sit beside it)")
    ap.add_argument("--tokenizer", type=Path,
                    help="a local MixSFT directory (default: the pinned Hugging Face commit)")
    ap.add_argument("--cache", type=Path, help="download cache (default: OUT/_cache)")
    ap.add_argument("--keep-intermediate", action="store_true",
                    help="keep stage 1's output instead of deleting it")
    ap.add_argument("--no-verify", action="store_true",
                    help="write the result even if the class counts differ")
    a = ap.parse_args()

    pins = json.loads(PINS.read_text())
    out = a.out.resolve()
    source_dir = get_source_dir(pins["singlecap"]["source"], a.source_parquet,
                                (a.cache or out / "_cache").resolve())

    # Resolved here and passed down the environment, so that no module inside
    # datagen/ carries an absolute path of its own (datagen/paths.py).
    os.environ["MULTICAP_SOURCE_DIR"] = str(source_dir)
    if a.tokenizer:
        os.environ["MULTICAP_TOKENIZER"] = str(a.tokenizer)
        os.environ.pop("MULTICAP_TOKENIZER_REVISION", None)
    else:
        # Only the tokenizer files are fetched, never the weights. Pinned by
        # commit for the same reason the pool is: the chat template decides
        # which prompts the length filter removes, so a changed template is a
        # changed dataset.
        os.environ["MULTICAP_TOKENIZER"] = pins["models"]["MixSFT"]["repo"]
        os.environ["MULTICAP_TOKENIZER_REVISION"] = pins["models"]["MixSFT"]["revision"]
    say(f"tokenizer: {os.environ['MULTICAP_TOKENIZER']} (tokenizer files only, no weights)")

    # datagen/ is put on sys.path rather than imported as a package: its modules
    # import each other by plain name.
    sys.path.insert(0, str(DATAGEN))
    import stage1_source_set  # noqa: E402
    import stage2_multicap      # noqa: E402

    work = Path(tempfile.mkdtemp(prefix="multicap_stage1_", dir=str(out.parent)
                                 if out.parent.exists() else None))
    stage1_dir = work / "stage1"
    try:
        say("=" * 62)
        say(f"STAGE 1/2  three-class source set (seed {STAGE1_SEED})")
        say("=" * 62)
        rc = stage1_source_set.build(
            "A", WANT_ROWS, BATCH, MAX_PROMPT_TOKENS, STAGE1_SEED,
            "full", 0, str(stage1_dir))
        if rc != 0:
            die("stage 1 did not pass its own checks; stopping before stage 2.")

        say("=" * 62)
        say(f"STAGE 2/2  six-class MultiCap (seed {STAGE2_SEED})")
        say("=" * 62)
        rc = stage2_multicap.build(
            WANT_ROWS, N_NEW, BATCH, MAX_PROMPT_TOKENS, STAGE2_SEED,
            str(out), name="MultiCap",
            source_from=str(stage1_dir / "train.parquet"))
        if rc != 0:
            die("stage 2 did not pass its own checks.")
    finally:
        if a.keep_intermediate and stage1_dir.exists():
            keep = out / "_stage1"
            shutil.rmtree(keep, ignore_errors=True)
            keep.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(stage1_dir), str(keep))
            say(f"kept the stage-1 intermediate at {keep}")
        shutil.rmtree(work, ignore_errors=True)

    got = counts_of(out / "train.parquet")
    say("")
    say(f"{'class':12}{'built':>8}{'expected':>10}")
    ok = True
    for k in ("math", "code", "if", "math_if", "code_if", "math_code"):
        match = got.get(k) == WANT_COUNTS[k]
        ok &= match
        say(f"{k:12}{got.get(k, 0):>8}{WANT_COUNTS[k]:>10}   {'ok' if match else 'MISMATCH'}")
    total = sum(got.values())
    say(f"{'TOTAL':12}{total:>8}{WANT_ROWS:>10}   "
        f"{'ok' if total == WANT_ROWS else 'MISMATCH'}")
    if not (ok and total == WANT_ROWS):
        if not a.no_verify:
            die("the six class counts do not match the MultiCap composition.\n"
                "  Most likely a library differs from INSTALL.md. The output was\n"
                "  left in place for inspection; use --no-verify to accept it.")
        say("WARNING: accepted despite mismatched counts (--no-verify)")
    else:
        say("")
        say(f"MultiCap written to {out}: {total} rows / {total // BATCH} steps, "
            f"six classes as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
