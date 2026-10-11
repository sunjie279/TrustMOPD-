#!/usr/bin/env python3
"""prepare_singlecap.py -- generate the SingleCap training set from the public release.

    python3 prepare_singlecap.py --out DIR
    python3 prepare_singlecap.py --out DIR --source-parquet FILE --tokenizer DIR

Writes DIR/train.parquet and DIR/manifest.json; then point data/ at DIR:

    DATA_SRC=DIR MODELS_DIR=... bash setup_links.sh

HOW SINGLECAP IS MADE
  Source: rl_prompt_mix/train.parquet of BytedTsinghua-SIA/Open-MOPD-Data, at
  the commit pinned in config/assets.json (86931 single-capability prompts:
  if 45347 / code 23667 / math 17917). Four deterministic steps:

    1. LENGTH FILTER. Drop prompts longer than 4096 tokens, counted exactly as
       the trainer counts them (MixSFT's chat template, generation prompt on).
       Done BEFORE sampling so that every sampled row survives the trainer's own
       filter and the step count is exactly 116.
    2. DEDUPLICATE on the prompt messages, keeping the first occurrence. The
       release contains repeated prompts; a repeat spends rollout budget twice
       on the same gradient.
    3. STRATIFIED SAMPLE of 7458 rows (= 116 steps x 64) at the pool's own
       capability ratio, largest-remainder rounding, with
       numpy.random.default_rng(seed) drawing within each capability.
    4. SHUFFLE the result with DataFrame.sample(frac=1, random_state=seed).

  Each row is kept as released, plus two fields in `extra_info`: `domain` (a
  copy of the row's own top-level `domain`) and `reward_kind = "none"` (no
  rule-based verifier is used; see README section 6).

  seed = 42 gives the set this repository trains on. The result is checked
  against that file's content digest and Arrow schema (config/assets.json); on
  a mismatch nothing is written unless --no-verify is given. A mismatch means
  a library computes something differently -- most likely numpy's sampler, or
  the tokenizer / chat template changing which prompts pass the length filter.
  The versions this was verified with are in INSTALL.md.

  Downloads are anonymous: no Hugging Face token is sent even if one is stored.
  https_proxy / HTTPS_PROXY are honoured.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = ROOT / "config" / "assets.json"

ROWS = 7458
BATCH = 64
MAX_PROMPT_TOKENS = 4096
DEFAULT_SEED = 42

# List-valued extra_info fields. pandas hands them back as numpy arrays, which
# would be written with a different Arrow type unless turned back into lists.
_LIST_FIELDS = ("instruction_id_list", "instruction_kwargs_json", "constraint_desc")


def say(msg: str) -> None:
    print(f"[singlecap] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"[singlecap] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


# ---------------------------------------------------------------------------
#  inputs
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def get_source(src: dict, given: Path | None, cache: Path) -> Path:
    if given is not None:
        path = given
        say(f"source: {path}")
    else:
        path = cache / src["file"]
        if not (path.is_file() and path.stat().st_size == src["size"]):
            from huggingface_hub import hf_hub_download

            say(f"source: downloading {src['repo']}@{src['revision'][:12]}:{src['file']} "
                f"({src['size'] / 1e6:.0f} MB)")
            try:
                hf_hub_download(repo_id=src["repo"], repo_type=src["repo_type"],
                                revision=src["revision"], filename=src["file"],
                                local_dir=str(cache), token=False)
            except Exception as e:  # noqa: BLE001
                die(f"download failed: {type(e).__name__}: {e}\n"
                    "  If HF_ENDPOINT points at a mirror that lacks this repository, unset it.")
    if not path.is_file():
        die(f"source parquet not found: {path}")
    if path.stat().st_size != src["size"]:
        die(f"{path} is {path.stat().st_size} bytes, the pinned file is {src['size']}")
    if sha256_file(path) != src["sha256"]:
        die(f"{path} is not the pinned release (sha256 differs)")
    say("source: size and sha256 match the pinned release")
    return path


def load_tokenizer(local: Path | None, pin: dict):
    """MixSFT's tokenizer: the length filter must count tokens with the same
    chat template the trainer uses, or rows could pass here and be dropped at
    load time, silently lowering the step count."""
    from transformers import AutoTokenizer

    if local is not None:
        say(f"tokenizer: {local}")
        return AutoTokenizer.from_pretrained(str(local))
    say(f"tokenizer: {pin['repo']}@{pin['revision'][:12]} (tokenizer files only)")
    return AutoTokenizer.from_pretrained(pin["repo"], revision=pin["revision"], token=False)


def prompt_tokens(messages, tokenizer) -> int:
    """Prompt length exactly as the trainer's RLHFDataset counts it.

    The return type of apply_chat_template(tokenize=True) is version-dependent:
    on transformers 5.x it is a BatchEncoding, whose len() counts its KEYS (2),
    which would make the length filter pass every row. Hence the explicit
    extraction and the sanity assertion.
    """
    out = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(out, "input_ids"):
        ids = out.input_ids
    elif isinstance(out, dict):
        ids = out["input_ids"]
    else:
        ids = out
    if len(ids) and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    n = len(ids)
    assert n > 8, f"a chat prompt tokenised to {n} tokens; ids were not extracted correctly"
    return n


# ---------------------------------------------------------------------------
#  generation
# ---------------------------------------------------------------------------
def generate(source: Path, tokenizer, seed: int):
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(source)
    total = len(df)
    say(f"pool: {total} rows  {dict(collections.Counter(df['domain']))}")

    # 1. length filter
    lens = np.array([prompt_tokens([dict(m) for m in p], tokenizer) for p in df["prompt"]])
    keep = lens <= MAX_PROMPT_TOKENS
    say(f"1. length filter ({MAX_PROMPT_TOKENS} tokens): dropped {int((~keep).sum())}")
    df = df[keep].reset_index(drop=True)

    # 2. deduplicate on the prompt messages, first occurrence kept
    key = df["prompt"].map(lambda p: json.dumps([dict(m) for m in p], sort_keys=True))
    dup = key.duplicated(keep="first")
    say(f"2. deduplicate: removed {int(dup.sum())}")
    df = df[~dup].reset_index(drop=True)
    counts = collections.Counter(df["domain"])

    # 3. stratified sample at the pool's own ratio, largest-remainder rounding
    frac = {d: c / len(df) for d, c in counts.items()}
    alloc = {d: int(ROWS * f) for d, f in frac.items()}
    rem = ROWS - sum(alloc.values())
    for d, _ in sorted(frac.items(), key=lambda kv: -(ROWS * kv[1] % 1)):
        if rem <= 0:
            break
        alloc[d] += 1
        rem -= 1
    for d, k in alloc.items():
        if k > counts[d]:
            die(f"capability {d}: need {k} rows, only {counts[d]} available")
    say(f"3. stratified sample (seed {seed}): {dict(sorted(alloc.items()))}")

    rng = np.random.default_rng(seed)
    picked = []
    for dom, k in sorted(alloc.items()):
        sub = df[df["domain"] == dom]
        idx = rng.choice(sub.index.to_numpy(), size=k, replace=False)
        picked.append(sub.loc[sorted(idx)])

    # 4. shuffle
    out = pd.concat(picked).reset_index(drop=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    say("4. shuffled")

    rows = []
    for _, r in out.iterrows():
        ei = dict(r["extra_info"])
        for k in _LIST_FIELDS:
            if ei.get(k) is not None:
                ei[k] = list(ei[k])
        ei["domain"] = str(r["domain"])
        ei["reward_kind"] = "none"
        rows.append({
            "data_source": r["data_source"],
            "prompt": [dict(m) for m in r["prompt"]],
            "ability": r["ability"],
            "reward_model": dict(r["reward_model"]),
            # Top level AND inside extra_info: the trainer's dataset promotes
            # only top-level columns into the batch, which is where the
            # multi-teacher path reads `domain` from.
            "domain": str(r["domain"]),
            "extra_info": ei,
        })
    return rows, total


# ---------------------------------------------------------------------------
#  verification
# ---------------------------------------------------------------------------
def _drop_none(x):
    """Arrow struct columns carry the union of all keys, absent ones as None;
    drop them so the digest measures content, not how the struct was typed."""
    if isinstance(x, dict):
        return {k: _drop_none(v) for k, v in x.items() if v is not None}
    if isinstance(x, list):
        return [_drop_none(v) for v in x]
    return x


def content_digest(parquet: Path) -> tuple[str, int]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet)
    h = hashlib.sha256()
    for row in table.to_pylist():
        h.update(json.dumps(_drop_none(row), sort_keys=True, ensure_ascii=False,
                            separators=(",", ":"), default=str).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest(), table.num_rows


def schema_digest(parquet: Path) -> str:
    """The Arrow schema minus its key-value metadata (which records the writing
    pandas version and so differs between machines)."""
    import pyarrow.parquet as pq

    return hashlib.sha256(pq.read_schema(parquet).remove_metadata().to_string()
                          .encode("utf-8")).hexdigest()


def check(parquet: Path, spec: dict) -> list[str]:
    problems = []
    digest, n = content_digest(parquet)
    if n != spec["n_rows"] or digest != spec["content_sha256"]:
        problems.append(f"content digest {digest[:16]}... ({n} rows) differs from the "
                        f"expected {spec['content_sha256'][:16]}...")
    if schema_digest(parquet) != spec["schema_sha256"]:
        problems.append("Arrow schema differs from the expected one")
    return problems


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Generate SingleCap from the public Open-MOPD-Data release.")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"sampling seed (default {DEFAULT_SEED}: this repository's data)")
    ap.add_argument("--source-parquet", type=Path,
                    help="a local copy of rl_prompt_mix/train.parquet (still sha256-checked)")
    ap.add_argument("--tokenizer", type=Path,
                    help="a local MixSFT directory (default: the pinned Hugging Face commit)")
    ap.add_argument("--cache", type=Path, help="download cache (default: OUT/_cache)")
    ap.add_argument("--no-verify", action="store_true",
                    help="write the result even if it differs from the expected data")
    a = ap.parse_args()

    pins = json.loads(PINS.read_text())
    spec = pins["singlecap"]
    out = a.out.resolve()

    source = get_source(spec["source"], a.source_parquet, (a.cache or out / "_cache").resolve())
    tokenizer = load_tokenizer(a.tokenizer, pins["models"]["MixSFT"])
    rows, total = generate(source, tokenizer, a.seed)

    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "train.parquet.partial"
    pd.DataFrame(rows).to_parquet(tmp, index=False)

    problems = check(tmp, spec)
    if a.seed == DEFAULT_SEED:
        if problems and not a.no_verify:
            tmp.unlink(missing_ok=True)
            for p in problems:
                say(f"  BAD  {p}")
            die("the generated set is not the expected data, so nothing was written.\n"
                "  Most likely a library differs from INSTALL.md (numpy's sampler, or the\n"
                "  tokenizer / chat template changing which prompts pass the length filter).\n"
                "  Use --no-verify to keep it anyway; the run is then not this one.")
        verified = not problems
    else:
        verified = False
    tmp.replace(out / "train.parquet")

    src = spec["source"]
    manifest = {
        "name": "SingleCap",
        "rows": len(rows),
        "batch_size": BATCH,
        "steps_per_epoch": len(rows) // BATCH,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "domain_counts": dict(collections.Counter(r["domain"] for r in rows)),
        "data_source_counts": dict(collections.Counter(r["data_source"] for r in rows)),
        "reward_kind_counts": dict(collections.Counter(r["extra_info"]["reward_kind"] for r in rows)),
        "source": {k: src[k] for k in ("repo", "repo_type", "revision", "file", "sha256")},
        "source_rows": total,
        "sample_seed": a.seed,
        "generation": ("length filter (<= 4096 prompt tokens, MixSFT chat template) -> "
                       "deduplicate on prompt -> stratified sample at the pool's ratio "
                       "(numpy default_rng(seed)) -> shuffle (random_state=seed)"),
        "added_fields": ["extra_info.domain (= top-level domain)",
                         "extra_info.reward_kind = 'none'"],
        "matches_reported_run": verified,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    say(f"wrote {len(rows)} rows / {len(rows) // BATCH} steps to {out}")
    if a.seed != DEFAULT_SEED:
        say(f"seed {a.seed} is not the pinned seed ({DEFAULT_SEED}): a different sample.")
    elif verified:
        say("identical to the dataset this repository trains on (content and schema)")
    else:
        say("WARNING: differs from the expected data (--no-verify)")
    say(f"next:  DATA_SRC={out} MODELS_DIR=<dir> bash setup_links.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
