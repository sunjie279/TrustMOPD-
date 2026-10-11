"""Where the generator's inputs live.

Every input is resolved HERE, from environment variables that
`prepare_multicap.py` sets, so that no module further down carries an absolute
path. The two inputs are:

    MULTICAP_SOURCE_DIR   a directory holding train.parquet and manifest.json
                          of the public Open-MOPD-Data `rl_prompt_mix` prompt
                          pool (86931 rows). Downloaded by the entry script.
    MULTICAP_TOKENIZER    a MixSFT checkpoint or Hugging Face repo id. Used ONLY
                          to count prompt tokens for the length filter; no
                          weights are loaded.

Both are required rather than defaulted: a default would hardcode one machine's
layout into the repository, and a wrong-but-present path would silently produce a
different dataset instead of an error.
"""
from __future__ import annotations

import os

_MISSING = ("{name} is not set. Run the generator through prepare_multicap.py, "
            "which resolves the inputs and sets it.")


def _require(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise SystemExit(_MISSING.format(name=name))
    return v


def source_dir() -> str:
    return _require("MULTICAP_SOURCE_DIR")


def source_parquet() -> str:
    return os.path.join(source_dir(), "train.parquet")


def source_manifest() -> str:
    """The pool's own manifest. `rows_per_domain` in it defines the capability
    shares the built set is matched to, so it is an input, not documentation."""
    return os.path.join(source_dir(), "manifest.json")


def tokenizer() -> str:
    return _require("MULTICAP_TOKENIZER")


def tokenizer_revision() -> str | None:
    """Set when the tokenizer is a Hugging Face repo id; None for a local dir."""
    return os.environ.get("MULTICAP_TOKENIZER_REVISION") or None


def blocklist_json() -> str:
    """Hashed eval problems, for decontamination. Shipped in config/."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "config", "eval_blocklist.json")
