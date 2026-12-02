"""Where every artifact of the essay lives on the Hugging Face Hub, and how to read or write it.

Everything is in one model repo, one folder per artifact:

    lgmc/mechanistic-analysis-of-forgetting
    ├── sft/tooluse/             SFT after the tool use stage
    ├── sft/science/             SFT after the science stage (tool use -> science)
    ├── sdft/tooluse/            SDFT (self distill learning) after the tool use stage
    ├── sdft/tooluse/teacher/    its EMA teacher at the end of the stage
    ├── sdft/science/            SDFT after the science stage
    ├── sdft/science/teacher/
    ├── crosscoders/joint-layer22/   the joint BatchTopK crosscoder over the five checkpoints
    │   └── latents/             its autointerp cache, latent report and labels (once made)
    ├── crosscoders/deprecated-joint-layer22-randomsplit/
    │   └── latents/             an earlier crosscoder, over fine-tunes with a random tool use split
    │                            (not the essay's checkpoints), and its 2,044 labels
    └── data/                    the splits and the saved evaluation answers

The base model is `Qwen/Qwen3-0.6B` itself. A checkpoint is named by a short key ("base",
"sft-tooluse", ...) everywhere in `core`, and `checkpoint(key)` turns it into what
`from_pretrained` needs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

REPO_ID = os.environ.get("FORGETTING_REPO", "lgmc/mechanistic-analysis-of-forgetting")
BASE_MODEL = "Qwen/Qwen3-0.6B"

# The five checkpoints the crosscoder reads, in its slot order: base, then each method's two stages.
CHECKPOINTS = {
    "base": None,
    "sft-tooluse": "sft/tooluse",
    "sft-science": "sft/science",
    "sdft-tooluse": "sdft/tooluse",
    "sdft-science": "sdft/science",
}
SLOTS = list(CHECKPOINTS)
CROSSCODER = "crosscoders/joint-layer22"
# An earlier joint crosscoder with the same recipe, over the first fine-tunes, whose tool use split was random
# rather than by API. Those checkpoints are not in the repo; it is kept because its latents are labelled.
DEPRECATED_CROSSCODER = "crosscoders/deprecated-joint-layer22-randomsplit"
LATENTS = "latents"   # subfolder of a crosscoder: cache/, latents.json, labels.jsonl, labels-skipped.json
DATA = "data"


@dataclass(frozen=True)
class Checkpoint:
    """What `from_pretrained` needs for one checkpoint: a repo (or local path) and an optional subfolder"""

    key: str
    repo: str
    subfolder: Optional[str] = None

    def kwargs(self) -> dict:
        return {"subfolder": self.subfolder} if self.subfolder else {}


def checkpoint(key: str, local: Optional[str | Path] = None) -> Checkpoint:
    """A checkpoint by key, from the Hub, or from `local` (a folder) when it is given"""
    if local is not None:
        return Checkpoint(key, str(local))
    if key == "base":
        return Checkpoint(key, BASE_MODEL)
    if key.endswith("-teacher"):
        return Checkpoint(key, REPO_ID, CHECKPOINTS[key.removesuffix("-teacher")] + "/teacher")
    if key not in CHECKPOINTS:
        raise KeyError(f"unknown checkpoint {key!r}; one of {SLOTS} (or '<key>-teacher' for SDFT)")
    return Checkpoint(key, REPO_ID, CHECKPOINTS[key])


def load_model(key: str, local: Optional[str | Path] = None, device: Optional[str] = None, dtype=None):
    """A checkpoint as a causal LM in bf16, on the GPU when there is one, in eval mode"""
    import torch
    from transformers import AutoModelForCausalLM

    ckpt = checkpoint(key, local)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(ckpt.repo, dtype=dtype or torch.bfloat16, **ckpt.kwargs())
    return model.to(device).eval()


def load_tokenizer(key: str = "base", local: Optional[str | Path] = None, **kwargs):
    from transformers import AutoTokenizer

    ckpt = checkpoint(key, local)
    return AutoTokenizer.from_pretrained(ckpt.repo, **ckpt.kwargs(), **kwargs)


def download(folder: str, repo_id: str = REPO_ID, files: Optional[Iterable[str]] = None) -> Path:
    """One folder of the repo (or only `files` of it, glob patterns), downloaded and cached; returns its local path"""
    from huggingface_hub import snapshot_download

    patterns = [f"{folder}/{name}" for name in files] if files is not None else [f"{folder}/*"]
    root = snapshot_download(repo_id, allow_patterns=patterns)
    return Path(root) / folder


def crosscoder(folder: str = CROSSCODER, repo_id: str = REPO_ID) -> Path:
    """A crosscoder's weights and config, without its `latents/`; pass the result to `Crosscoder.load`"""
    return download(folder, repo_id, files=("crosscoder.safetensors", "config.json", "training.json"))


def latents(folder: str = CROSSCODER, cache: bool = False, repo_id: str = REPO_ID) -> Path:
    """A crosscoder's `latents/`: the report and the labels, and with `cache` the autointerp cache too"""
    files = ["latents.json", "labels.jsonl", "labels-skipped.json"] + (["cache/*"] if cache else [])
    return download(f"{folder}/{LATENTS}", repo_id, files=files)


def exists(path: str, repo_id: str = REPO_ID) -> bool:
    from huggingface_hub import file_exists

    return file_exists(repo_id, path)


def data_file(name: str, repo_id: str = REPO_ID) -> Path:
    """One file under `data/` of the repo, downloaded (and cached)"""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, f"{DATA}/{name}"))


def create_repo(repo_id: str = REPO_ID, private: bool = False) -> str:
    from huggingface_hub import create_repo as _create

    return _create(repo_id, repo_type="model", private=private, exist_ok=True).repo_id


def upload_folder(local: str | Path, path_in_repo: str, repo_id: str = REPO_ID,
                  ignore: Iterable[str] = ("checkpoint-*", "checkpoint-*/**", "training_args.bin", "teacher/**",
                                           "README.md"),
                  message: Optional[str] = None) -> None:
    """Upload a local folder to `path_in_repo`, leaving intermediate checkpoints and trainer state out by default"""
    from huggingface_hub import upload_folder as _upload

    _upload(repo_id=repo_id, folder_path=str(local), path_in_repo=path_in_repo,
            ignore_patterns=list(ignore), commit_message=message or f"Upload {path_in_repo}")


def upload_model(local: str | Path, key: str, repo_id: str = REPO_ID, with_teacher: bool = True) -> None:
    """Upload a trained stage (and, for SDFT, its EMA teacher) to the folder its key names"""
    local = Path(local)
    upload_folder(local, CHECKPOINTS[key], repo_id)
    if with_teacher and (local / "teacher").is_dir():
        upload_folder(local / "teacher", CHECKPOINTS[key] + "/teacher", repo_id, ignore=("README.md",))
