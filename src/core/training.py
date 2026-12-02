"""The two fine-tuning methods of chapter 1, with the hyperparameters of the essay, and the two-stage sequence.

Both methods see the same demonstrations and the same optimizer settings, so the only difference
between two runs is the method:

- SFT: cross entropy on the golden demonstration, completion tokens only (TRL's SFTTrainer).
- SDFT (self distill learning): the student samples an answer from the plain prompt, and the teacher,
  the same model with the demonstration in its prompt, scores it token by token; the loss is the
  per-token forward KL over the full vocabulary, and the teacher is an EMA of the student
  (alpha = 0.01, every step). The trainer is the authors' own (`core.sdft`).

`run_sequence` trains tool use and then science, each stage starting from the previous one's output.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import data


@dataclass
class Hyperparameters:
    """The essay's table (chapter 1); every run of both methods used these"""

    learning_rate: float = 5e-5
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    num_train_epochs: int = 2
    prompts_per_step: int = 32
    weight_decay: float = 0.0
    max_prompt_length: int = 2048
    max_completion_length: int = 1024
    max_grad_norm: float = 1.0
    seed: int = 42
    # Speed knobs, none of which changes the update: micro_batch x accumulation is still prompts_per_step.
    micro_batch: int = 1
    gradient_checkpointing: bool = False
    save_steps: int = 10 ** 9          # only the final model unless lowered
    max_steps: int = -1                # set > 0 for a smoke test
    report_to: str = "none"
    # SDFT only
    ema_alpha: float = 0.01
    vllm_gpu_memory_utilization: float = 0.15
    extra: Dict = field(default_factory=dict)

    def accumulation(self) -> int:
        if self.prompts_per_step % self.micro_batch:
            raise ValueError("prompts_per_step must be a multiple of micro_batch")
        return self.prompts_per_step // self.micro_batch


def _common(hp: Hyperparameters, output_dir: str) -> dict:
    return dict(
        seed=hp.seed, learning_rate=hp.learning_rate, warmup_ratio=hp.warmup_ratio,
        lr_scheduler_type=hp.lr_scheduler_type, weight_decay=hp.weight_decay, logging_steps=1, bf16=True,
        per_device_train_batch_size=hp.micro_batch, gradient_accumulation_steps=hp.accumulation(),
        num_train_epochs=hp.num_train_epochs, max_steps=hp.max_steps,
        gradient_checkpointing=hp.gradient_checkpointing, save_steps=hp.save_steps,
        max_grad_norm=hp.max_grad_norm, report_to=hp.report_to, output_dir=output_dir, **hp.extra,
    )


def train_sft(start: str, task: str, output_dir: str, hp: Optional[Hyperparameters] = None,
              subfolder: Optional[str] = None) -> str:
    """One SFT stage on `task` from `start` (a hub id or a local folder); returns the output folder"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    hp = hp or Hyperparameters()
    kwargs = {"subfolder": subfolder} if subfolder else {}
    model = AutoModelForCausalLM.from_pretrained(start, dtype=torch.bfloat16, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(start, **kwargs)
    config = SFTConfig(**_common(hp, output_dir), completion_only_loss=True,
                       max_length=hp.max_prompt_length + hp.max_completion_length)
    trainer = SFTTrainer(model=model, args=config, train_dataset=data.sft_dataset(task, hp.seed),
                         processing_class=tokenizer)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir


def _has_vllm() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except ImportError:
        return False


def train_sdft(start: str, task: str, output_dir: str, hp: Optional[Hyperparameters] = None,
               subfolder: Optional[str] = None, use_vllm: Optional[bool] = None) -> str:
    """One SDFT stage on `task` from `start`; saves the student and, under `teacher/`, the EMA teacher"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .sdft import DistilConfig, DistilTrainer

    hp = hp or Hyperparameters()
    use_vllm = _has_vllm() if use_vllm is None else use_vllm
    # On the GB10 (sm_121) Triton's bundled ptxas does not know the arch and torch.compile inside vLLM
    # fails; the system CUDA 13 ptxas does.
    if use_vllm and Path("/usr/local/cuda/bin/ptxas").exists():
        os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
    kwargs = {"subfolder": subfolder} if subfolder else {}
    model = AutoModelForCausalLM.from_pretrained(start, dtype=torch.bfloat16, **kwargs)
    teacher = AutoModelForCausalLM.from_pretrained(start, dtype=torch.bfloat16, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(start, **kwargs)
    vllm = dict(use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=1,
                vllm_gpu_memory_utilization=hp.vllm_gpu_memory_utilization, vllm_enable_sleep_mode=False,
                vllm_importance_sampling_correction=True) if use_vllm else dict(use_vllm=False)
    config = DistilConfig(
        **_common(hp, output_dir), **vllm,
        max_prompt_length=hp.max_prompt_length, max_completion_length=hp.max_completion_length,
        num_iterations=1, num_generations=1, log_completions=False,
        sync_ref_model=True, ref_model_sync_steps=1, ref_model_mixup_alpha=hp.ema_alpha,
        num_loss_tokens_to_skip=3,
    )
    trainer = DistilTrainer(model=model, ref_model=teacher, args=config,
                            train_dataset=data.sdft_dataset(task, hp.seed), processing_class=tokenizer)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    # The EMA teacher trails the student, so "the model after SDFT" is two weight sets; keep both.
    ema = trainer.accelerator.unwrap_model(trainer.ref_model)
    ema.save_pretrained(os.path.join(output_dir, "teacher"))
    tokenizer.save_pretrained(os.path.join(output_dir, "teacher"))
    # The colocated vLLM engine and both models outlive train() and hold most of the (unified) GPU
    # memory, so a later vLLM in the same process, an evaluation or the next stage, could not start.
    import gc

    if getattr(trainer, "llm", None) is not None:
        trainer.llm.llm_engine.engine_core.shutdown()
        trainer.llm = None
    del trainer, model, teacher, ema
    gc.collect()
    torch.cuda.empty_cache()
    return output_dir


TRAINERS = {"sft": train_sft, "sdft": train_sdft}


def run_sequence(method: str, root: str | Path = "runs", start: str = "Qwen/Qwen3-0.6B",
                 tasks: List[str] = ("tooluse", "science"), hp: Optional[Hyperparameters] = None) -> Dict[str, str]:
    """Train the stages in order, each from the previous output; returns {task: output folder}

    Folders are `<root>/<method>/<i>-<task>`, so `runs/sft/2-science` is SFT after tool use -> science,
    the same naming as the Hub folders (`sft/science`).
    """
    if method not in TRAINERS:
        raise ValueError(f"method is one of {list(TRAINERS)}, got {method!r}")
    outputs, previous = {}, start
    for i, task in enumerate(tasks, start=1):
        out = str(Path(root) / method / f"{i}-{task}")
        print(f">>> {method} stage {i}: {task}  from {previous}  ->  {out}")
        TRAINERS[method](previous, task, out, hp)
        outputs[task], previous = out, out
    return outputs


def describe(hp: Optional[Hyperparameters] = None) -> Dict:
    return asdict(hp or Hyperparameters())
