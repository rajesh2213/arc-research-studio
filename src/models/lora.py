from __future__ import annotations

from peft import LoraConfig, get_peft_model
from peft.utils import TaskType
from transformers import PreTrainedModel

DEFAULT_BERT_TARGET_MODULES = ("query", "key", "value", "dense")
DEFAULT_CAUSAL_LM_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def create_lora_config(
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    target_modules: tuple[str, ...] | list[str] = DEFAULT_BERT_TARGET_MODULES,
    task_type: TaskType | str = TaskType.SEQ_CLS,
    modules_to_save: list[str] | None = None,
) -> LoraConfig:

    if modules_to_save is None and task_type in (TaskType.SEQ_CLS, "SEQ_CLS"):
        modules_to_save = ["classifier"]

    kwargs: dict = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules": list(target_modules),
        "task_type": task_type,
        "bias": "none",
    }
    if modules_to_save:
        kwargs["modules_to_save"] = modules_to_save
    return LoraConfig(**kwargs)


def apply_lora(model: PreTrainedModel, config: LoraConfig) -> PreTrainedModel:
    return get_peft_model(model, config)


def count_parameters(model: PreTrainedModel) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_parameter_stats(model: PreTrainedModel) -> None:
    total, trainable = count_parameters(model)
    pct = (100.0 * trainable / total) if total else 0.0
    print(f"Total parameters:     {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Trainable %:          {pct:.4f}%")
