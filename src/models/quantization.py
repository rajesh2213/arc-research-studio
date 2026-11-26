from __future__ import annotations

import torch
from peft import prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    PreTrainedModel,
)


def create_bitsandbytes_config(
    load_in_4bit: bool = True,
    quant_type: str = "nf4",
    compute_dtype: torch.dtype | None = None,
    use_double_quant: bool = True,
) -> BitsAndBytesConfig:
    if compute_dtype is None:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            compute_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float16

    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
    )


def gpu_device_name() -> str | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def require_cuda_for_qlora() -> None:
    if torch.cuda.is_available():
        return
    raise RuntimeError(
        "QLoRA requires CUDA. Install a CUDA build of PyTorch, or use "
        "experiments/lora/train_lora.py on CPU / Colab for larger SFT runs."
    )


def load_quantized_model(
    model_name: str,
    num_labels: int | None = None,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
    *,
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    require_cuda_for_qlora()
    if quantization_config is None:
        quantization_config = create_bitsandbytes_config()

    optional_kwargs: dict = {}
    if num_labels is not None:
        optional_kwargs["num_labels"] = num_labels
    if id2label is not None:
        optional_kwargs["id2label"] = id2label
    if label2id is not None:
        optional_kwargs["label2id"] = label2id

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        dtype=quantization_config.bnb_4bit_compute_dtype,
        **optional_kwargs,
    )
    return prepare_model_for_kbit_training(model)


def load_quantized_causal_lm(
    model_name: str,
    *,
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    require_cuda_for_qlora()
    if quantization_config is None:
        quantization_config = create_bitsandbytes_config()

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        dtype=quantization_config.bnb_4bit_compute_dtype,
    )
    return prepare_model_for_kbit_training(model)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def peak_vram_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024**2)


def print_peak_vram(label: str = "Peak VRAM") -> None:
    vram = peak_vram_mb()
    if vram is None:
        print(f"{label}: N/A (no CUDA)")
    else:
        print(f"{label}: {vram:.1f} MB")
