from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import ClassLabel, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.lora import apply_lora, create_lora_config, print_parameter_stats
from models.quantization import (
    gpu_device_name,
    load_quantized_model,
    peak_vram_mb,
    require_cuda_for_qlora,
    reset_peak_vram,
)
from training.classification import TrainingOptions, build_label_maps, train_classifier

DATA_PATH = ROOT / "datasets" / "research" / "topic_classification.json"
OUTPUT_DIR = ROOT / "artifacts" / "qlora" / "train_qlora"

parser = argparse.ArgumentParser()
parser.add_argument("--r", type=int, default=8)
args = parser.parse_args()


def load_rows() -> list[dict]:
    with DATA_PATH.open(encoding="utf-8-sig") as f:
        return json.load(f)


def qlora_training_options() -> TrainingOptions:
    options: TrainingOptions = {
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "max_length": 128,
        "optim": "paged_adamw_8bit",
    }
    if torch.cuda.is_bf16_supported():
        options["bf16"] = True
    else:
        options["fp16"] = True
    return options


def main() -> None:
    require_cuda_for_qlora()
    print(f"CUDA device: {gpu_device_name()}", flush=True)

    rows = load_rows()
    label2id, id2label = build_label_maps([row["label"] for row in rows])

    dataset = Dataset.from_list(rows)
    label_feature = ClassLabel(names=sorted(label2id.keys()))
    dataset = dataset.cast_column("label", label_feature)
    splits = dataset.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label",
    )
    train_data = splits["train"].to_list()
    val_data = splits["test"].to_list()

    model_name = "bert-base-uncased"
    output_dir = OUTPUT_DIR / f"r{args.r}"

    print(f"Loading 4-bit base model: {model_name}", flush=True)
    reset_peak_vram()
    base_model = load_quantized_model(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    lora_config = create_lora_config(r=args.r, lora_alpha=16, lora_dropout=0.1)
    peft_model = apply_lora(base_model, lora_config)

    print("--- Parameter summary (after QLoRA) ---")
    print_parameter_stats(peft_model)
    peft_model.print_trainable_parameters()
    vram_after_load = peak_vram_mb()
    if vram_after_load is not None:
        print(f"Peak VRAM after load: {vram_after_load:.1f} MB")
    print()

    output_dir.mkdir(parents=True, exist_ok=True)
    reset_peak_vram()
    result = train_classifier(
        model_name=model_name,
        train_data=train_data,
        val_data=val_data,
        label2id=label2id,
        output_dir=str(output_dir),
        options=qlora_training_options(),
        model=peft_model,
    )

    peak_vram = peak_vram_mb()
    print("--- Run summary ---")
    print(f"train loss:       {result['train_loss']}")
    print(f"val loss:         {result['val_loss']}")
    print(f"accuracy:         {result['accuracy']}")
    print(f"F1:               {result['f1']}")
    print(f"training time:    {result['training_time_seconds']:.1f}s")
    if peak_vram is not None:
        print(f"peak VRAM:        {peak_vram:.1f} MB")


if __name__ == "__main__":
    main()
