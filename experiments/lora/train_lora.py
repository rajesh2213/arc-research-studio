from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from datasets import ClassLabel, Dataset
from transformers import AutoModelForSequenceClassification

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

parser = argparse.ArgumentParser()
parser.add_argument("--r", type=int, default=8)

args = parser.parse_args()

from models.lora import apply_lora, create_lora_config, print_parameter_stats
from training.classification import TrainingOptions, build_label_maps, train_classifier

DATA_PATH = ROOT / "datasets" / "research" / "topic_classification.json"
OUTPUT_DIR = ROOT / "artifacts" / "lora" / f"train_lora_r{args.r}"


def load_rows() -> list[dict]:
    with DATA_PATH.open(encoding="utf-8-sig") as f:
        return json.load(f)


def main() -> None:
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
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
    lora_config = create_lora_config(r=args.r, lora_alpha=16, lora_dropout=0.1)
    peft_model = apply_lora(base_model, lora_config)

    print("--- Parameter summary (after LoRA) ---")
    print_parameter_stats(peft_model)
    peft_model.print_trainable_parameters()
    print()

    options: TrainingOptions = {
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "max_length": 128,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = train_classifier(
        model_name=model_name,
        train_data=train_data,
        val_data=val_data,
        label2id=label2id,
        output_dir=str(OUTPUT_DIR),
        options=options,
        model=peft_model,
    )

    print(f"train loss:  {result['train_loss']}")
    print(f"val loss:    {result['val_loss']}")
    print(f"accuracy:    {result['accuracy']}")
    print(f"F1:          {result['f1']}")
    print(f"train time:  {result['training_time_seconds']:.1f}s")


if __name__ == "__main__":
    main()
