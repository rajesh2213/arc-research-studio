from __future__ import annotations

import time
from typing import TypedDict

from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EvalPrediction,
    PreTrainedModel,
    Trainer,
    TrainingArguments,
)


class TrainingOptions(TypedDict, total=False):
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    max_length: int
    bf16: bool
    fp16: bool
    optim: str


DEFAULT_OPTIONS: TrainingOptions = {
    "epochs": 3,
    "batch_size": 8,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "max_length": 256,
}


def build_label_maps(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    unique = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(unique)}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label


def _resolve_options(options: TrainingOptions | None) -> TrainingOptions:
    return {**DEFAULT_OPTIONS, **(options or {})}


def _with_label_ids(rows: list[dict], label2id: dict[str, int]) -> list[dict]:
    encoded = []
    for row in rows:
        label = row["label"]
        if isinstance(label, str):
            label = label2id[label]
        encoded.append({"text": row["text"], "label": int(label)})
    return encoded


def tokenize_batch(
    batch: dict[str, list],
    tokenizer: AutoTokenizer,
    max_length: int,
) -> dict:
    return tokenizer(
        batch["text"],
        truncation=True,
        padding=False,
        max_length=max_length,
    )


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def train_classifier(
    model_name: str,
    train_data: list[dict],
    val_data: list[dict],
    label2id: dict[str, int],
    output_dir: str,
    options: TrainingOptions | None = None,
    model: PreTrainedModel | None = None,
) -> dict:

    opts = _resolve_options(options)
    id2label = {i: label for label, i in label2id.items()}
    num_labels = len(label2id)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_dataset = Dataset.from_list(_with_label_ids(train_data, label2id))
    val_dataset = Dataset.from_list(_with_label_ids(val_data, label2id))

    def _tokenize(batch: dict[str, list]) -> dict:
        return tokenize_batch(batch, tokenizer, opts["max_length"])

    train_dataset = train_dataset.map(_tokenize, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(_tokenize, batched=True, remove_columns=["text"])

    if model is None:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )

    training_kw: dict = {
        "output_dir": output_dir,
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "epoch",
        "learning_rate": opts["learning_rate"],
        "per_device_train_batch_size": opts["batch_size"],
        "per_device_eval_batch_size": opts["batch_size"],
        "num_train_epochs": opts["epochs"],
        "weight_decay": opts["weight_decay"],
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_f1",
        "greater_is_better": True,
        "report_to": "none",
    }
    if opts.get("bf16"):
        training_kw["bf16"] = True
    if opts.get("fp16"):
        training_kw["fp16"] = True
    if opts.get("optim"):
        training_kw["optim"] = opts["optim"]

    training_args = TrainingArguments(**training_kw)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    started = time.perf_counter()
    train_result = trainer.train()
    training_time_seconds = time.perf_counter() - started
    eval_metrics = trainer.evaluate()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    return {
        "train_loss": train_result.metrics.get("train_loss"),
        "val_loss": eval_metrics.get("eval_loss"),
        "accuracy": eval_metrics.get("eval_accuracy"),
        "f1": eval_metrics.get("eval_f1"),
        "training_time_seconds": train_result.metrics.get(
            "train_runtime", training_time_seconds
        ),
        "trainer": trainer,
    }
