from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft.utils import TaskType
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from models.lora import (  # noqa: E402
    DEFAULT_CAUSAL_LM_TARGET_MODULES,
    create_lora_config,
    print_parameter_stats,
)
from models.quantization import (  # noqa: E402
    gpu_device_name,
    load_quantized_causal_lm,
    print_peak_vram,
    require_cuda_for_qlora,
    reset_peak_vram,
)

DATA_PATH = ROOT / "datasets" / "research" / "research_instructions.jsonl"
DEFAULT_OUT_DIR = ROOT / "models" / "research-lora"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_PROMPT = (
    "You are ARC, a research assistant. Given a scientific excerpt and a task "
    "(limitation, gap, hypothesis, experiment, or critique), respond with a "
    "concise, grounded answer in the expected style."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA SFT for ARC research instructions")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Base instruct LLM")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument(
        "--push-to-hub",
        default=None,
        help="Optional Hub repo id, e.g. your-user/arc-research-lora",
    )
    return p.parse_args()


def convert_example(example: dict, tokenizer) -> dict:
    task = example["task"].replace("_", " ")
    user_content = f"Task: {task}\n\n{example['input']}"

    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    completion = example["output"]
    if tokenizer.eos_token and not completion.endswith(tokenizer.eos_token):
        completion = completion + tokenizer.eos_token

    return {"prompt": prompt, "completion": completion}


def main() -> None:
    args = parse_args()
    require_cuda_for_qlora()
    print(f"CUDA device: {gpu_device_name()}", flush=True)
    print(f"Base model:  {args.model}", flush=True)
    print(f"Data:        {DATA_PATH}", flush=True)
    print(f"Output:      {args.output_dir}", flush=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DATA_PATH}. Generate with docs/archive/repro-scripts/one-offs/build_research_instructions.py"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset("json", data_files=str(DATA_PATH), split="train")
    from datasets import ClassLabel

    tasks = sorted(set(raw["task"]))
    raw = raw.cast_column("task", ClassLabel(names=tasks))
    splits = raw.train_test_split(test_size=0.15, seed=42, stratify_by_column="task")
    train_raw, eval_raw = splits["train"], splits["test"]

    def _map(ds):
        return ds.map(
            lambda ex: convert_example(ex, tokenizer),
            remove_columns=ds.column_names,
        )

    train_ds, eval_ds = _map(train_raw), _map(eval_raw)
    print(f"Train examples: {len(train_ds)} | Eval examples: {len(eval_ds)}", flush=True)

    reset_peak_vram()
    print("Loading 4-bit causal LM...", flush=True)
    model = load_quantized_causal_lm(args.model)

    lora_config = create_lora_config(
        r=args.r,
        lora_alpha=args.r * 2,
        lora_dropout=0.05,
        target_modules=DEFAULT_CAUSAL_LM_TARGET_MODULES,
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=None,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_length=args.max_length,
        completion_only_loss=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        push_to_hub=bool(args.push_to_hub),
        hub_model_id=args.push_to_hub,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    if hasattr(trainer.model, "print_trainable_parameters"):
        print("--- Parameter summary (after QLoRA) ---")
        print_parameter_stats(trainer.model)
        trainer.model.print_trainable_parameters()
        print_peak_vram("Peak VRAM after load")
        print()

    started = time.perf_counter()
    train_result = trainer.train()
    train_seconds = time.perf_counter() - started
    metrics = trainer.evaluate()

    adapter_dir = args.output_dir / "final-adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if args.push_to_hub:
        print(f"Pushing adapter to Hub: {args.push_to_hub}", flush=True)
        trainer.push_to_hub()

    print("--- Run summary ---")
    print(f"train loss:     {train_result.metrics.get('train_loss')}")
    print(f"eval loss:      {metrics.get('eval_loss')}")
    print(f"train time:     {train_result.metrics.get('train_runtime', train_seconds):.1f}s")
    print_peak_vram("peak VRAM")
    print(f"adapter saved:  {adapter_dir}")
    print("Attach later with PeftModel.from_pretrained(base, adapter_dir).")


if __name__ == "__main__":
    main()
