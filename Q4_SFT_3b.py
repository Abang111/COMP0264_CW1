#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Q4 - SFT to Respond like Yoda

Goal: Fine-tune Llama-3.2-3B-Instruct on the synthetic Yoda QA dataset
      so the model can directly answer questions in Yoda-style.

Dataset (from Q3):
  yoda_dataset/yoda_train.csv   (500 samples)
  yoda_dataset/yoda_val.csv     (200 samples)
  yoda_dataset/yoda_test.csv    (500 samples)

Training strategy:
  - SFT with LoRA (no quantization, bfloat16/float16 depending on GPU)
  - Validation loss monitored every eval_steps
  - Best checkpoint saved based on val loss
  - Test set used ONLY for final qualitative evaluation

Outputs saved to: ./Q4_records/Q4_YYYYMMDD_HHMMSS_UTC/
  - env.json
  - run_config.json
  - adapter/              (LoRA adapter weights)
  - training_log.json     (full loss history)
  - loss_curve.png        (Training & Validation Loss vs Steps)
  - eval_results.json     (test set examples)
  - demo_before_after.md  (3 before/after examples for deliverable)
"""

import os
import json
import random
import platform
from datetime import datetime
from typing import Any, Dict, List

import torch
import pandas as pd
import matplotlib.pyplot as plt

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig


# =============================================================
# USER SETTINGS
# =============================================================
BASE_MODEL_PATH = "/workspace/tbx/Llama-3.2-3B-Instruct/"

TRAIN_CSV = "Datasets_3b_processed/yoda_train.csv"
VAL_CSV   = "Datasets_3b_processed/yoda_val.csv"
TEST_CSV  = "Datasets_3b_processed/yoda_test.csv"

SEED = 42

# LoRA
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05

# Training
NUM_EPOCHS                = 3
PER_DEVICE_TRAIN_BATCH    = 4
PER_DEVICE_EVAL_BATCH     = 4
GRADIENT_ACCUM_STEPS      = 4       # effective batch = 4*4 = 16
LEARNING_RATE             = 2e-4
WARMUP_STEPS              = 50
LOGGING_STEPS             = 10
EVAL_STEPS                = 50
SAVE_STEPS                = 50
MAX_SEQ_LENGTH            = 512

# Inference (for before/after examples)
MAX_NEW_TOKENS  = 150
TEMPERATURE     = 0.7

OUT_ROOT = "./Q4_records"


# =============================================================
# Utils
# =============================================================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, torch.dtype):
        return str(obj)
    return obj

def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(obj), f, ensure_ascii=False, indent=2)

def get_env_info() -> Dict[str, Any]:
    info = {
        "timestamp_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info.update({
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_device_name_0": torch.cuda.get_device_name(0),
            "cuda_capability_0": torch.cuda.get_device_capability(0),
            "cuda_total_vram_mb_0": round(
                torch.cuda.get_device_properties(0).total_memory / (1024**2), 1
            ),
        })
    return info

def check_required_columns(df: pd.DataFrame, required_cols: List[str], df_name: str):
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{df_name} is missing required columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

def safe_get(row: Dict[str, Any], key: str, default=None):
    v = row.get(key, default)
    if pd.isna(v) if isinstance(v, float) else False:
        return default
    return v


# =============================================================
# Prompt template
# =============================================================
def build_training_prompt(row: Dict[str, Any]) -> str:
    """
    Format one training example as a chat-style prompt.
    Input:  question (with choices)
    Output: Yoda-style answer
    The model learns to directly answer in Yoda-style without
    being told explicitly to translate.
    """
    system = (
        "You are a helpful assistant that always responds "
        "in Yoda-style English."
    )
    user = row["question"]
    assistant = row["answer_yoda"]

    prompt = (
        f"<|begin_of_text|>"
        f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{assistant}<|eot_id|>"
    )
    return prompt

def build_inference_prompt(tokenizer, question: str) -> str:
    """
    Format a question for inference (no assistant response included).
    """
    system = (
        "You are a helpful assistant that always responds "
        "in Yoda-style English."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# =============================================================
# Loss logging callback
# =============================================================
class LossLoggerCallback(TrainerCallback):
    """Collect train and eval loss at each logging/eval step."""
    def __init__(self):
        self.train_log: List[Dict[str, Any]] = []
        self.eval_log:  List[Dict[str, Any]] = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        if "loss" in logs and "eval_loss" not in logs:
            self.train_log.append({
                "step": state.global_step,
                "loss": logs["loss"],
            })
        if "eval_loss" in logs:
            self.eval_log.append({
                "step": state.global_step,
                "eval_loss": logs["eval_loss"],
            })


# =============================================================
# Inference helper
# =============================================================
@torch.no_grad()
def run_inference(model, tokenizer, question: str) -> str:
    prompt = build_inference_prompt(tokenizer, question)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to(model.device)

    gen_kwargs = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=(TEMPERATURE > 0),
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if TEMPERATURE > 0:
        gen_kwargs["temperature"] = TEMPERATURE

    out = model.generate(**inputs, **gen_kwargs)
    input_len = inputs["input_ids"].shape[1]
    generated_ids = out[0][input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# =============================================================
# Plot loss curve
# =============================================================
def plot_loss(train_log, eval_log, save_path: str):
    train_steps  = [e["step"] for e in train_log]
    train_losses = [e["loss"] for e in train_log]
    eval_steps   = [e["step"] for e in eval_log]
    eval_losses  = [e["eval_loss"] for e in eval_log]

    plt.figure(figsize=(10, 5))
    plt.plot(
        train_steps,
        train_losses,
        label="Training Loss",
        color="steelblue",
        linewidth=1.5
    )
    plt.plot(
        eval_steps,
        eval_losses,
        label="Validation Loss",
        color="orange",
        marker="o",
        linewidth=1.5
    )
    plt.xlabel("Steps")
    plt.ylabel("Loss")
    plt.title("Training Loss vs Steps — Q4 Yoda QA SFT (Llama-3.2-3B)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Loss curve saved to: {save_path}")


# =============================================================
# Main
# =============================================================
def main():
    set_seed(SEED)

    # ── Output directory ──────────────────────────────────────
    run_id  = datetime.utcnow().strftime("Q4_%Y%m%d_%H%M%S_UTC")
    out_dir = os.path.join(OUT_ROOT, run_id)
    ensure_dir(out_dir)
    adapter_dir = os.path.join(out_dir, "adapter")

    write_json(os.path.join(out_dir, "env.json"), get_env_info())
    write_json(os.path.join(out_dir, "run_config.json"), {
        "base_model_path": BASE_MODEL_PATH,
        "train_csv": TRAIN_CSV,
        "val_csv": VAL_CSV,
        "test_csv": TEST_CSV,
        "seed": SEED,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
        },
        "training": {
            "num_epochs": NUM_EPOCHS,
            "per_device_train_batch": PER_DEVICE_TRAIN_BATCH,
            "per_device_eval_batch": PER_DEVICE_EVAL_BATCH,
            "gradient_accum_steps": GRADIENT_ACCUM_STEPS,
            "effective_batch_size": PER_DEVICE_TRAIN_BATCH * GRADIENT_ACCUM_STEPS,
            "learning_rate": LEARNING_RATE,
            "warmup_steps": WARMUP_STEPS,
            "max_seq_length": MAX_SEQ_LENGTH,
        },
    })

    # ── Offline mode ──────────────────────────────────────────
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    # ── Load CSVs ─────────────────────────────────────────────
    for p in [TRAIN_CSV, VAL_CSV, TEST_CSV]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Dataset file not found: {p}")

    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    print(f"Train size: {len(train_df)}  |  Val size: {len(val_df)}  |  Test size: {len(test_df)}")
    print(f"Train columns: {train_df.columns.tolist()}")
    print(f"Val columns:   {val_df.columns.tolist()}")
    print(f"Test columns:  {test_df.columns.tolist()}")

    # 训练至少需要 question 和 answer_yoda
    check_required_columns(train_df, ["question", "answer_yoda"], "train_df")
    check_required_columns(val_df, ["question", "answer_yoda"], "val_df")

    # 测试集至少需要 question；其余字段用于展示，可选但建议有
    check_required_columns(test_df, ["question"], "test_df")

    # ── Format datasets ───────────────────────────────────────
    def format_df(df: pd.DataFrame) -> Dataset:
        records = df.to_dict(orient="records")
        texts   = [build_training_prompt(r) for r in records]
        return Dataset.from_dict({"text": texts})

    train_dataset = format_df(train_df)
    val_dataset   = format_df(val_df)

    print("Sample training prompt:")
    print(train_dataset[0]["text"][:300], "...")

    # ── Detect dtype ──────────────────────────────────────────
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32
    print(f"Using dtype: {dtype}")

    # ── Load model ────────────────────────────────────────────
    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(f"Base model not found: {BASE_MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading base model from: {BASE_MODEL_PATH}")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    # ── LoRA ──────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "k_proj",
            "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Before-SFT examples (3 from test set) ─────────────────
    print("\nGenerating BEFORE-SFT examples...")
    model.eval()
    test_samples = test_df.head(3).to_dict(orient="records")
    before_outputs = []
    for row in test_samples:
        response = run_inference(model, tokenizer, row["question"])
        before_outputs.append(response)
        print(f"  Q: {row['question'][:60]}...")
        print(f"  Before: {response[:80]}\n")

    # ── SFT Training ──────────────────────────────────────────
    loss_logger = LossLoggerCallback()

    training_args = SFTConfig(
        output_dir=os.path.join(out_dir, "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        learning_rate=LEARNING_RATE,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        dataset_text_field="text",
        seed=SEED,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    trainer.add_callback(loss_logger)

    print("\nStarting SFT training...")
    train_result = trainer.train()
    print("Training complete!")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # ── Save adapter ──────────────────────────────────────────
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Adapter saved to: {adapter_dir}")

    # ── Save loss logs ────────────────────────────────────────
    write_json(os.path.join(out_dir, "training_log.json"), {
        "train_log": loss_logger.train_log,
        "eval_log": loss_logger.eval_log,
        "final_train_loss": train_result.training_loss,
        "best_eval_loss": min(
            [e["eval_loss"] for e in loss_logger.eval_log], default=None
        ),
    })

    # ── Plot loss curve ───────────────────────────────────────
    plot_loss(
        loss_logger.train_log,
        loss_logger.eval_log,
        save_path=os.path.join(out_dir, "loss_curve.png"),
    )

    # ── After-SFT examples ────────────────────────────────────
    print("\nGenerating AFTER-SFT examples...")
    model.eval()
    after_outputs = []
    for row in test_samples:
        response = run_inference(model, tokenizer, row["question"])
        after_outputs.append(response)
        print(f"  Q: {row['question'][:60]}...")
        print(f"  After: {response[:80]}\n")

    # ── Save eval results ─────────────────────────────────────
    eval_records = []
    for i, row in enumerate(test_samples):
        eval_records.append({
            "id": safe_get(row, "id", f"sample_{i}"),
            "source_id": safe_get(row, "source_id", None),
            "question": safe_get(row, "question", ""),
            "answer_key": safe_get(row, "answer_key", None),
            "answer_original": safe_get(row, "answer_original", None),
            "question_concept": safe_get(row, "question_concept", None),
            "answer_yoda_ref": safe_get(row, "answer_yoda", None),
            "before_sft": before_outputs[i],
            "after_sft": after_outputs[i],
        })
    write_json(os.path.join(out_dir, "eval_results.json"), eval_records)

    # ── Save markdown deliverable ─────────────────────────────
    final_val_loss = (
        loss_logger.eval_log[-1]["eval_loss"]
        if loss_logger.eval_log else None
    )
    best_val_loss = min(
        [e["eval_loss"] for e in loss_logger.eval_log], default=None
    )

    md = []
    md.append("# Q4 Deliverable — SFT to Respond like Yoda\n")
    md.append(f"- Base model: `{BASE_MODEL_PATH}`")
    md.append(f"- Train samples: {len(train_df)}")
    md.append(f"- Val samples:   {len(val_df)}")
    md.append(f"- Test samples:  {len(test_df)}")
    md.append(f"- Final train loss: `{train_result.training_loss:.4f}`")
    md.append(f"- Final val loss:   `{final_val_loss}`")
    md.append(f"- Best val loss:    `{best_val_loss}`")
    md.append("")
    md.append("## Before vs After SFT (3 Test Examples)\n")

    for i, (row, before, after) in enumerate(
        zip(test_samples, before_outputs, after_outputs), 1
    ):
        q = safe_get(row, "question", "")
        answer_original = safe_get(row, "answer_original", "N/A")
        answer_key = safe_get(row, "answer_key", "N/A")
        answer_yoda_ref = safe_get(row, "answer_yoda", "N/A")

        md.append(f"### Example {i}")
        md.append("**Question:**")
        md.append("```")
        md.append(q)
        md.append("```")
        md.append(f"**Correct answer:** {answer_original} (key: {answer_key})")
        md.append("")
        md.append("**Reference Yoda answer:**")
        md.append("```")
        md.append(answer_yoda_ref)
        md.append("```")
        md.append("")
        md.append("**Before SFT:**")
        md.append("```")
        md.append(before)
        md.append("```")
        md.append("**After SFT:**")
        md.append("```")
        md.append(after)
        md.append("```")
        md.append("")

    with open(os.path.join(out_dir, "demo_before_after.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # ── Final summary ─────────────────────────────────────────
    print("=" * 70)
    print("Q4 DONE. Outputs saved to:")
    print(f"  {out_dir}")
    print("Key files:")
    print(f"  loss_curve.png        — Training & Validation Loss plot")
    print(f"  demo_before_after.md  — 3 before/after examples (deliverable)")
    print(f"  training_log.json     — Full loss history")
    print(f"  eval_results.json     — Saved qualitative examples")
    print(f"  adapter/              — LoRA adapter weights")
    print(f"Final train loss : {train_result.training_loss:.4f}")
    print(f"Final val loss   : {final_val_loss}")
    print(f"Best val loss    : {best_val_loss}")
    print("=" * 70)


if __name__ == "__main__":
    main()