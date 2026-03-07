#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Q2 - LoRA Fine-tuning (SFT style) for Yoda Translation [EARLY STOPPING VERSION]
Model: /workspace/tbx/Meta-Llama-3.1-8B-Instruct/
Dataset CSV: /workspace/tbx/yoda_sentences/sentences.csv

Records saved into: ./Q2_records/Q2_llama31_8b_earlystop_YYYYMMDD_HHMMSS_UTC/
- env.json
- run_config.json
- data_stats.json
- split.json
- lora_config.json
- train_time.json
- best_model_info.json
- train_log_history.jsonl
- loss_curve.png
- eval_curve.png
- before_after.json
- demo_before_after.md
- report.md
- adapter/   (LoRA adapter + tokenizer, saved from best model)
"""

import os
import re
import gc
import json
import time
import random
import platform
import inspect
from datetime import datetime
from typing import Dict, List, Any

import torch
import pandas as pd
import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
)

from peft import LoraConfig, get_peft_model


# =========================
# USER SETTINGS
# =========================
MODEL_PATH = "/workspace/tbx/Meta-Llama-3.1-8B-Instruct/"
CSV_PATH = "/workspace/tbx/yoda_sentences/sentences.csv"

OUT_ROOT = "./Q2_records"

SEED = 42
MAX_LENGTH = 256

TRAIN_RATIO = 0.9
USE_FIXED_SPLIT = False
TRAIN_SIZE = 500
VAL_SIZE = 200

# Training settings
EPOCHS = 6                  # 上限给高一点，真正停止交给 early stopping
LR = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

BATCH_SIZE = 2
GRAD_ACCUM = 2

LOGGING_STEPS = 10
EVAL_STEPS = 50
SAVE_STEPS = 50
SAVE_TOTAL_LIMIT = 2
WARMUP_STEPS = 30

# Early stopping
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_THRESHOLD = 0.0005

# demo / generation settings
DEMO_MAX_NEW_TOKENS = 80
DEMO_TEMPERATURE = 0.0
DEMO_REPETITION_PENALTY = 1.05

# demo mode: "hard" or "dataset"
DEMO_MODE = "hard"
DEMO_N = 15


# =========================
# JSON safety
# =========================
def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, set):
        return sorted([sanitize_json(x) for x in obj])
    try:
        import numpy as np
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, torch.dtype):
        return str(obj)
    return obj


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(obj), f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(sanitize_json(r), ensure_ascii=False) + "\n")


# =========================
# Env / seed
# =========================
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
            "cuda_total_vram_mb_0": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1),
        })
    return info


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# Prompt
# =========================
def build_messages(english_sentence: str) -> List[Dict[str, str]]:
    system = (
        "You are a precise style-transfer translator. "
        "Rewrite English sentences into Yoda-style speech while preserving the original meaning exactly. "
        "Do not add explanation. "
        "Do not change pronouns, names, numbers, times, or facts. "
        "Do not answer the sentence. "
        "Do not summarize. "
        "Output only one rewritten sentence in Yoda-style."
    )
    user = (
        "Rewrite the following sentence in Yoda-style. "
        "Preserve meaning exactly. "
        "Do not add any extra content. "
        "Do not change pronouns or factual details. "
        "Output only one rewritten sentence.\n\n"
        f"{english_sentence}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_prompt_text(tokenizer, english_sentence: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(english_sentence),
        tokenize=False,
        add_generation_prompt=True,
    )


# =========================
# Text cleanup
# =========================
def normalize_generated_text(text: str) -> str:
    if text is None:
        return ""

    t = str(text).strip()

    patterns = [
        r'^\s*assistant\s*:\s*',
        r'^\s*Assistant\s*:\s*',
        r'^\s*ASSISTANT\s*:\s*',
        r'^\s*<\|assistant\|>\s*',
        r'^\s*<\|start_header_id\|>assistant<\|end_header_id\|>\s*',
        r'^\s*translated text\s*:\s*',
        r'^\s*translation\s*:\s*',
        r'^\s*rewritten sentence\s*:\s*',
    ]
    for p in patterns:
        t = re.sub(p, '', t, flags=re.IGNORECASE)

    if len(t) >= 2:
        if (t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'"):
            t = t[1:-1].strip()

    return t.strip()


# =========================
# Dataset (prompt masking)
# =========================
class YodaSFTDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, df: pd.DataFrame, max_length: int):
        self.tokenizer = tokenizer
        self.df = df.reset_index(drop=True)
        self.max_length = max_length

        cols = list(self.df.columns)
        cols_set = set(cols)

        self.col_src = "sentence" if "sentence" in cols_set else cols[0]
        if "translation" in cols_set:
            self.col_tgt = "translation"
        elif "yoda_sentence" in cols_set:
            self.col_tgt = "yoda_sentence"
        elif "yoda" in cols_set:
            self.col_tgt = "yoda"
        else:
            self.col_tgt = cols[1] if len(cols) > 1 else cols[0]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        src = str(row[self.col_src]).strip()
        tgt = str(row[self.col_tgt]).strip()

        prompt_text = build_prompt_text(self.tokenizer, src)
        full_text = prompt_text + tgt

        enc_prompt = self.tokenizer(
            prompt_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        prompt_len = int(enc_prompt["input_ids"].shape[1])

        enc_full = self.tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = enc_full["input_ids"][0]
        attention_mask = enc_full["attention_mask"][0]

        labels = input_ids.clone()
        labels[:prompt_len] = -100
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# =========================
# Demo generation
# =========================
@torch.no_grad()
def generate_yoda(model, tokenizer, english_sentence: str) -> str:
    prompt_text = build_prompt_text(tokenizer, english_sentence)
    enc = tokenizer(prompt_text, return_tensors="pt").to(model.device)

    out = model.generate(
        **enc,
        max_new_tokens=DEMO_MAX_NEW_TOKENS,
        do_sample=(DEMO_TEMPERATURE > 0),
        temperature=DEMO_TEMPERATURE if DEMO_TEMPERATURE > 0 else None,
        repetition_penalty=DEMO_REPETITION_PENALTY,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = out[0][enc["input_ids"].shape[-1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return normalize_generated_text(text)


def get_demo_inputs(df: pd.DataFrame) -> List[str]:
    hard = [
        "Although I was tired after work, I still went to the gym because I promised myself I would stay consistent.",
        "If you finish the report by Friday, we can submit it early and avoid last-minute mistakes.",
        "When I realized the meeting was cancelled, I used the extra time to review the paper and take notes.",
        "I don't think this approach will work, but I'm willing to try it if you can explain the reasoning clearly.",
        "This method is not only faster, but it is also more reliable in noisy environments.",
        "Because the dataset is imbalanced, the model tends to predict the majority class unless we use reweighting.",
        "The experiment failed twice, so we changed the learning rate and reduced the batch size.",
        "The training took 3 hours and 25 minutes, and the best validation loss was 0.47 at step 450.",
        "Please remind me to call my supervisor at 10:30 tomorrow morning and send the updated slides.",
        "She said, 'I will never give up,' even when everything seemed impossible.",
        "Honestly, I'm frustrated right now, but I know I can improve if I keep practicing.",
        "Summarize the key differences between supervised fine-tuning and reinforcement learning in two sentences.",
        "Explain why setting a padding token is necessary when we use padding='max_length' during tokenization.",
        "The results look promising; however, we should double-check the evaluation protocol before drawing conclusions.",
        "Not until I read the documentation carefully did I understand why the training kept crashing.",
    ]

    if DEMO_MODE == "dataset":
        if "sentence" not in df.columns:
            return hard[:DEMO_N]
        demo = df["sentence"].dropna().astype(str).sample(
            n=min(DEMO_N, len(df)),
            random_state=SEED
        ).tolist()
        return demo

    return hard[:DEMO_N]


def save_demo_markdown(path: str, demo_inputs: List[str], before: List[Dict[str, str]], after: List[Dict[str, str]]) -> None:
    md_lines = []
    md_lines.append("# Q2 Demo (Before vs After)\n")
    for i, s in enumerate(demo_inputs, 1):
        md_lines.append(f"## Example {i}")
        md_lines.append(f"**English:** {s}\n")
        md_lines.append("**Before:**")
        md_lines.append("```")
        md_lines.append(before[i - 1]["yoda"])
        md_lines.append("```")
        md_lines.append("**After:**")
        md_lines.append("```")
        md_lines.append(after[i - 1]["yoda"])
        md_lines.append("```")
        md_lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))


# =========================
# TrainingArguments compatibility
# =========================
def make_training_args(out_dir: str, dtype: torch.dtype) -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__).parameters
    common = dict(
        output_dir=os.path.join(out_dir, "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        max_grad_norm=MAX_GRAD_NORM,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        eval_steps=EVAL_STEPS,
        save_steps=SAVE_STEPS,
        save_strategy="steps",
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        fp16=(dtype == torch.float16),
        bf16=(dtype == torch.bfloat16),
        dataloader_pin_memory=True,
        group_by_length=True,
    )

    if "eval_strategy" in sig:
        common["eval_strategy"] = "steps"
    elif "evaluation_strategy" in sig:
        common["evaluation_strategy"] = "steps"

    return TrainingArguments(**common)


# =========================
# Main
# =========================
def main():
    set_seed(SEED)

    run_id = datetime.utcnow().strftime("Q2_llama31_8b_earlystop_%Y%m%d_%H%M%S_UTC")
    out_dir = os.path.join(OUT_ROOT, run_id)
    ensure_dir(out_dir)

    write_json(os.path.join(out_dir, "env.json"), get_env_info())
    write_json(os.path.join(out_dir, "run_config.json"), {
        "model_path": MODEL_PATH,
        "csv_path": CSV_PATH,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "epochs_max": EPOCHS,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "logging_steps": LOGGING_STEPS,
        "eval_steps": EVAL_STEPS,
        "save_steps": SAVE_STEPS,
        "save_total_limit": SAVE_TOTAL_LIMIT,
        "warmup_steps": WARMUP_STEPS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_threshold": EARLY_STOPPING_THRESHOLD,
        "demo_mode": DEMO_MODE,
        "demo_n": DEMO_N,
        "generation": {
            "max_new_tokens": DEMO_MAX_NEW_TOKENS,
            "temperature": DEMO_TEMPERATURE,
            "repetition_penalty": DEMO_REPETITION_PENALTY,
        },
        "notes": (
            "Q2 LoRA SFT with early stopping for Yoda style transfer. "
            "Best checkpoint selected by eval_loss and restored automatically."
        ),
    })

    df = pd.read_csv(CSV_PATH)
    write_json(os.path.join(out_dir, "data_stats.json"), {
        "num_rows": int(len(df)),
        "columns": list(df.columns),
        "head_preview": df.head(3).to_dict(orient="records"),
    })

    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    if USE_FIXED_SPLIT:
        train_df = df.iloc[:TRAIN_SIZE].copy()
        val_df = df.iloc[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE].copy()
    else:
        n_train = int(len(df) * TRAIN_RATIO)
        train_df = df.iloc[:n_train].copy()
        val_df = df.iloc[n_train:].copy()

    write_json(os.path.join(out_dir, "split.json"), {
        "train_size": int(len(train_df)),
        "val_size": int(len(val_df)),
        "use_fixed_split": USE_FIXED_SPLIT,
        "train_ratio": TRAIN_RATIO,
        "train_size_fixed": TRAIN_SIZE,
        "val_size_fixed": VAL_SIZE,
    })

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id is not None

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=dtype,
        device_map="auto",
    )
    base_model.eval()
    base_model.config.pad_token_id = tokenizer.pad_token_id

    demo_inputs = get_demo_inputs(df)
    before = [{"english": s, "yoda": generate_yoda(base_model, tokenizer, s)} for s in demo_inputs]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    write_json(os.path.join(out_dir, "lora_config.json"), lora_cfg.to_dict())

    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = YodaSFTDataset(tokenizer, train_df, max_length=MAX_LENGTH)
    val_ds = YodaSFTDataset(tokenizer, val_df, max_length=MAX_LENGTH)

    args = make_training_args(out_dir, dtype)
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        data_collator=collator,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=EARLY_STOPPING_PATIENCE,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            )
        ],
    )

    t0 = time.time()
    trainer.train()
    t1 = time.time()
    write_json(os.path.join(out_dir, "train_time.json"), {"train_time_s": t1 - t0})

    best_info = {
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_threshold": EARLY_STOPPING_THRESHOLD,
    }
    write_json(os.path.join(out_dir, "best_model_info.json"), best_info)

    best_model = trainer.model
    best_model.eval()

    after = [{"english": s, "yoda": generate_yoda(best_model, tokenizer, s)} for s in demo_inputs]

    write_json(os.path.join(out_dir, "before_after.json"), {"before": before, "after": after})
    save_demo_markdown(os.path.join(out_dir, "demo_before_after.md"), demo_inputs, before, after)

    adapter_dir = os.path.join(out_dir, "adapter")
    ensure_dir(adapter_dir)
    best_model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    log_history = trainer.state.log_history
    write_jsonl(os.path.join(out_dir, "train_log_history.jsonl"), log_history)

    train_steps, train_losses = [], []
    eval_steps, eval_losses = [], []

    for item in log_history:
        if "loss" in item and "step" in item:
            train_steps.append(item["step"])
            train_losses.append(item["loss"])
        if "eval_loss" in item and "step" in item:
            eval_steps.append(item["step"])
            eval_losses.append(item["eval_loss"])

    if len(train_losses) > 0:
        plt.figure(figsize=(7, 4))
        plt.plot(train_steps, train_losses)
        plt.xlabel("Step")
        plt.ylabel("Train Loss")
        plt.title("Q2 Training Loss vs Step")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "loss_curve.png"), dpi=300)
        plt.close()

    if len(eval_losses) > 0:
        plt.figure(figsize=(7, 4))
        plt.plot(eval_steps, eval_losses)
        plt.xlabel("Step")
        plt.ylabel("Eval Loss")
        plt.title("Q2 Eval Loss vs Step")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "eval_curve.png"), dpi=300)
        plt.close()

    report_lines = []
    report_lines.append("# Q2 LoRA SFT Record\n")
    report_lines.append(f"- Run ID: `{run_id}`")
    report_lines.append(f"- Model: `{MODEL_PATH}`")
    report_lines.append(f"- Dataset: `{CSV_PATH}`")
    report_lines.append(f"- Dtype: `{dtype}`")
    report_lines.append(f"- Train size: `{len(train_df)}`  |  Val size: `{len(val_df)}`")
    report_lines.append(
        f"- Hyperparams: epochs_max={EPOCHS}, lr={LR}, weight_decay={WEIGHT_DECAY}, "
        f"bs={BATCH_SIZE}, grad_accum={GRAD_ACCUM}, max_len={MAX_LENGTH}, "
        f"warmup_steps={WARMUP_STEPS}, save_steps={SAVE_STEPS}\n"
    )
    report_lines.append(
        f"- Early stopping: patience={EARLY_STOPPING_PATIENCE}, "
        f"threshold={EARLY_STOPPING_THRESHOLD}\n"
    )
    report_lines.append(
        f"- Best checkpoint: `{trainer.state.best_model_checkpoint}`  |  "
        f"Best eval loss: `{trainer.state.best_metric}`\n"
    )
    report_lines.append(f"- Demo mode: `{DEMO_MODE}`  |  Demo N: `{len(demo_inputs)}`\n")
    report_lines.append("## Demo (Before vs After)\n")
    report_lines.append("(Full demo saved in `demo_before_after.md`)\n")

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("=" * 80)
    print("Q2 DONE. Records saved to:")
    print(out_dir)
    print("Best checkpoint:", trainer.state.best_model_checkpoint)
    print("Best eval loss:", trainer.state.best_metric)
    print("Key outputs: loss_curve.png, eval_curve.png, best_model_info.json, before_after.json, demo_before_after.md, adapter/, report.md")
    print("=" * 80)


if __name__ == "__main__":
    main()
