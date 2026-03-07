#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Q3 - Dataset Generation (Synthetic QA in Yoda style) [OFFLINE PARQUET VERSION]

We use the trained translator from Q2 (LoRA adapter) to translate answers of a QA dataset into Yoda-style.

Source dataset (HF): sentence-transformers/natural-questions, config: pair
Loaded OFFLINE from local parquet:
  /workspace/tbx/natural-questions/pair/train-00000-of-00001.parquet

We create random subset sizes:
  train=500, val=200, test=500

Outputs saved into: ./Q3_records/Q3_YYYYMMDD_HHMMSS_UTC/
- env.json
- run_config.json
- source_dataset_info.json
- samples_preview.json
- yoda_train.jsonl / yoda_val.jsonl / yoda_test.jsonl
- yoda_train.csv / yoda_val.csv / yoda_test.csv
- demo_3_examples.md
"""

import os
import json
import random
import platform
from datetime import datetime
from typing import Dict, Any, List, Tuple

import torch
import pandas as pd
from tqdm import tqdm

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =========================
# USER SETTINGS
# =========================
# 改成你训练 Q2 时所用的 8B base model
BASE_MODEL_PATH = "/workspace/tbx/Meta-Llama-3.1-8B-Instruct/"

# 改成你对应 8B Q2 训练输出的 adapter 路径
ADAPTER_PATH = "/workspace/tbx/Q2_records/Q2_llama31_8b_earlystop_20260306_172931_UTC/adapter/"

# HF dataset identity (for record keeping)
HF_DATASET = "sentence-transformers/natural-questions"
HF_CONFIG = "pair"
HF_SPLIT = "train"

# OFFLINE local parquet
LOCAL_PARQUET = "/workspace/tbx/natural-questions/pair/train-00000-of-00001.parquet"

# required subset sizes
N_TRAIN = 500
N_VAL = 200
N_TEST = 500
SEED = 42

# generation
# 8B 建议先从 1 开始，显存够再改成 2
GEN_BATCH_SIZE = 2
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.0  # deterministic

OUT_ROOT = "./Q3_records"


# =========================
# Utils
# =========================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, set):
        return sorted([sanitize_json(x) for x in obj])
    if isinstance(obj, torch.dtype):
        return str(obj)
    return obj

def write_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(obj), f, ensure_ascii=False, indent=2)

def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(sanitize_json(r), ensure_ascii=False) + "\n")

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

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# Prompt (same as Q2)
# =========================
def build_messages(english_text: str) -> List[Dict[str, str]]:
    system = "You are a translator that converts English sentences into Yoda-style speech."
    user = (
        "Translate the following text into Yoda-style. "
        "Output only the translated text.\n\n"
        f"{english_text}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def build_prompt_text(tokenizer, english_text: str) -> str:
    return tokenizer.apply_chat_template(
        build_messages(english_text),
        tokenize=False,
        add_generation_prompt=True,
    )


# =========================
# Robust column inference
# =========================
def infer_qa_columns(col_names: List[str]) -> Tuple[str, str]:
    """
    Infer which columns correspond to (question, answer).
    Supports common QA & sentence-transformers pair style.
    """
    cols = set(col_names)

    # Common QA
    for qk in ["question", "query", "prompt", "input"]:
        for ak in ["answer", "response", "output", "target"]:
            if qk in cols and ak in cols:
                return qk, ak

    # sentence-transformers pair style (common)
    if "sentence1" in cols and "sentence2" in cols:
        return "sentence1", "sentence2"

    # Another common naming
    if "text1" in cols and "text2" in cols:
        return "text1", "text2"

    # fallback: pick first two columns
    if len(col_names) >= 2:
        return col_names[0], col_names[1]

    raise ValueError(f"Cannot infer QA columns from: {col_names}")


# =========================
# Generation (batched)
# =========================
@torch.no_grad()
def translate_batch(model, tokenizer, answers: List[str]) -> List[str]:
    prompts = [build_prompt_text(tokenizer, a) for a in answers]
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(model.device)

    gen_kwargs = dict(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=(TEMPERATURE > 0),
        pad_token_id=tokenizer.pad_token_id,
    )
    if TEMPERATURE > 0:
        gen_kwargs["temperature"] = TEMPERATURE

    out = model.generate(**enc, **gen_kwargs)

    # 关键修复：按每条样本自己的真实输入长度截取，而不是统一长度
    input_lens = enc["attention_mask"].sum(dim=1).tolist()

    results = []
    for i in range(out.shape[0]):
        gen_ids = out[i][input_lens[i]:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        results.append(text)
    return results


# =========================
# Main
# =========================
def main():
    set_seed(SEED)

    run_id = datetime.utcnow().strftime("Q3_%Y%m%d_%H%M%S_UTC")
    out_dir = os.path.join(OUT_ROOT, run_id)
    ensure_dir(out_dir)

    # record env + config
    write_json(os.path.join(out_dir, "env.json"), get_env_info())
    write_json(os.path.join(out_dir, "run_config.json"), {
        "base_model_path": BASE_MODEL_PATH,
        "adapter_path": ADAPTER_PATH,
        "hf_dataset": HF_DATASET,
        "hf_config": HF_CONFIG,
        "hf_split": HF_SPLIT,
        "loaded_from": "local_parquet_offline",
        "local_parquet": LOCAL_PARQUET,
        "seed": SEED,
        "subset_sizes": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
        "generation": {
            "batch_size": GEN_BATCH_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE
        },
        "notes": "Q3: translate source QA answers into Yoda style using Q2 translator adapter (8B base, offline parquet load).",
    })

    # -------------------------
    # Load dataset OFFLINE from local parquet
    # -------------------------
    if not os.path.exists(LOCAL_PARQUET):
        raise FileNotFoundError(f"Local parquet not found: {LOCAL_PARQUET}")

    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(f"Base model path not found: {BASE_MODEL_PATH}")

    if not os.path.exists(ADAPTER_PATH):
        raise FileNotFoundError(f"Adapter path not found: {ADAPTER_PATH}")

    # Force offline (avoid any HF calls)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    ds = load_dataset(
        "parquet",
        data_files={"train": LOCAL_PARQUET},
        split="train",
    )

    col_names = list(ds.features.keys())
    q_col, a_col = infer_qa_columns(col_names)

    # Save dataset info
    write_json(os.path.join(out_dir, "source_dataset_info.json"), {
        "dataset_hf_id": HF_DATASET,
        "config": HF_CONFIG,
        "split_used": HF_SPLIT,
        "loaded_from": "local_parquet_offline",
        "local_parquet": LOCAL_PARQUET,
        "num_rows_in_split": int(len(ds)),
        "columns": col_names,
        "inferred_question_col": q_col,
        "inferred_answer_col": a_col,
    })

    # Optional sanity prints
    print("Columns:", col_names)
    print("Inferred (q_col, a_col):", q_col, a_col)
    print("Example[0]:", str(ds[0][q_col])[:120], " || ", str(ds[0][a_col])[:120])

    # -------------------------
    # Sample indices
    # -------------------------
    total_needed = N_TRAIN + N_VAL + N_TEST
    if len(ds) < total_needed:
        raise ValueError(f"Not enough samples: have {len(ds)}, need {total_needed}")

    indices = list(range(len(ds)))
    random.Random(SEED).shuffle(indices)
    idx_train = indices[:N_TRAIN]
    idx_val = indices[N_TRAIN:N_TRAIN + N_VAL]
    idx_test = indices[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]

    # -------------------------
    # Load model + adapter
    # -------------------------
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 8B on modern GPU: bf16 preferred if supported
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
    else:
        dtype = torch.float32

    print(f"Loading base model from: {BASE_MODEL_PATH}")
    print(f"Loading adapter from:    {ADAPTER_PATH}")
    print(f"Using dtype:             {dtype}")
    print(f"Generation batch size:   {GEN_BATCH_SIZE}")

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=dtype,
        device_map="auto",
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()

    # -------------------------
    # Helper: build split rows
    # -------------------------
    def build_split(name: str, idx_list: List[int]) -> List[Dict[str, Any]]:
        rows = []
        for i in idx_list:
            ex = ds[int(i)]
            q = str(ex[q_col])
            a = str(ex[a_col])
            rows.append({
                "id": f"{name}_{i}",
                "question": q,
                "answer_original": a,
            })
        return rows

    train_rows = build_split("train", idx_train)
    val_rows = build_split("val", idx_val)
    test_rows = build_split("test", idx_test)

    # -------------------------
    # Translate answers for each split
    # -------------------------
    def translate_rows(rows: List[Dict[str, Any]], split_name: str) -> List[Dict[str, Any]]:
        out_rows = []
        for s in tqdm(range(0, len(rows), GEN_BATCH_SIZE), desc=f"Translating {split_name}"):
            batch = rows[s:s + GEN_BATCH_SIZE]
            answers = [r["answer_original"] for r in batch]
            yoda_answers = translate_batch(model, tokenizer, answers)
            for r, y in zip(batch, yoda_answers):
                r2 = dict(r)
                r2["answer_yoda"] = y
                out_rows.append(r2)
        return out_rows

    train_out = translate_rows(train_rows, "train")
    val_out = translate_rows(val_rows, "val")
    test_out = translate_rows(test_rows, "test")

    # -------------------------
    # Save outputs
    # -------------------------
    write_jsonl(os.path.join(out_dir, "yoda_train.jsonl"), train_out)
    write_jsonl(os.path.join(out_dir, "yoda_val.jsonl"), val_out)
    write_jsonl(os.path.join(out_dir, "yoda_test.jsonl"), test_out)

    pd.DataFrame(train_out).to_csv(os.path.join(out_dir, "yoda_train.csv"), index=False, encoding="utf-8")
    pd.DataFrame(val_out).to_csv(os.path.join(out_dir, "yoda_val.csv"), index=False, encoding="utf-8")
    pd.DataFrame(test_out).to_csv(os.path.join(out_dir, "yoda_test.csv"), index=False, encoding="utf-8")

    # -------------------------
    # Save 3 examples (deliverable)
    # -------------------------
    demo = []
    for ex in (train_out[:1] + val_out[:1] + test_out[:1]):
        demo.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer_original": ex["answer_original"],
            "answer_yoda": ex["answer_yoda"],
        })
    write_json(os.path.join(out_dir, "samples_preview.json"), demo)

    md = []
    md.append("# Q3 Synthetic Dataset Examples (3)\n")
    md.append(f"- Source dataset (HF): `{HF_DATASET}` (config `{HF_CONFIG}`)\n")
    md.append(f"- Loaded offline from: `{LOCAL_PARQUET}`\n")
    md.append(f"- Split sizes: train={N_TRAIN}, val={N_VAL}, test={N_TEST}\n")
    md.append(f"- Base model: `{BASE_MODEL_PATH}`\n")
    md.append(f"- Adapter: `{ADAPTER_PATH}`\n")
    md.append("")
    for i, ex in enumerate(demo, 1):
        md.append(f"## Example {i}")
        md.append(f"**Question:** {ex['question']}\n")
        md.append("**Original answer:**")
        md.append("```")
        md.append(ex["answer_original"])
        md.append("```")
        md.append("**Yoda-style answer:**")
        md.append("```")
        md.append(ex["answer_yoda"])
        md.append("```")
        md.append("")
    with open(os.path.join(out_dir, "demo_3_examples.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print("=" * 80)
    print("Q3 DONE. Saved to:")
    print(out_dir)
    print("Key outputs: yoda_train/val/test.(jsonl,csv) + demo_3_examples.md")
    print("=" * 80)


if __name__ == "__main__":
    main()
