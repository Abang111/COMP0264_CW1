#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Q3 - Dataset Generation (Synthetic QA in Yoda style) [COMMONSENSEQA OFFLINE PARQUET VERSION]

We use the trained translator from Q2 (LoRA adapter) to translate answers
of CommonsenseQA into Yoda-style.

Source dataset:
  CommonsenseQA (loaded OFFLINE from local parquet files)

Local files:
  /workspace/tbx/commonsense_qa/data/train-00000-of-00001.parquet
  /workspace/tbx/commonsense_qa/data/validation-00000-of-00001.parquet

Design:
- train: random subset of official train, size=500
- val:   random subset of official validation, size=200
- test:  random subset of remaining official validation, size=500
         (official test is not used because it has no answerKey)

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
import re
import json
import random
import platform
from datetime import datetime
from typing import Dict, Any, List

import torch
import pandas as pd
from tqdm import tqdm

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =========================
# USER SETTINGS
# =========================
BASE_MODEL_PATH = "/workspace/tbx/Meta-Llama-3.1-8B-Instruct/"
ADAPTER_PATH = "/workspace/tbx/Q2_records/Q2_llama31_8b_earlystop_20260306_172931_UTC/adapter/"

SOURCE_DATASET_NAME = "commonsense_qa"
SOURCE_DATASET_FORMAT = "local_parquet_offline"

LOCAL_TRAIN_PARQUET = "/workspace/tbx/commonsense_qa/data/train-00000-of-00001.parquet"
LOCAL_VAL_PARQUET   = "/workspace/tbx/commonsense_qa/data/validation-00000-of-00001.parquet"

# subset sizes
N_TRAIN = 500
N_VAL = 200
N_TEST = 500
SEED = 42

# generation
# 8B 建议先保守一点，显存够再调到 2
GEN_BATCH_SIZE = 2
MAX_NEW_TOKENS = 128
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
# CommonsenseQA helpers
# =========================
def format_question_with_choices(question_text: str, choices_dict: Dict[str, Any]) -> str:
    labels = choices_dict.get("label", [])
    texts = choices_dict.get("text", [])
    pairs = []
    for lab, txt in zip(labels, texts):
        pairs.append(f"{lab}. {txt}")
    options_str = "\n".join(pairs)
    return f"{question_text}\nChoices:\n{options_str}"

def get_correct_answer_text(example: Dict[str, Any]) -> str:
    answer_key = str(example["answerKey"]).strip()
    choices = example["choices"]

    labels = choices["label"]
    texts = choices["text"]

    label_to_text = {str(lab).strip(): str(txt) for lab, txt in zip(labels, texts)}

    if answer_key == "":
        raise ValueError("This example has empty answerKey. It should not happen in labeled splits.")
    if answer_key not in label_to_text:
        raise ValueError(f"answerKey={answer_key} not found in choices labels={labels}")

    return label_to_text[answer_key]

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
        r'^\s*assistant\s*\n+',
        r'^\s*translated text\s*:\s*',
        r'^\s*translation\s*:\s*',
    ]
    for p in patterns:
        t = re.sub(p, '', t, flags=re.IGNORECASE)

    return t.strip()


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

    results = []
    for i in range(out.shape[0]):
        input_len_i = int(enc["attention_mask"][i].sum().item())
        gen_ids = out[i][input_len_i:]
        decoded = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        decoded = normalize_generated_text(decoded)
        results.append(decoded)

    return results


# =========================
# Main
# =========================
def main():
    set_seed(SEED)

    run_id = datetime.utcnow().strftime("Q3_%Y%m%d_%H%M%S_UTC")
    out_dir = os.path.join(OUT_ROOT, run_id)
    ensure_dir(out_dir)

    write_json(os.path.join(out_dir, "env.json"), get_env_info())
    write_json(os.path.join(out_dir, "run_config.json"), {
        "base_model_path": BASE_MODEL_PATH,
        "adapter_path": ADAPTER_PATH,
        "source_dataset_name": SOURCE_DATASET_NAME,
        "source_dataset_format": SOURCE_DATASET_FORMAT,
        "local_train_parquet": LOCAL_TRAIN_PARQUET,
        "local_val_parquet": LOCAL_VAL_PARQUET,
        "seed": SEED,
        "subset_sizes": {
            "train": N_TRAIN,
            "val": N_VAL,
            "test": N_TEST,
        },
        "generation": {
            "batch_size": GEN_BATCH_SIZE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE
        },
        "notes": (
            "Q3: translate CommonsenseQA correct answers into Yoda style using Q2 translator adapter. "
            "Train uses random subset from official train. "
            "Val and test are both sampled from official validation because official test has no answerKey."
        ),
    })

    # -------------------------
    # Load dataset OFFLINE from local parquet
    # -------------------------
    for p in [LOCAL_TRAIN_PARQUET, LOCAL_VAL_PARQUET]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Local parquet not found: {p}")

    if not os.path.exists(BASE_MODEL_PATH):
        raise FileNotFoundError(f"Base model path not found: {BASE_MODEL_PATH}")

    if not os.path.exists(ADAPTER_PATH):
        raise FileNotFoundError(f"Adapter path not found: {ADAPTER_PATH}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    ds_train = load_dataset(
        "parquet",
        data_files={"train": LOCAL_TRAIN_PARQUET},
        split="train",
    )
    ds_val_full = load_dataset(
        "parquet",
        data_files={"validation": LOCAL_VAL_PARQUET},
        split="validation",
    )

    write_json(os.path.join(out_dir, "source_dataset_info.json"), {
        "dataset_name": SOURCE_DATASET_NAME,
        "loaded_from": SOURCE_DATASET_FORMAT,
        "train_parquet": LOCAL_TRAIN_PARQUET,
        "validation_parquet": LOCAL_VAL_PARQUET,
        "num_rows": {
            "train_full": int(len(ds_train)),
            "validation_full": int(len(ds_val_full)),
        },
        "columns": {
            "train": list(ds_train.features.keys()),
            "validation": list(ds_val_full.features.keys()),
        },
        "effective_generation_splits": {
            "train_source": "official_train_random_subset",
            "val_source": "official_validation_random_subset",
            "test_source": "official_validation_random_subset_remaining",
            "official_test_source": "not_used_no_answerKey"
        },
        "expected_commonsenseqa_fields": ["id", "question", "question_concept", "choices", "answerKey"],
    })

    print("Train columns:", list(ds_train.features.keys()))
    print("Val columns:", list(ds_val_full.features.keys()))
    print("Train example[0]:", ds_train[0])

    # -------------------------
    # Sample indices
    # -------------------------
    if len(ds_train) < N_TRAIN:
        raise ValueError(f"Not enough train samples: have {len(ds_train)}, need {N_TRAIN}")

    if len(ds_val_full) < (N_VAL + N_TEST):
        raise ValueError(
            f"Not enough validation samples to create val+test: "
            f"have {len(ds_val_full)}, need {N_VAL + N_TEST}"
        )

    all_train_idx = list(range(len(ds_train)))
    random.Random(SEED).shuffle(all_train_idx)
    idx_train = all_train_idx[:N_TRAIN]

    all_val_idx = list(range(len(ds_val_full)))
    random.Random(SEED).shuffle(all_val_idx)
    idx_val = all_val_idx[:N_VAL]
    idx_test = all_val_idx[N_VAL:N_VAL + N_TEST]

    # -------------------------
    # Load model + adapter
    # -------------------------
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    def build_split(split_name: str, ds, idx_list: List[int]) -> List[Dict[str, Any]]:
        rows = []
        for i in idx_list:
            ex = ds[int(i)]

            question_text = str(ex["question"]).strip()
            answer_text = get_correct_answer_text(ex)
            question_formatted = format_question_with_choices(question_text, ex["choices"])

            rows.append({
                "id": f"{split_name}_{i}",
                "source_id": str(ex["id"]),
                "question": question_formatted,
                "answer_original": answer_text,
                "answer_key": str(ex["answerKey"]).strip(),
                "question_concept": str(ex.get("question_concept", "")),
            })
        return rows

    train_rows = build_split("train", ds_train, idx_train)
    val_rows = build_split("val", ds_val_full, idx_val)
    test_rows = build_split("test", ds_val_full, idx_test)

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

    pd.DataFrame(train_out).to_csv(
        os.path.join(out_dir, "yoda_train.csv"),
        index=False,
        encoding="utf-8"
    )
    pd.DataFrame(val_out).to_csv(
        os.path.join(out_dir, "yoda_val.csv"),
        index=False,
        encoding="utf-8"
    )
    pd.DataFrame(test_out).to_csv(
        os.path.join(out_dir, "yoda_test.csv"),
        index=False,
        encoding="utf-8"
    )

    # -------------------------
    # Save 3 examples (deliverable)
    # 1 from train + 1 from val + 1 from test
    # -------------------------
    demo = []

    if len(train_out) > 0:
        ex = train_out[0]
        demo.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer_key": ex["answer_key"],
            "answer_original": ex["answer_original"],
            "answer_yoda": ex["answer_yoda"],
        })

    if len(val_out) > 0:
        ex = val_out[0]
        demo.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer_key": ex["answer_key"],
            "answer_original": ex["answer_original"],
            "answer_yoda": ex["answer_yoda"],
        })

    if len(test_out) > 0:
        ex = test_out[0]
        demo.append({
            "id": ex["id"],
            "question": ex["question"],
            "answer_key": ex["answer_key"],
            "answer_original": ex["answer_original"],
            "answer_yoda": ex["answer_yoda"],
        })

    write_json(os.path.join(out_dir, "samples_preview.json"), demo)

    md = []
    md.append("# Q3 Synthetic Dataset Examples (3)\n")
    md.append(f"- Source dataset: `{SOURCE_DATASET_NAME}`")
    md.append(f"- Loaded offline from:")
    md.append(f"  - train: `{LOCAL_TRAIN_PARQUET}`")
    md.append(f"  - val: `{LOCAL_VAL_PARQUET}`")
    md.append(f"- Train subset size: {N_TRAIN}")
    md.append(f"- Validation subset size: {N_VAL}")
    md.append(f"- Test subset size: {N_TEST}")
    md.append(f"- Official test split: not used (no answerKey)")
    md.append(f"- Base model: `{BASE_MODEL_PATH}`")
    md.append(f"- Adapter: `{ADAPTER_PATH}`")
    md.append("")

    for i, ex in enumerate(demo, 1):
        md.append(f"## Example {i}")
        md.append("**Question:**")
        md.append("```")
        md.append(ex["question"])
        md.append("```")
        md.append(f"**Correct option label:** {ex['answer_key']}")
        md.append("")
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
