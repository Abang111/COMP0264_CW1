#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Q1 Baseline Inference Recorder (COMP0264 style)

- Model: /workspace/tbx/Llama-3.2-3B-Instruct/
- Runs a few example questions
- Records:
  - prompts (preview), answers
  - latency (s), peak VRAM (MB)
  - model path, generation config
  - GPU info / torch / transformers versions
- Saves everything into a single output folder
"""

import os
import json
import time
import platform
from datetime import datetime
from typing import Dict, List, Any

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------
# User settings
# -----------------------------
MODEL_PATH = "/workspace/tbx/Llama-3.2-3B-Instruct/"

QUESTIONS = [
    "who sang what in the world's come over you",
    "where did they film diary of a wimpy kid",
    "when did fosters home for imaginary friends start",
]

GEN_CONFIG = {
    "max_new_tokens": 128,
    "temperature": 0.0,   # baseline deterministic
    "top_p": 1.0,
}

OUT_ROOT = "./Q1_records"  # will create a timestamped folder inside


# -----------------------------
# Helpers
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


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


def build_messages(question: str) -> List[Dict[str, str]]:
    system = (
        "You are a helpful assistant. Answer the user's question using the provided context if any. "
        "If no context is provided, answer from general knowledge. Keep the answer concise and factual."
    )
    user = f"Question: {question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


@torch.no_grad()
def run_one(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> Dict[str, Any]:
    # VRAM stats reset
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    messages = build_messages(question)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0.0

    t0 = time.time()
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tokenizer.eos_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()

    gen_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    peak_vram_mb = None
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

    return {
        "question": question,
        "prompt": prompt_text,
        "prompt_preview_400": prompt_text[:400] + ("..." if len(prompt_text) > 400 else ""),
        "answer": gen_text,
        "latency_s": t1 - t0,
        "peak_vram_mb": peak_vram_mb,
    }


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# -----------------------------
# Main
# -----------------------------
def main():
    # Create output folder
    run_id = datetime.utcnow().strftime("Q1_%Y%m%d_%H%M%S_UTC")
    out_dir = os.path.join(OUT_ROOT, run_id)
    ensure_dir(out_dir)

    # Save environment + config
    env_info = get_env_info()
    config = {
        "model_path": MODEL_PATH,
        "questions": QUESTIONS,
        "generation_config": GEN_CONFIG,
        "notes": "Baseline inference for Q1: record outputs, latency, peak VRAM.",
    }
    write_json(os.path.join(out_dir, "env_info.json"), env_info)
    write_json(os.path.join(out_dir, "run_config.json"), config)

    # Load model/tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)

    # choose dtype
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        dtype = torch.bfloat16
    else:
        dtype = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()

    # Run
    results = []
    for q in QUESTIONS:
        r = run_one(
            model=model,
            tokenizer=tokenizer,
            question=q,
            max_new_tokens=GEN_CONFIG["max_new_tokens"],
            temperature=GEN_CONFIG["temperature"],
            top_p=GEN_CONFIG["top_p"],
        )
        results.append(r)

    # Save raw results
    write_jsonl(os.path.join(out_dir, "results.jsonl"), results)

    # Save csv summary
    df = pd.DataFrame([{
        "question": r["question"],
        "latency_s": r["latency_s"],
        "peak_vram_mb": r["peak_vram_mb"],
        "answer": r["answer"],
    } for r in results])
    df.to_csv(os.path.join(out_dir, "results.csv"), index=False, encoding="utf-8")

    # Save a human-friendly markdown report
    lines = []
    lines.append(f"# Q1 Baseline Inference Record\n")
    lines.append(f"- Run ID: `{run_id}`")
    lines.append(f"- Model: `{MODEL_PATH}`")
    lines.append(f"- Dtype: `{str(dtype)}`")
    lines.append(f"- Generation config: `{GEN_CONFIG}`\n")
    lines.append("## Environment\n")
    for k, v in env_info.items():
        lines.append(f"- **{k}**: {v}")
    lines.append("\n## Results (summary)\n")
    lines.append(df.to_markdown(index=False))
    lines.append("\n## Per-example details\n")
    for i, r in enumerate(results, 1):
        lines.append(f"\n### Example {i}\n")
        lines.append(f"**Question:** {r['question']}\n")
        lines.append(f"**Latency (s):** {r['latency_s']:.4f}\n")
        pv = "N/A" if r["peak_vram_mb"] is None else f"{r['peak_vram_mb']:.1f}"
        lines.append(f"**Peak VRAM (MB):** {pv}\n")
        lines.append("**Prompt (preview):**\n")
        lines.append("```")
        lines.append(r["prompt_preview_400"])
        lines.append("```")
        lines.append("**Answer:**\n")
        lines.append("```")
        lines.append(r["answer"])
        lines.append("```")

    write_text(os.path.join(out_dir, "report.md"), "\n".join(lines))

    # Also save full prompts to separate files (optional but nice for auditing)
    prompts_dir = os.path.join(out_dir, "prompts_full")
    ensure_dir(prompts_dir)
    for idx, r in enumerate(results, 1):
        write_text(os.path.join(prompts_dir, f"prompt_{idx:02d}.txt"), r["prompt"])

    print("=" * 80)
    print("Done! Q1 records saved to:")
    print(out_dir)
    print("Files created:")
    print(" - env_info.json")
    print(" - run_config.json")
    print(" - results.jsonl")
    print(" - results.csv")
    print(" - report.md")
    print(" - prompts_full/prompt_*.txt")
    print("=" * 80)


if __name__ == "__main__":
    main()
