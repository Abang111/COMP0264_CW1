#!/usr/bin/env python3
"""
Local smoke test for PartB_Q4_GRPO.ipynb logic.

Uses:
  - distilgpt2 (tiny, no HF token needed) instead of Llama-3.2-3B
  - 10 rows of real data
  - No 4-bit quantization (bitsandbytes requires CUDA)
  - 2 GRPO steps only

Run: python3 test_local.py
Expected: all stages complete without error in ~2-5 minutes on CPU.
"""

import os, re, random, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from typing import List, Dict, Any
warnings.filterwarnings("ignore")

# ── CONFIG (miniature version) ────────────────────────────────────────────────
TINY_MODEL      = "distilgpt2"      # no HF token, CPU-friendly
DATA_DIR        = "./Datasets_3b_processed"
N_ROWS          = 10                # tiny subset
W_CORRECT, W_FORMAT, W_STYLE = 0.4, 0.2, 0.4
MAX_NEW_TOKENS  = 32
SEED            = 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cpu"
print(f"PyTorch: {torch.__version__} | device: {DEVICE}")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: Load data
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[1/6] Loading data...")
train_df = pd.read_csv(f"{DATA_DIR}/yoda_train.csv").head(N_ROWS)
val_df   = pd.read_csv(f"{DATA_DIR}/yoda_val.csv").head(N_ROWS)
test_df  = pd.read_csv(f"{DATA_DIR}/yoda_test.csv").head(N_ROWS)
print(f"  train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
assert list(train_df.columns) == ["id","question","answer_original","answer_yoda"], \
    f"Unexpected columns: {list(train_df.columns)}"
print("  ✅ data OK")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: Train Yoda classifier (DistilBERT)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[2/6] Training Yoda style classifier (DistilBERT)...")
from transformers import (
    DistilBertTokenizerFast, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, TrainerCallback,
)
from datasets import Dataset
import evaluate

def build_clf_dataset(df):
    rows = []
    for _, r in df.iterrows():
        rows.append({"text": str(r["answer_yoda"]),     "label": 1})
        rows.append({"text": str(r["answer_original"]), "label": 0})
    random.shuffle(rows)
    return Dataset.from_list(rows)

clf_train_ds = build_clf_dataset(train_df)
clf_val_ds   = build_clf_dataset(val_df)
clf_test_ds  = build_clf_dataset(test_df)

clf_tok = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return clf_tok(batch["text"], truncation=True, padding="max_length", max_length=64)

clf_train_ds = clf_train_ds.map(tokenize, batched=True)
clf_val_ds   = clf_val_ds.map(tokenize, batched=True)
clf_test_ds  = clf_test_ds.map(tokenize, batched=True)
for ds in [clf_train_ds, clf_val_ds, clf_test_ds]:
    ds.set_format(type="torch", columns=["input_ids","attention_mask","label"])

clf_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)
acc_metric = evaluate.load("accuracy")

def compute_metrics(ep):
    preds = np.argmax(ep.predictions, axis=-1)
    return acc_metric.compute(predictions=preds, references=ep.label_ids)

clf_args = TrainingArguments(
    output_dir="./tmp_clf",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=5,
    report_to="none",
    seed=SEED,
    use_cpu=True,
)
clf_trainer = Trainer(
    model=clf_model,
    args=clf_args,
    train_dataset=clf_train_ds,
    eval_dataset=clf_val_ds,
    compute_metrics=compute_metrics,
)
clf_trainer.train()
test_res = clf_trainer.evaluate(clf_test_ds)
print(f"  Test accuracy: {test_res['eval_accuracy']:.4f}")
print("  ✅ classifier OK")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3: Reward functions
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[3/6] Testing reward functions...")
from sentence_transformers import SentenceTransformer

sbert = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
clf_model.eval()

def correctness_reward(response: str, gold: str) -> float:
    if not response.strip() or not gold.strip():
        return 0.0
    embs = sbert.encode([response, gold], convert_to_tensor=True, device="cpu")
    sim = F.cosine_similarity(embs[0].unsqueeze(0), embs[1].unsqueeze(0)).item()
    return float(max(0.0, sim))

def format_reward(response: str) -> float:
    if not response.strip():
        return 0.0
    score = 0.0
    if sum(1 for c in response if c.isprintable()) / len(response) >= 0.90:
        score += 0.5
    sentences = re.split(r'(?<=[.!?])\s+', response.strip())
    if any(s and s[0].isupper() for s in sentences):
        score += 0.5
    return score

@torch.no_grad()
def style_reward(response: str) -> float:
    if not response.strip():
        return 0.0
    enc = clf_tok(response, return_tensors="pt", truncation=True,
                  padding="max_length", max_length=64)
    logits = clf_model(**enc).logits
    return float(torch.softmax(logits, dim=-1)[0, 1].item())

def composite_reward(response, gold):
    c = correctness_reward(response, gold)
    f = format_reward(response)
    s = style_reward(response)
    total = W_CORRECT*c + W_FORMAT*f + W_STYLE*s
    return {"correctness": c, "format": f, "style": s, "total": total}

test_resp = "Answer, I will. Strong with the Force, this question is."
test_gold = "The answer is forty-two."
scores = composite_reward(test_resp, test_gold)
print(f"  Sanity check: {scores}")
assert all(0.0 <= v <= 1.0 for v in scores.values()), "Reward out of range!"
print("  ✅ reward functions OK")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4: Load tiny base model (distilgpt2, no QLoRA needed on CPU)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[4/6] Loading tiny base model (distilgpt2)...")
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

tokenizer = AutoTokenizer.from_pretrained(TINY_MODEL)
tokenizer.pad_token    = tokenizer.eos_token
tokenizer.padding_side = "left"

base_model = AutoModelForCausalLM.from_pretrained(TINY_MODEL)
base_model.config.pad_token_id = tokenizer.pad_token_id
base_model.config.use_cache    = False

lora_config = LoraConfig(
    r=4, lora_alpha=8,
    target_modules=["c_attn"],   # distilgpt2 uses c_attn
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
print("  ✅ model + LoRA OK")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5: Build GRPO dataset & reward_fn
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[5/6] Building GRPO dataset...")

SYSTEM_PROMPT = "You are a helpful assistant that always responds in Yoda-style English."

def build_prompt(question: str) -> str:
    return f"{SYSTEM_PROMPT}\n\nUser: {question}\nAssistant:"

reward_log: List[Dict[str, Any]] = []
_step_counter = {"n": 0}

def grpo_reward_fn_logged(
    completions: List[str],
    answer_original: List[str],
    **kwargs,
) -> List[float]:
    rewards, batch_c, batch_f, batch_s, batch_t = [], [], [], [], []
    for resp, gold in zip(completions, answer_original):
        sc = composite_reward(resp, str(gold))
        rewards.append(sc["total"])
        batch_c.append(sc["correctness"]); batch_f.append(sc["format"])
        batch_s.append(sc["style"]);       batch_t.append(sc["total"])
    _step_counter["n"] += 1
    reward_log.append({
        "step": _step_counter["n"],
        "total": float(np.mean(batch_t)),
        "correctness": float(np.mean(batch_c)),
        "format": float(np.mean(batch_f)),
        "style": float(np.mean(batch_s)),
    })
    return rewards

grpo_dataset = Dataset.from_list([
    {"prompt": build_prompt(row["question"]),
     "answer_original": str(row["answer_original"])}
    for _, row in train_df.iterrows()
])
print(f"  Dataset: {len(grpo_dataset)} examples")
print(f"  Sample prompt: {grpo_dataset[0]['prompt'][:80]}...")

# Sanity-check reward_fn signature
dummy_completions    = ["Yoda speak I do, yes."] * 2
dummy_gold           = list(train_df["answer_original"].head(2).values)
dummy_rewards        = grpo_reward_fn_logged(dummy_completions, dummy_gold)
assert len(dummy_rewards) == 2
assert len(reward_log) == 1
print(f"  reward_fn output: {[round(r,3) for r in dummy_rewards]}")
print("  ✅ dataset + reward_fn OK")

# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 6: 2 steps of GRPO (CPU, no quantisation)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[6/6] Running 2 GRPO steps (CPU)...")
from trl import GRPOTrainer, GRPOConfig

grpo_config = GRPOConfig(
    num_generations=2,
    max_completion_length=16,   # very short for CPU speed
    per_device_train_batch_size=2,  # must be divisible by num_generations
    gradient_accumulation_steps=1,
    num_train_epochs=1,
    max_steps=1,                # only 1 step
    learning_rate=5e-6,
    logging_steps=1,
    output_dir="./tmp_grpo",
    save_strategy="no",
    report_to="none",
    seed=SEED,
    use_cpu=True,
)

trainer = GRPOTrainer(
    model=model,
    args=grpo_config,
    reward_funcs=grpo_reward_fn_logged,
    train_dataset=grpo_dataset,
    processing_class=tokenizer,
)
train_result = trainer.train()
print(f"  Steps completed: {train_result.global_step}")
print(f"  reward_log entries: {len(reward_log)}")
assert train_result.global_step >= 1, f"Expected ≥1 steps, got {train_result.global_step}"
print("  ✅ GRPO training OK")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("ALL 6 STAGES PASSED ✅")
print("Safe to run the full notebook on Colab.")
print("="*60)
