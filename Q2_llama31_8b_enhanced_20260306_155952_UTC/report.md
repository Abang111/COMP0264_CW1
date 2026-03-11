# Q2 LoRA SFT Record

- Run ID: `Q2_llama31_8b_enhanced_20260306_155952_UTC`
- Model: `/workspace/tbx/Meta-Llama-3.1-8B-Instruct/`
- Dataset: `/workspace/tbx/yoda_sentences/sentences.csv`
- Dtype: `torch.bfloat16`
- Train size: `648`  |  Val size: `72`
- Hyperparams: epochs=5, lr=0.0001, weight_decay=0.01, bs=2, grad_accum=2, max_len=256, warmup_steps=30, save_steps=50

- Best checkpoint: `./Q2_records/Q2_llama31_8b_enhanced_20260306_155952_UTC/checkpoints/checkpoint-150`  |  Best eval loss: `0.23438549041748047`

- Demo mode: `hard`  |  Demo N: `15`

## Demo (Before vs After)

(Full demo saved in `demo_before_after.md`)
