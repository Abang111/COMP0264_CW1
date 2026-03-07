# Q1 Baseline Inference Record

- Run ID: `Q1_20260226_143415_UTC`
- Model: `/workspace/tbx/Llama-3.2-3B-Instruct/`
- Dtype: `torch.bfloat16`
- Generation config: `{'max_new_tokens': 128, 'temperature': 0.0, 'top_p': 1.0}`

## Environment

- **timestamp_utc**: 2026-02-26 14:34:15
- **python**: 3.10.19
- **platform**: Linux-5.15.0-140-generic-x86_64-with-glibc2.35
- **torch_version**: 2.5.1+cu121
- **cuda_available**: True
- **cuda_device_count**: 1
- **cuda_device_name_0**: NVIDIA GeForce RTX 3090
- **cuda_capability_0**: (8, 6)
- **cuda_total_vram_mb_0**: 24135.2

## Results (summary)

| question                                          |   latency_s |   peak_vram_mb | answer                                                                                                                                                                                                                                                                                                                                   |
|:--------------------------------------------------|------------:|---------------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| who sang what in the world's come over you        |    1.64227  |        6151.66 | I couldn't find any information on a song called "The World's Come Over You" that is widely recognized. Could you provide more context or details about the song, such as the genre, era, or artist?                                                                                                                                     |
| where did they film diary of a wimpy kid          |    0.575284 |        6151.8  | The Diary of a Wimpy Kid film series was primarily filmed in Vancouver, British Columbia, Canada.                                                                                                                                                                                                                                        |
| when did fosters home for imaginary friends start |    1.99487  |        6154.48 | I couldn't find any information on a well-known TV show or media franchise called "Fosters Home for Imaginary Friends." However, I did find a TV show called "Foster's Home for Imaginary Friends" that aired from 2004 to 2009. It was an American animated television series created by Craig McCracken that aired on Cartoon Network. |

## Per-example details


### Example 1

**Question:** who sang what in the world's come over you

**Latency (s):** 1.6423

**Peak VRAM (MB):** 6151.7

**Prompt (preview):**

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Feb 2026

You are a helpful assistant. Answer the user's question using the provided context if any. If no context is provided, answer from general knowledge. Keep the answer concise and factual.<|eot_id|><|start_header_id|>user<|end_header_id|>

Question: who sang what in the world's ...
```
**Answer:**

```
I couldn't find any information on a song called "The World's Come Over You" that is widely recognized. Could you provide more context or details about the song, such as the genre, era, or artist?
```

### Example 2

**Question:** where did they film diary of a wimpy kid

**Latency (s):** 0.5753

**Peak VRAM (MB):** 6151.8

**Prompt (preview):**

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Feb 2026

You are a helpful assistant. Answer the user's question using the provided context if any. If no context is provided, answer from general knowledge. Keep the answer concise and factual.<|eot_id|><|start_header_id|>user<|end_header_id|>

Question: where did they film diary of ...
```
**Answer:**

```
The Diary of a Wimpy Kid film series was primarily filmed in Vancouver, British Columbia, Canada.
```

### Example 3

**Question:** when did fosters home for imaginary friends start

**Latency (s):** 1.9949

**Peak VRAM (MB):** 6154.5

**Prompt (preview):**

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Feb 2026

You are a helpful assistant. Answer the user's question using the provided context if any. If no context is provided, answer from general knowledge. Keep the answer concise and factual.<|eot_id|><|start_header_id|>user<|end_header_id|>

Question: when did fosters home for ima...
```
**Answer:**

```
I couldn't find any information on a well-known TV show or media franchise called "Fosters Home for Imaginary Friends." However, I did find a TV show called "Foster's Home for Imaginary Friends" that aired from 2004 to 2009. It was an American animated television series created by Craig McCracken that aired on Cartoon Network.
```