# partB_Q3.ipynb — README

本说明针对 **Part B Q3** 的 Jupyter Notebook：`partB_Q3.ipynb`。

## 内容概览

- **Q3: Training the SFT Model with RL [12 marks]**  
  在 Part A Q4 的 SFT 模型基础上，用 **RLVR**（此处为 GRPO）做强化学习微调，仅使用 **正确性（correctness）** 与 **格式（format）** 两种奖励。

### Notebook 结构（共 39 个 cell）

1. **奖励定义**  
   - `correctness_reward`（含 yoda/math/mcq）、`format_reward`  
   - 使用 `sentence_transformers`（all-MiniLM-L6-v2）做语义相似度。

2. **加载 SFT 模型（Part A Q4）**  
   - 挂载 Google Drive、Hugging Face 登录。  
   - 路径：`base_model_name`、`adapter_dir`（默认 Colab Drive 路径）。  
   - 加载 tokenizer、base model、PEFT adapter，并做两次 sanity check 生成。

3. **RLVR 训练（correctness + format only）**  
   - 读取 `yoda_train.csv` / `yoda_val.csv`（需有 `question`、`answer_original`）。  
   - 定义 `calculate_rewards`，构建 `train_dataset` / `eval_dataset`。  
   - 使用 `GRPOTrainer` + `RewardLoggingCallback` 训练，将每步 reward 写入 `reward_step_log.csv`。

4. **画训练曲线**  
   - 总奖励 vs steps。  
   - correctness / format 分量 vs steps。

5. **生成 RLVR 前后对比示例**  
   - 保存最终模型到 `FINAL_MODEL_DIR`。  
   - 对 3 个示例问题分别生成「训练前 / 训练后」输出并合并为 `compare_df`。

## 运行环境

- **推荐**：Google Colab（已包含 Drive 与 HF token 用法）。
- **依赖**：  
  `transformers`, `peft`, `accelerate`, `datasets`, `trl`, `pandas`, `matplotlib`, `sentence-transformers`  
  若报错可尝试：  
  `!pip install -q -U transformers peft accelerate datasets trl pandas matplotlib sentence-transformers`

## 运行前准备

1. **Google Drive**  
   - 第一个 code cell 会执行 `drive.mount('/content/drive')`，需在 Colab 中授权。

2. **Hugging Face**  
   - 在 Colab Secrets 中配置 `HF_TOKEN`（或把 token 写进 notebook 并调用 `login(token=...)`）。  
   - 对 `meta-llama/Llama-3.2-3B-Instruct` 需在 HF 网页同意模型协议。

3. **路径**  
   - 默认数据与模型路径指向 Drive：  
     - `TRAIN_CSV` / `VAL_CSV`：`/content/drive/MyDrive/comp256/data/`  
     - `adapter_dir`：`/content/drive/MyDrive/comp256/PartA4_adapter`  
     - `OUTPUT_DIR`：`/content/drive/MyDrive/comp256/PartB_Q3_GRPO`  
   - 若你的目录不同，在对应 cell 中修改上述变量即可。

## 交付物（与 Q3 要求对应）

- **训练曲线**：总奖励 + correctness / format 分量随 steps 的曲线（notebook 中已画图）。  
- **3 个示例前后对比**：`compare_df` 中为每个示例的 question、before_output、after_output，可复制到报告中的 “Examples Before and After RLVR” 部分。

## 同目录下的 .py 版本

本目录另有从该 notebook 转换出的多文件 Python 版本（`config.py`、`reward.py`、`model_loader.py`、`train_rlvr.py`、`plot_curves.py`、`generate_examples.py`、`main.py`）及总览说明，见 **`README.md`**。
