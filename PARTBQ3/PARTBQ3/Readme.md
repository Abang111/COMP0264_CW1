# RL 微调模型交接说明

我这边已经在 **SFT 的 LLaMA 模型基础上完成了 GRPO 的 RL 微调**，并把训练后的 **LoRA adapter** 保存到了 `final_model` 文件夹里。

这次训练的整体流程是：

1. ## 基础模型

使用的是 **SFT 版本的 LLaMA 模型**作为初始模型。

2. ## RL 训练方法

使用的是 **GRPO (Generalized Reinforcement Policy Optimization)**。

训练配置大致是：

- learning_rate = `5e-6`
- batch_size = `1`
- gradient_accumulation = `4`
- num_generations = `4`
- max_completion_length = `96`
- epochs = `1`

训练过程中：

每个 prompt 会生成 **4 个 candidate completions**，
然后根据 reward function 进行优化。

3. ## Reward 设计

reward 由两个部分组成：

correctness_reward

判断回答是否正确。

format_reward

检查回答格式。

最终 reward：

```
total_reward = correctness_reward + 0.2 * format_reward
```

4. ## 训练数据

最后Q3生成的数据集/llama3.2-3b基于natural_questions

5. ## 参数更新情况

训练结束后检查了 LoRA 参数变化：

```
changed tensors: 392
total abs diff: 1513.8762466311455
max single diff: 0.0005280377808958292
```

6. ## 保存的模型

保存的是 **RL 训练后的 LoRA adapter**。

包含文件：

```
adapter_model.safetensors
adapter_config.json
tokenizer.json
tokenizer_config.json
chat_template.jinja
```

其中：

最重要的是：

```
adapter_model.safetensors
adapter_config.json
```

7. ## 如何加载这个模型

需要：

- 原始 **base LLaMA 模型**
- 这个 **adapter**

加载方式：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("base_model_name")

tokenizer = AutoTokenizer.from_pretrained("final_model")

model = PeftModel.from_pretrained(
    base_model,
    "final_model"
)
```

这样得到的模型就是：

```
base LLaMA
+ RL 微调后的 LoRA adapter
```

8. ## 当前状态

目前已经完成：

- RL 训练流程搭建
- reward function 实现
- GRPO 训练
- adapter 保存
- before / after 输出对比

