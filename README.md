# COMP0264_CW1
This is for UCL comp0264 group coursework


## 2026.3.7更新日志 (Bangxu Tian)
完成了Part1的Q1,Q2,Q3.
8b和3b各对于natural-questions和commonsense_qa各跑了一份，最后生成的数据集在文件夹“最后Q3生成的数据集”里面.

## 2026.3.7更新日志（Qingqing Liu）
- 设计可量化的Yoda数据集评估方法，量化评估了Bangxu Tians生成的4个数据集质量；
- **【评估结果】：最终推荐使用 `llama_8b_commonsense`数据集。**
- 该数据集Yoda风格转换效果最显著（Yoda语气关键词组比例最高），且答案文本保留率83%（表明Part B的correctness reward可以直接用字符串匹配实现，可以不使用复杂的LLM-as-judge验证逻辑）
- 上传`Yoda_datasets_evaluation.ipynb`文件，该文件包含数据集测评实验设计和量化分析结果，可供参考
- p.s. PartA-Q4尚未完成，但PartB部分除Q3（SFT模型+RL）和Q5（对比分析）外都可开始多线进行了

## 2026.3.7更新日志（Qingqing Liu）
- 确定最终使用的数据集：llama3b - natural questions
- 数据预处理完成，处理后的yoda风格natural questions数据集在`\Datasets_3b_processed`中

## 2026.3.11更新日志（Feiyang Hu）
- 完成了 Part B 的 Q1 和 Q2；
- Q1 使用 Datasets_3b_processed 生成的数据集完成了 Yoda-style classifier 的训练和测试，并画出了训练 loss 曲线；
- Q2 需要依赖 Q1 生成的 classifier 文件夹，但由于该文件夹较大未上传；需要时可重新训练，单次大约 1 分钟即可完成；
- 当前 classifier只学到了长句Yoda风格区分，在短句测试上的 Yoda 风格判别准确率低；若后续使用短句测试需要更换训练数据集。
- 最终 classifier 在 yoda_test.csv 上的测试准确率为 0.985，训练 loss 曲线和准确率也已画出；
