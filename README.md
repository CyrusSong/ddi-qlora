# 基于 QLoRA 的药物相互作用关系抽取

给定一段英文生物医学文本和其中两个已标注的药物实体，模型按中文指令生成一个关系标签。项目使用 Qwen3-0.6B，在 DDIExtraction 2013 语料上比较提示学习与 QLoRA 指令微调。入选模型在单卡 RTX 3090 上训练，在本项目构造的 2,937 个测试药物对上取得 **78.02% Macro-F1** 和 **88.12% 准确率**。

## 任务与数据

| 输出标签 | 含义 |
| --- | --- |
| `mechanism` | 文本描述一种药物影响另一种药物的作用机制，例如代谢过程 |
| `effect` | 文本描述两药相互作用产生的影响 |
| `advise` | 文本给出两药合用时的用药建议 |
| `int` | 文本提到相互作用，缺少更具体的类型信息 |
| `none` | 该实体对没有相互作用标注 |

数据来自 DrugBank 文档和 MEDLINE 摘要。脚本解析 BRAT 实体与关系标注，从同句中没有关系标注的实体对构造负例。对已标注的正例，如果分句后找不到同时包含两个实体的句子，保留整篇文本作为上下文。[语料与 BRAT 下载](https://github.com/isegura/DDICorpus) · [SemEval 任务说明](https://aclanthology.org/S13-2056/)

| 样本 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| 四种相互作用 | 3,615 | 406 | 979 |
| `none` | 7,242 | 800 | 1,958 |
| 合计 | **10,857** | **1,206** | **2,937** |

训练和测试分别从原语料的 `Train/` 和 `Test/` 读取，均按最多 2 个负例配 1 个正例抽样。训练部分按药物对随机划出 10% 作验证，随机种子为 42，同一文档可同时出现在训练和验证中。下表报告这一抽样测试集上**含 `none` 的五类 Macro-F1**，与官方共享任务的评分口径有别。

## 实验结果

| 方法 | 准确率 | 五类 Macro-F1 |
| --- | ---: | ---: |
| Qwen3-0.6B · 0-shot | 16.04% | 13.89% |
| Qwen3-0.6B · 3-shot | 21.28% | 19.55% |
| Qwen3-0.6B · 5-shot | 21.79% | 16.23% |
| **Qwen3-0.6B · QLoRA** | **88.12%** | **78.02%** |

微调模型在 2,937 个药物对中判断正确 2,588 个。最难区分的是 `int`，96 个样本中 45 个预测正确，37 个被判为 `effect`。读者可以用仓库中的逐条标签复算微调结果。三组提示基线的分数取自原运行日志。提示基线采用 4-bit 基座逐条生成，最终模型采用 8-bit 基座合并适配器后批量生成，两条路径的输入截断和答案解析也有差异。[逐条预测](results/predictions.csv) · [各类指标与混淆矩阵](results/metrics.json)

![五种关系的 F1 得分，int 最低](figures/per_class_f1.png)

## 训练配置

在 4-bit NF4 基座上启用双重量化，使用 BF16 计算。LoRA 作用于注意力的 Q、K、V、O 投影和前馈网络的 gate、up、down 投影。单卡每批 4 个样本，累积 4 次梯度。训练序列上限为 512 tokens，屏蔽提示部分的损失。用固定版本分词器复核时，10,857 条训练样本中有 2,666 条在截断后没有留下可计算损失的回答 token。[长度核查](results/README.md)

| 配置 | LoRA 秩 / α | 学习率 | 轮数 | 可训练参数 | 验证损失 | 训练用时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **实验 1** | 16 / 32 | 2 × 10⁻⁴ | 3 | 10,092,544（1.3250%） | **0.0697** | 2 小时 18 分 |
| 实验 2 | 32 / 64 | 1 × 10⁻⁴ | 5 | 20,185,088（2.6153%） | 0.0744 | 3 小时 47 分 |

按验证损失选择实验 1 进行最终测试。参数百分比采用当时 PEFT 日志的统计口径，实验 1 的分母为 761,724,928。原运行还记录了两组常识问答，微调前中文题关键词命中 12/16，微调后英文题命中 14/16。题目、语言和推理设置均有变化，这两组记录不足以判断是否发生灾难性遗忘。[原始日志摘录](results/run_excerpt.txt) · [训练与评测记录](results/README.md)

## 复算与运行

**核对已发布的结果**只需 Python 标准库。在仓库根目录运行以下命令，从逐条预测重新计算五类指标和混淆矩阵。

```bash
python scripts/verify_results.py
```

**准备语料。** 从作者仓库下载 `DDICorpus-2013(BRAT).zip`，解压到 `data/`。最终应包含 `data/DDICorpusBrat/Train/DrugBank/`、`Train/MedLine/`、`Test/DrugBank/` 和 `Test/MedLine/` 下成对的 `.txt` 和 `.ann` 文件。可先在 CPU 上核对划分数量。[下载 BRAT 压缩包](https://github.com/isegura/DDICorpus/blob/master/DDICorpus-2013%28BRAT%29.zip)

```bash
python scripts/ddi_data.py --data-dir data/DDICorpusBrat
```

**重新训练与评测。** 使用 Python 3.12 和支持 BF16 的 NVIDIA GPU，先安装与本机 CUDA 匹配的 PyTorch，再安装项目依赖。脚本默认使用 `Qwen/Qwen3-0.6B`，也可通过 `--model-name` 指向本地基座。历史运行未保存依赖锁文件，当前依赖列表用于运行整理版脚本。适配器由训练步骤生成。[基座模型](https://huggingface.co/Qwen/Qwen3-0.6B)

```bash
python -m pip install -r requirements.txt
python scripts/ddi_pipeline.py --data-dir data/DDICorpusBrat --output-dir runs/ddi
python scripts/fast_eval.py --data-dir data/DDICorpusBrat --output-dir runs/ddi
```

`ddi_pipeline.py` 评测提示基线、训练两组适配器，并按验证损失选择模型。`fast_eval.py` 读取该次运行的选择结果，输出 `runs/ddi/final_results.json` 和 `runs/ddi/test_predictions.json`。如果已有适配器，可以向它传入 `--adapter-dir` 单独运行批量评测。

整理时已用上游 BRAT 语料重建全部数据划分，并从保存的预测独立复算测试分数。另用随机初始化的小型 Qwen3 和合成样本，在 GPU 上验证了从量化训练、适配器保存与加载到批量评测的流程。上表成绩来自原 RTX 3090 实验。

**重绘图表。** 安装 Matplotlib 后，可以直接从仓库收录的指标生成各类别的 F1 图。

```bash
python -m pip install matplotlib
python scripts/plot_results.py
```

## 引用与数据使用

语料由 Universidad Carlos III de Madrid 的 HULAT 团队发布，作者标注的许可为 CC BY-NC 4.0。使用语料及其派生标注时请保留署名，遵循上游许可与引用要求。[语料作者说明](https://github.com/isegura/DDICorpus)

- Herrero-Zazo et al. (2013). *The DDI corpus: An annotated corpus with pharmacological substances and drug–drug interactions*. [论文](https://doi.org/10.1016/j.jbi.2013.07.011)
- Segura-Bedmar et al. (2014). *Lessons learnt from the DDIExtraction-2013 Shared Task*. [论文](https://doi.org/10.1016/j.jbi.2014.05.007)
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. [论文](https://arxiv.org/abs/2305.14314)
