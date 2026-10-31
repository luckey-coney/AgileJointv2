# 第三方源码与许可

本工程仅分发模型接入、固定预算基线和官方评分所需的小型源码子集。逐文件固定提交、Git blob SHA 与 SHA256 见 [upstream_sources.json](upstream_sources.json)。源码快照不包含模型权重、数据或已安装的 Python 依赖。

本目录为 agile_jointv2。下方关于区域硬配额、保护和中层续算的描述指保留的旧实现；v2 入口采用前置辅助、全图竞争、有限问题权重与动态剩余需求。新增公式属于本地候选，不能归为上游贡献。v2 从固定源码 AST 直接载入官方有效秩、自适应阈值与选择函数，未改写这些函数体。

## AgilePruner / LLaVA

- 仓库：[cvsp-lab/AgilePruner](https://github.com/cvsp-lab/AgilePruner)，固定提交 `6829283ded10bdec58361512a32676c71bbd17d3`。
- 保留 Apache-2.0 全文：[third_party/agilepruner/LICENSE](third_party/agilepruner/LICENSE)。LLaVA 源文件中的 `Copyright 2023 Haotian Liu` 等原始声明保持原样。
- `third_party/agilepruner/llava/` 中的 `constants.py`、`conversation.py`、`mm_utils.py`、`llava_arch.py`、`llava_llama.py`、`clip_encoder.py` 与两个 builder 文件均为未修改的官方源码。2026-10-30 已将本地 Git blob 指纹与官方固定提交树逐项核对。
- 五个 `__init__.py` 是沿用本地最小包布局的文件；其中 `llava/model/__init__.py` 改为仅导入 Llama 类。这些初始化文件不宣称与完整上游仓库一致。
- `llava_arch.py` 中的有效秩、注意力排序、自适应余弦距离阈值与固定预算回填函数保持官方实现，可用于 AgilePruner64 基线。联合方案的区域分配、局部群体、数量奖励与中层续算属于本地实现，不能据此称为官方 AgilePruner 算法。
- `llava/eval/m4c_evaluator.py` 为该固定提交的未修改源码，供 `EvalAIAnswerProcessor` 提交答案归一化使用；其 Facebook 来源另见下节。

## Facebook / Pythia / MMF 答案处理器

`m4c_evaluator.py` 保留 `Copyright (c) Facebook, Inc. and its affiliates.`，并注明其处理器来源为 [facebookresearch/mmf 的固定提交](https://github.com/facebookresearch/mmf/blob/c46b3b3391275b4181567db80943473a89ab98ab/pythia/tasks/processors.py#L897)。该来源提交的 BSD-3-Clause 许可全文保存在 [third_party/licenses/MMF-BSD-3-Clause.txt](third_party/licenses/MMF-BSD-3-Clause.txt)。本工程没有复制或安装整个 MMF 项目。

## 官方 VQA 评分工具

- 仓库：[GT-Vision-Lab/VQA](https://github.com/GT-Vision-Lab/VQA)，固定提交 `a013f0043c1e2cdc995922dfe257f7149aa9af06`。
- 只分发 `PythonHelperTools/vqaTools/vqa.py` 与 `PythonEvaluationTools/vqaEvaluation/vqaEval.py`，原文件未改写；两份源码的 Git blob 指纹已与官方固定提交树核对。
- 原始版权为 `Copyright (c) 2014, Aishwarya Agrawal`；BSD-2-Clause 许可全文按上游原名保存在 [third_party/vqa/license.txt](third_party/vqa/license.txt)。上游该提交没有名为 `LICENSE` 的文件。
- 本地 Python 3 接入可以在内存中转换旧式 `print` 与制表符缩进；原始源文件与转换后代码分别记录指纹，不以改写评分公式替代官方评价逻辑。

## Hugging Face Transformers

- 参考版本 `v4.37.2`，固定提交 `345b9b1a6a308a1fa6559251eb33ead2211240ac`，仓库：[huggingface/transformers](https://github.com/huggingface/transformers)。
- `third_party/reference/transformers/` 仅保留该提交的 `src/transformers/models/llama/modeling_llama.py`、`src/transformers/cache_utils.py` 和 [Apache-2.0 许可](third_party/reference/transformers/LICENSE)，用于核对 decoder、RoPE 与 cache 接口。
- 这两个文件是未修改的只读参考，不能把该目录加入运行时导入路径。实际执行依赖用户环境中的 Transformers；本地中层集成属于对其接口的适配，不是官方 Transformers 提供的剪枝功能。

## RoRA：检查过源码，未分发或直接调用

[LukieLuu/RoRA](https://github.com/LukieLuu/RoRA) 固定提交 `abf6a7e6bb60a5590402f16cc589f00502e8903f` 的 `rora/patch.py` 第 223–248 行提供 `_rora_aar_mask_from_score_vectorized`：Top-M 锚点后用方形 `max_pool2d` 扩张；非平方 Token 数仅返回锚点。其仓库为 Apache-2.0。

本工程借鉴锚点邻域思想，但没有复制、导入或分发 RoRA 源文件。四邻接区域拆分、区域硬配额、空间去集中与数量感知筛选须按本地实现记录，不能写成 RoRA 原算法或已验证结果。

以上许可说明针对本目录分发的源码。模型权重、图片和问答数据须分别遵守其发布许可。
