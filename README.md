# AgileJoint v2：全图竞争、有限问题优先与剩余需求

本工程实现新的 E4 候选：在 AgilePruner 全图选择基础上加入有界的问题权重，以及随已选 Token 更新的群体剩余需求。固定保留 64 枚原始视觉 Token，辅助分支只提供相关性信号，完整 LLM 从第 1 层、空 KV 开始生成。

**状态（2026-10-31）：本地实现与合成测试完成，尚未运行真实 LLaVA 问答实验。是否超过 AgilePruner、是否有净加速均待虚拟机验证。** 本目录可独立复制，无需同时上传旧 `agile_joint`。不包含权重、数据或 Python 环境。

## 复用了什么

- [AgilePruner 官方源码](https://github.com/cvsp-lab/AgilePruner/blob/6829283ded10bdec58361512a32676c71bbd17d3/llava/model/llava_arch.py)：固定提交 `6829283ded10bdec58361512a32676c71bbd17d3`，直接使用有效秩、Eq. 6 自适应阈值和完整基线选择函数。
- 原 `agile_joint`：CLIP/Projector 与本地权重加载、两层辅助取信号、原问题 Query 边界、原始 Token 回取、原生生成、计时与输入/KV 审计。
- 原空间工具：锚点扩张、四邻接区域、CLIP 局部相似分组。新流程仅把它们作为需求统计单元，不分配区域/组名额。
- 官方 VQA 评分器与 AgilePruner 答案归一化。固定版本和许可见 [来源清单](upstream_sources.json)、[第三方说明](THIRD_PARTY_NOTICES.md)。

新写的核心是 `joint_pruning/global_selection.py` 中的动态优先级循环。旧选择/分配模块保留供共享原语及回归测试使用，v2 CLI 不进入旧 E3/E4 或中层剪枝路径。

## 方法流程

```mermaid
flowchart TD
    A[图片与原问题] --> B[完整 CLIP + Projector：576 枚原始视觉 Token]
    B --> C{新增权重均为 0？}
    C -->|是| D[跳过辅助，调用官方 AgilePruner 选择器]
    C -->|否| E[共享冻结的前两层辅助：第一层完整，第二层仅 Q/K 信号]
    E --> F[原问题相关性 q：排除短答格式指令]
    F --> G[有界问题优先 r；区域与组只用于剩余需求统计]
    G --> H[全部 576 枚竞争：选当前优先级最高的存活候选]
    H --> I[按原 CLS 排名和有效秩阈值抑制相似候选]
    I --> J[用新选 Token 更新代表程度与群体剩余需求]
    J --> K{已选满 64？}
    K -->|否| H
    K -->|是| L[恢复原索引顺序，一次 gather 原始投影 Token]
    D --> L
    L --> M[完整 LLM：连续位置、空初始 KV、原生生成]
    M --> N[答案、逐步选择诊断、计时、官方 VQA 评分]
```

若存活候选提前耗尽，从所有尚未选中的候选中按当前优先级逐枚补足，并继续更新剩余需求。q 数值无效、全零或近似均匀时退回官方选择器；这不能识别“非均匀但语义错误”的定位。

令 `s` 为 CLIP CLS 重要性，`q` 归一化为全图和为 1，`Z` 为原始投影特征：

\[
r_i=\frac{\max(q_i-1/N,0)}{q_i+1/N},\qquad
u_j(S)=1-\max_{k\in S}\operatorname{clip}(\cos(Z_j,Z_k),0,1).
\]

空集合时 `u=1`。用 `s/mean(s)>1` 确定组内高重要性成员：

\[
n_g^{res}=\sum_{j\in g}\mathbf1(s_j/\bar s>1)r_j u_j,
\quad h_g=\frac{n_g^{res}}{1+n_g^{res}},
\quad p_i=s_i(1+\lambda r_i+\mu h_{g(i)}r_i u_i).
\]

区域外 `h=0`，但仍参加全图竞争。每选一枚更新 `u` 和 `h`，不采用固定 48/16、强制保护或组整数配额。抑制阈值保持官方 `min(rank_s × erank/90 × 0.01, 0.25)`，其中排名始终来自原始 `s`。有效秩在 `Z.clone()` 上计算，避免上游中心化修改主干输入。

这些问题/剩余需求组合公式是本项目待验证候选，不是 AgilePruner 原论文公式。`λ=μ=0.25` 是首轮冻结值，未根据真实新实验优化。剩余需求是特征代理，不是物体计数。

## 四个受控入口

| 输出组 | method | 配置 | λ | μ | 辅助 |
|---|---|---|---:|---:|---|
| baseline | agile64 | zero_k64.json | 0 | 0 | 跳过 |
| zero | joint | zero_k64.json | 0 | 0 | 跳过 |
| question | joint | question_k64.json | 0.25 | 0 | 两层 |
| full | joint | full_k64.json | 0.25 | 0.25 | 两层 |

`baseline` 与 `zero` 必须逐题恢复相同选集、生成 Token 和答案。四组均使用相同主干和生成配置；这是共同运行器上的官方选择器对照，不冒称作者全部推理工程的速度复现。

## 虚拟机执行

将**整个目录**上传至虚拟机，例如 `/data/ZYY/agile_jointv2`，复用已有 `zyyv2demo` 环境。建议 Python 3.10，运行器强制 Transformers 4.37.2。依赖参考见 [requirements.reference.txt](requirements.reference.txt)；CUDA 版 PyTorch 应匹配虚拟机，不要把本地 Windows venv 上传过去。程序只加载本地权重，不自动安装或下载。

先检查环境与源码：

```bash
conda activate zyyv2demo
cd /data/ZYY/agile_jointv2
python verify_sources.py
python -m unittest discover -s tests -v
python -m joint_pruning inspect-config --config configs/full_k64.json
```

以下路径沿用项目此前的数据布局，执行前确认仍存在。一次串行完成四组、严格配对、官方评分和分题型增量汇总：

```bash
python run_suite.py \
  --model-path /data/ZYY/models/llava-v1.5-7b \
  --vision-path /data/ZYY/models/clip-vit-large-patch14-336 \
  --questions /data/ZYY/datasets/vqav2/subsets/seed20261031_validation500/validation500.jsonl \
  --images /data/ZYY/datasets/vqav2/images/val2014 \
  --official-questions /data/ZYY/datasets/vqav2/subsets/seed20261031_validation500/validation500.questions.json \
  --annotations /data/ZYY/datasets/vqav2/subsets/seed20261031_validation500/validation500.annotations.json \
  --output-dir outputs/v2_validation500_001 \
  --device cuda:0 --max-new-tokens 64 --warmup 3 --seed 0
```

`output-dir` 必须是不存在的新目录。任一步失败会停止后续步骤，查看 `suite.json` 的 `active_step` 和对应日志。已有输出不会被覆盖；重跑请换目录。若不提供两个官方文件，会完成推理与配对，但不产生准确率。官方文件必须与 JSONL 完全同题，不能直接传完整验证集评分文件；题目、图片身份和参考答案会提前核对。

若只执行完整新方法：

```bash
python -m joint_pruning run \
  --method joint --config configs/full_k64.json \
  --model-path /data/ZYY/models/llava-v1.5-7b \
  --vision-path /data/ZYY/models/clip-vit-large-patch14-336 \
  --questions /path/to/questions.jsonl --images /path/to/images \
  --output-dir outputs/full_001 --warmup 3 --max-new-tokens 64
```

JSONL 每行至少有 `question_id`、`question`（或 `text`）、图片目录内相对路径 `image`。VQAv2 官方评分还需要对应的原始 question/annotation JSON；可以用 `python -m joint_pruning prepare-vqav2 --help` 从已有官方文件生成固定子集。

## 结果怎么看

- `summary.json`：四组 Token 数、生成长度、各阶段时延、可选官方准确率。
- `comparisons/zero.json`：关闭权重是否精确恢复基线；不一致会报错。
- `comparisons/question.json`、`residual.json`、`methods.json`：单变量/方法配对和选集交集。
- `comparisons/quality_*.json`：有评分时生成；逐题胜/平/负、平均分差，以及 `number / yes/no / other` 分题型增量。
- 各组 `results.jsonl`、`samples/*.json`：答案、生成 Token、原问题边界、原索引、KV 审计、选择 trace；SVG 展示选中位置。
- 各组 `score/official_scores.json` 与 `per_question.tsv`：官方评分结果。
- `logs/`、`suite.json`、各组 `run.json`：状态、完整命令、配置、模型/源码/输入指纹。

端到端计时包含图片预处理、CLIP、Projector、辅助、选择/传输、生成及审计同步；模型加载、文件指纹和报告写盘不计入单题时延。四组固定顺序各测一次不能证明稳定加速。当前 500 题已参与方案构思，属于开发集；最终结论需冻结配置后使用新图片，并重复计时。相同 K64 不会自动降低主干计算量，辅助也有额外成本。

本地核验范围见 [VALIDATION.md](VALIDATION.md)，源码定位与数值约定见 [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md)。
