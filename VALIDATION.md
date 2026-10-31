# 本地验证记录

日期：2026-10-31。范围：agile_jointv2 本地代码、合成输入、随机小模型及官方评分接入。**未连接虚拟机，未加载预训练 LLaVA，未运行 VQAv2 真实预测。**

## 已完成验证

完整命令：`python -m unittest discover -s tests -v`。110 项全部通过，无失败、无跳过。输出见 [validation/local_tests.txt](validation/local_tests.txt)。测试总数包含复用的旧选择/分配/decoder 原语回归，不全是新增算法测试。

本地环境：Windows，Python 3.12.13、Torch 2.5.1+cpu、Transformers 4.37.2、NumPy 1.26.4、Pillow 12.3.0。本地解释器复用现有 `.work/e4-prellm-20261031/venv`，未安装新环境。目标虚拟机参考是 Python 3.10 / Torch 2.1.2+cu121 / Transformers 4.37.2，本轮没有验证目标 GPU 行为。旧 CPU-only Torch 不支持 half GEMM 时，half 子场景会略过，float32/64 仍检查；有 CUDA 时 half 场景用 CUDA。

| 项目 | 证据与结果 |
|---|---|
| 官方零权重选择 | 直接调用固定源码原函数；float16/32/64、并列重要性、相似特征和回填选集/顺序一致，本机 half 场景也已执行 |
| 动态公式 | 独立标量 oracle 核索引；原 s 排名、剩余需求衰减、优先级与动态回填通过 |
| 数值边界 | q 均匀/全零/非有限回退；非法主输入与配置拒绝；零/满预算、唯一原索引和输入不被修改通过 |
| 辅助架构 | 随机小 Llama 核前一层完整、最后辅助层仅 Q/K；不执行最后辅助层 V/O/MLP；原输入不变 |
| 完整新入口 | 合成 576-patch 视觉塔 + 随机小 Llama：full 只 gather 一次、原始投影 Token、全部文本、空初始 KV、连续位置、实际缓存长度通过 |
| 关闭模块 | 完整新入口 baseline/zero 不调用辅助，选集、生成 Token 和答案一致 |
| 实验记录/对比 | 协议 v3、源/模型/输入配对、单变量配置、实际 K、生成 Token、空 KV 与缓存审计；损坏输出拒绝，失败保留日志，拒绝覆盖 |
| 评分 | 固定官方 VQA 留一法、归一化和完整文件评分；合成官方结果驱动逐题/题型胜平负；输入身份不符或预测后改写被拒绝 |
| 四组脚本 | 模拟子进程检查串行命令、四组四配对、失败停止；这不是四组真实模型运行 |
| 来源 | `verify_sources.py` 核 17 个来源条目全部匹配；复制时的 46 文件中 41 原样复用、5 本地修改，无缺失 |

`inspect-config` 与 `run_suite.py --help` 已实际执行。第三方审计见 [validation/source_audit.json](validation/source_audit.json)。上游旧代码的 lib2to3/转义/文件句柄警告保留，不改第三方原文件；目标 Python 3.10 支持评分所需 lib2to3。

另将整个可分发目录复制到独立临时目录、清空 PYTHONPATH，实际通过来源校验、配置检查和两项完整小模型入口测试，确认不依赖旧工程目录。证据见 [validation/standalone_smoke.json](validation/standalone_smoke.json)。分发文件的逐项哈希保存在 `distribution_manifest.json`；上传时保留完整目录与 third_party。

## 源码核查结论

- 新公式只进入全图动态选择；取消硬区域/组名额，原始 CLS 排名仍决定官方抑制阈值。
- 零权重和数值回退调用上游原函数；不会用自己写的近似函数冒充基线。
- 有效秩用 clone，辅助 hidden/KV 不传入主干，选择最终索引后一次收集原始投影特征。
- 新 runner 只公开 prellm/global；旧 gamma 配置与中层协议不能混用。
- 参数、源码、模型文件和输入指纹随运行记录，端到端包含辅助和选择成本。

## 尚未验证

真实模型能否在目标 GPU 完成、相对基线的 VQA 得分、问题/剩余需求的独立收益、GPU 峰值资源及重复时延均待用户执行。CPU 合成测试不证明这些结果；不沿用旧 E4 分数作为 v2 成绩。新图确认和论文新颖性也未完成。
