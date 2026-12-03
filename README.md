# DNACompress

**用无损压缩检验基因组语言模型对序列尺度统计信息的利用。**

[主要结果](#主要结果) · [方法](#方法) · [实验设计](#实验设计) · [基线与局部分析](#基线与局部分析) · [复现实验](#复现实验)

DNACompress 将窗口式无损压缩、统计预测和上下文长度实验整合为一个研究框架。项目在 DNACorpus 上比较 MEGABYTE、Carbon、Evo2 和 GECO2 的压缩表现，并用预测码长衡量基因组语言模型（gLM）和跨窗口统计预测器（STAP）的互补性。

## 主要结果

在 12 条 DNACorpus 来源的主实验中，窗口从 8,192 增至 131,072 bp 后，Carbon 3B 和 Evo2 7B 的单模型平均码长均降低。STAP 的平均增益随窗口增大而缩小，到最大窗口仍分别降低 **0.01903** 和 **0.01724 bpb**。此时 Carbon 和 Evo2 分别在 **11/12** 和 **8/12** 条来源上受益。

![12 条 DNACorpus 来源上的窗口长度、预测码长及 STAP 增益曲线](docs/assets/context_length_main.png)

| 窗口（bp） | STAP | Carbon 3B | Carbon + STAP | 降低 bpb | Evo2 7B | Evo2 + STAP | 降低 bpb |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 1.8103 | 1.5807 | 1.5487 | 0.0321 | 1.5111 | 1.4813 | 0.0298 |
| 16,384 | 1.8099 | 1.5679 | 1.5397 | 0.0282 | 1.5003 | 1.4740 | 0.0263 |
| 32,768 | 1.8097 | 1.5589 | 1.5342 | 0.0247 | 1.4920 | 1.4691 | 0.0229 |
| 65,536 | 1.8096 | 1.5526 | 1.5309 | 0.0217 | 1.4855 | 1.4656 | 0.0199 |
| 131,072 | 1.8096 | 1.5480 | 1.5289 | 0.0190 | 1.4803 | 1.4630 | 0.0172 |

bpb 为目标概率估算的 bits per base，越低越好。每条来源先平均三个对齐片段，再对 12 条来源等权平均。降低量按未舍入数值计算。查看 [宏平均与来源间离散度](docs/assets/context_length_macro.csv)、[逐来源结果](docs/assets/context_length_per_source.csv) 和 [短序列全长补充结果](docs/assets/context_length_short_sources.csv)。短序列使用独立协议，单独汇总。

**运行成本。** 从 8,192 到 131,072 bp，历史运行中 STAP 的墙钟成本由 3.79 增至 5.28 s/Mbp，Carbon 由 318.09 增至 425.58，Evo2 由 133.49 增至 181.93。五个窗口上的 `STAP 时间 / gLM 时间` 分别为 Carbon 的 1.16%–1.30% 和 Evo2 的 2.72%–2.90%。这些是 CPU STAP 与 GPU gLM 的概率 trace 生成墙钟时间，包含启动和加载，融合与重排另计。比值估计的是串行追加 STAP 概率生成的成本。

## 方法

### 学习式 LM 压缩

MEGABYTE 窗口式压缩将 DNA 序列切成互不重叠的窗口。语言模型根据窗口内已知前缀给出下一个符号的概率，算术编码器据此将实际符号编码成比特流。解码端使用相同的模型、窗口边界和概率计算过程，逐步恢复符号，再按原顺序拼接窗口。

![独立窗口的语言模型概率预测、算术编码与解码流程](docs/assets/lm_window_codec_diagram.png)

独立窗口之间无需传递模型状态，因而可以并行推理。对一个给定窗口，模型在推理时只能利用该窗口已知的前缀，以及预训练中学到的规律。GECO2 则沿序列维护自适应上下文统计，已处理区域里的重复模式可以影响后续预测。这两种处理方式的差异提出了我们的实验问题：如果保持独立窗口推理，单纯扩大窗口能在多大程度上获得跨窗口统计带来的收益？

### STAP：跨窗口共享统计

STAP 将对齐窗口视为矩阵的行，按列深度推进。预测第 `d` 列时，每个窗口仍从自己的前缀构造上下文，但各窗口查询同一套统计表。统计表此时只包含所有窗口深度小于 `d` 的观测。**先为整列生成概率，再用该列的真实碱基更新计数**，因此同一深度的窗口不会相互泄露目标碱基。

统计预测器混合多个固定阶数的上下文专家。低阶上下文使用稠密计数表，高阶上下文可使用哈希表，部分专家还利用反向互补统计或容错上下文。跨窗口共享的是这些在线统计量，gLM 仍按独立窗口推理。

### 概率融合与码长

对于相同位置的目标碱基 $x$，用每个窗口当前的 gLM 权重 $w$ 混合两路概率：

$$
p_{\mathrm{mix}}(x) = w\,p_{\mathrm{gLM}}(x) + (1-w)\,p_{\mathrm{STAP}}(x).
$$

每个窗口的初始权重为 0.5。当前位置完成评分后，在线 Hedge 根据两路模型对已观察碱基给出的概率更新该窗口的下一步权重。主实验将共同评分位置上的 $-\log_2 p(x)$ 取平均，以 bpb 衡量预测码长。这样可以把对同一序列的概率建模改进，与真实编码流程中的文件头、概率量化和编码开销分开度量。

## 实验设计

1. **固定序列，改变窗口。** 在每条来源的前、中、后三个坐标分层内用固定随机种子取连续片段。用嵌套窗口覆盖同一批碱基，并使用固定的共同评分掩码。
2. **对齐两路预测。** gLM 独立处理每个窗口。STAP 沿窗口深度推进，预测某一深度时，只使用各窗口更早深度积累的共享统计。
3. **比较同一位置的码长。** 对两路目标碱基概率做在线 Hedge 融合，并比较 gLM 单独与融合后的预测码长。项目分别报告窗口实验的理论 bpb 和实际编码的比特流指标。

## 基线与局部分析

DNACorpus 基线的相对表现随来源变化。例如在 EsCo 上，MEGABYTE 和 GECO2 的 bpb 分别为 1.164 和 1.893，在 OrSa 上则分别为 1.879 和 1.620。全序列基线用于比较压缩方法，对齐窗口扫描用于检验同一模型在不同窗口长度下的 STAP 增益。

### 从 OrSa 的位置曲线到窗口长度实验

在 OrSa 的全序列位置码长曲线中，独立窗口模型的码长在较长区段上相对平稳，GECO2 的码长随区段变化更明显。抽样区域的 Carbon、Evo2、MEGABYTE 和 GECO2 对比进一步展示了不同预测器在同一区间的表现。窗口长度实验据此检验跨窗口统计的贡献，在固定片段上逐步扩大 gLM 窗口，并测量加入 STAP 后的剩余增益。

<details>
<summary>OrSa 位置码长与区域对比</summary>

![OrSa 全序列的位置码长曲线](docs/assets/orsa_long_context_bpb_curve.png)

![OrSa 抽样区域的多模型码长对比](docs/assets/orsa_combined_region_bpb_curve.png)

</details>

## 复现实验

| 想做什么 | 从这里开始 |
|---|---|
| 训练或恢复 MEGABYTE | [训练入口](scripts/run_dna_training.py) · [实验配置](configs/) |
| 运行真实压缩和解压 | [DNACorpus](scripts/run_dna_compression.py) · [OpenGenome2](scripts/run_dna_compression_opengenome2.py) · [回环验证](scripts/run_megabyte_window_roundtrip.py) |
| 运行基线与融合 | [GECO2 基线](scripts/run_geco2_dnacorpus_baseline.py) · [区域对比](scripts/run_dna_region_bpb_probe.py) · [全序列融合](scripts/run_fused_dnacorpus_full_compression.py) |
| 跑窗口长度扫描 | [窗口实验入口](scripts/run_dnacorpus_context_length_probe.py) · [概率 trace 入口](scripts/run_probability_trace.py) |
| 复用已有 trace 或分析结果 | [离线融合](scripts/run_fusion_from_traces.py) · [片段数稳健性](scripts/run_segment_count_robustness_probe.py) · [窗口结果绘图](scripts/plot_dnacorpus_context_length_probe.py) |

<details>
<summary>准备一个 OrSa 窗口实验</summary>

在配置好依赖的 Python 环境中，从仓库根目录运行。输入是一条本地扁平 A/C/G/T 序列文件，输出目录使用新路径。

```bash
python scripts/run_dnacorpus_context_length_probe.py \
  --dataset-dir datasets/DNACorpus --source OrSa \
  --output-dir outputs/group_orsa_context \
  --segment-bases 2097152 --alignment-bases 131072 \
  --selection-seed 20260812 \
  --window-bases 8192 16384 32768 65536 131072 \
  --prepare-only
```

核对 `region_manifest.json` 后，去掉 `--prepare-only`，传入 `--models stap --python "$(command -v python)"` 可运行 CPU 统计预测。Carbon 使用 `--models carbon --carbon-local-path <权重目录> --carbon-batch-size 1`。Evo2 优化路径使用 `--models evo2_optimized --evo2-python <解释器> --evo2-local-path <权重文件> --evo2-batch-size 1 --evo2-use-kernels --evo2-ungated-hcs-kernel`。运行时显式指定 `--python`，其他来源使用对应实验的输入版本和片段长度。更多环境和 trace 说明见 [窗口实验记录](docs/CONTEXT_LENGTH_PROBE.md)。

</details>
