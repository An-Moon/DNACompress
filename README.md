# DNACompress

**用无损压缩检验基因组语言模型对序列尺度统计信息的利用。**

[主要结果](#主要结果) · [实验设计](#实验设计) · [原始基线](#原始基线) · [复现实验](#复现实验) · [共享范围](#共享范围)

DNACompress 提供两套相互关联的实验。原始工作实现了 MEGABYTE 窗口式无损压缩，并在 DNACorpus 上与 GECO2 等方法比较。后续工作把压缩作为信息论探针，在相同位置比较独立窗口 gLM 与 gLM + STAP 的预测码长，检验扩大窗口能在多大程度上替代跨窗口统计。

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

## 实验设计

1. **固定序列，改变窗口。** 在每条来源的前、中、后三个坐标分层内用固定随机种子取连续片段。用嵌套窗口覆盖同一批碱基，并使用固定的共同评分掩码。
2. **对齐两路预测。** gLM 独立处理每个窗口。STAP 沿窗口深度推进，预测某一深度时，只使用各窗口更早深度积累的共享统计。
3. **比较同一位置的码长。** 对两路目标碱基概率做在线 Hedge 融合，并比较 gLM 单独与融合后的预测码长。窗口实验的理论 bpb 与原始编码实验的 bitstream 指标分别报告。

## 原始基线

MEGABYTE 实验沿用 **概率预测 → 算术编码 → 解码还原** 的流程，并保留 GECO2 基线。DNACorpus 上，原始 MEGABYTE 的优势随来源变化，例如 EsCo 的 bpb 为 1.164 对 GECO2 的 1.893，而 OrSa 为 1.879 对 1.620。这些结果来自原始基线协议，与上面的对齐窗口扫描分别解读。

<details>
<summary>查看原始 MEGABYTE 与 GECO2 对比图</summary>

![原始 DNACorpus MEGABYTE 与 GECO2 压缩率对比](docs/assets/megabyte_vs_geco2_bpb.png)

</details>

完整的训练、压缩、权重来源和历史结果说明见 [YellowPerson792/DNACompress 原始 README](https://github.com/YellowPerson792/DNACompress/blob/91fefbb/README.md)。

## 复现实验

| 想做什么 | 从这里开始 |
|---|---|
| 训练或恢复 MEGABYTE | [训练入口](scripts/run_dna_training.py) · [实验配置](configs/) |
| 运行真实压缩和解压 | [DNACorpus](scripts/run_dna_compression.py) · [OpenGenome2](scripts/run_dna_compression_opengenome2.py) · [回环验证](scripts/run_megabyte_window_roundtrip.py) |
| 重跑原始基线与融合 | [GECO2 基线](scripts/run_geco2_dnacorpus_baseline.py) · [区域对比](scripts/run_dna_region_bpb_probe.py) · [全序列融合](scripts/run_fused_dnacorpus_full_compression.py) |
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

## 共享范围

组内共享内容为实验代码、配置、文档、汇总 CSV 和可视化。原始序列、抽样片段、模型权重、逐位置概率 trace 和运行日志在本地保存。新增汇总结果放在 `docs/assets/`，并标明数据版本、实验协议和聚合口径。
