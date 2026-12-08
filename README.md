# Allen V1 放电率与跑速再分析

本仓库复算 Allen Visual Coding Neuropixels Functional Connectivity 数据中的小鼠 V1 分析。它比较 10% 和 80% 对比度下放电率与跑速的关联，并检查基线窗口、筛选阈值和模型结构对估计的影响。

版本：`review-2026-12-08-r1`。运行环境、依赖版本和重抽样随机种子见 [复算版本.json](复算版本.json)。

## 复算

在本仓库根目录运行。环境使用 Python 3.12，建议新建虚拟环境。

```bash
python -m pip install -r requirements.txt
python resub_calc.py review/original rerun
```

输出到 `rerun/`，包含逐层跨度与逐鼠森林图、筛选和阈值表、混合模型及其诊断。用 [results/](results/) 中的同名文件核对输出。分析使用仓库内的派生数据，常规复算无需下载原始 NWB 或登录。

其他复算入口：

```bash
python review/audit_major.py
python minor_analysis.py review/original rerun/minor
python acceptance_analysis.py review/original rerun/models --mixed
python cohort_z.py review/original 追加复算
python focal_plots.py review/original 追加复算
```

最后两条在 `追加复算/` 中重用已有逐单元矩阵，并写出逐单元和标准化汇总。原筛选、斜率估计及按鼠重抽样见 [v1_analyze.py](review/original/build/allen/v1_analyze.py)。

## 数据及结果文件

| 目录 | 内容 |
| --- | --- |
| [review/original/build/allen/](review/original/build/allen/) | 24 条会话的派生试次记录、纳入单元清单及无效时段。 |
| [review/timing/timing/](review/timing/timing/) | 试次对齐的跑速和群体放电时序矩阵。 |
| [追加复算/](追加复算/) | 19 只主分析小鼠的逐试次 × 逐单元放电率矩阵，以及标准化和逐单元复核结果。 |
| [results/](results/) | 复审图表的数字源文件、图像和模型诊断。 |
| [小修复算输出/](小修复算输出/) | 主分析图表与逐鼠结果。 |

原 19 鼠等权主分析可用于校验：高减低斜率差为 0.011 Hz／变换后跑速单位，95% 百分位区间为 −0.298 至 0.212。

## 数据来源

原始电生理和跑速记录来自 Allen Institute for Brain Science 的 Allen Brain Observatory，不包含在此仓库中。仓库中的输入是为复算生成的派生结果，包括试次筛选和对齐、放电率与跑速的计算及逐单元刺激期响应提取。请保留数据来源说明，并查阅 [Allen 数据使用条款](https://alleninstitute.org/legal/terms-of-use)和 [引用政策](https://alleninstitute.org/legal/citation-policy)。

- [Allen Visual Coding Neuropixels 数据获取指南](https://allensdk.readthedocs.io/en/v2.16.2/visual_coding_neuropixels.html)
- Siegle JH, et al. Survey of spiking in the mouse visual system reveals functional hierarchy. *Nature* 592, 86–92 (2021). [论文 DOI](https://doi.org/10.1038/s41586-020-03171-x)
