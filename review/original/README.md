# Allen V1 对比度与跑速复分析
本包包含基于 24 条公开 NWB 记录提取的逐次群体放电率、逐鼠结果、分析规则、代码及图表。24 只小鼠的 14,400 行原始派生试次可直接用于复算。代码按 v1_invalid_times.json 核查刺激窗和刺激前 0.5 秒，先剔除与 Allen 标记的无效时段重叠的 20 条，再执行各项筛选。其余 14,380 条进入后续筛选。无需下载原始电生理数据。原始 Allen NWB 归 Allen Brain Observatory，数据出处见论文。
 
## 复算
解压后进入解压文件夹，Python 3.10 或更新版本。安装 numpy、pandas 后运行：
```
python build/allen/v1_analyze.py
```
输出刷新 build/allen/v1_results.csv，并打印区间与估计。slope_difference 为 80% 斜率减 10% 斜率。adjusted_difference 使用扣除刺激前 0.5 秒的放电率。grouped_difference 是跑动减静止差值在两种对比度之间的差，单位 Hz。试跑记录不进入主汇总。空值代表未达到相应分析的纳入门槛。逐试次字段 stimulus_hz 和 baseline_hz 是合格 V1 单元的平均放电率，mean_speed_cm_s 是平滑后的试次平均有符号速度。v1_unit_manifest.csv 列出了使用的单元和小鼠。available_trials 为剔除无效时段后可用的试次数，invalid_trials 为剔除次数。
 
## 从公开 NWB 重新提取
另安装 h5py 与 requests，保证可连接 Allen 的公开 AWS S3。将下面的 ID 替换为一个会话号。删除或移出对应的派生试次 CSV 后再运行第二条，保留现有结果前请先备份。网络和数据量会影响耗时。
```
python build/allen/count.py 839557629
python build/allen/v1_batch.py 839557629
```
可从 NWB 查验 units 的 id、spike_times 和 spike_times_index，以及 intervals 中高重复光栅的时标。两个图的成图文件在 output 下。若需用代码重出图，另装 matplotlib，备好 Noto Sans CJK SC 的独立 OTF 字体并放在 build/allen/NotoSansCJK-SC.otf，运行 v1_figures.py。
