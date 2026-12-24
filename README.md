# Moody PhysioNet Challenge 2026｜医疗 AI 课程复现

基于赛事公开训练数据的两人课程项目（2026-12-25，10 分钟汇报）。任务是根据单晚多导睡眠监测（PSG）预测检查后 1–6 年的认知障碍风险。**赛后开发验证，不是官方提交、隐藏测试成绩或临床诊断。** [赛题说明](https://moody-challenge.physionet.org/2026/) · [官方评分代码](https://github.com/physionetchallenges/python-example-2026/blob/main/evaluate_model.py)

## 当前主实验：原始波形与训练规模

Small 的 1,103 人全部包含于 Large 的 6,600 人中。排除全部 Small 受试者后，5,497 名新增受试者中有 5,347 人通过联合质控（409 阳性）。三中心轮流留出；每轮仅在另外两中心训练，两种规模在相同留出新增受试者上测试。固定正则化逻辑回归（C=0.01），比较不同特征组合；预处理仅在训练部分拟合。

| 输入组合 | Small 训练 | Large 训练 | Large AP |
|---|---:|---:|---:|
| 年龄、性别 + 睡眠结构 | 0.5717 | 0.5701 | 0.2862 |
| 加睡眠事件 | 0.6060 | 0.6510 | 0.3336 |
| 事件模型 + 血氧 | 0.6076 | 0.6472 | 0.3321 |
| 事件模型 + N2 脑电 | 0.6293 | **0.6757** | **0.3560** |
| 全部联合 | 0.6279 | 0.6732 | 0.3503 |

前两列为年龄条件 AUROC 的三中心等权均值。Large 脑电增量 +0.0246，固定预测受试者级配对 bootstrap 95% 区间 [0.0054, 0.0451]；再加入血氧 −0.0024，区间跨零。最大中心 S0001（4,162 人）的脑电增量为 −0.0014，区间跨零。不能据此推断新医院表现或临床效用。

[最终实验报告](LARGE_WAVEFORMS.md) · [主结果 CSV](events/waveform_scale_summary.csv) · [分中心结果](events/waveform_scale_scores.csv) · [配对区间](events/waveform_scale_intervals.csv) · [排序案例分析](events/waveform_cases.csv)

## 代码架构

| 模块 | 主要文件 | 作用 |
|---|---|---|
| 下载与解包 | download_moody.py, fast_large.py, unpack_moody.py, process_archive.py | 官网授权数据下载、续传、完整性检查、解包和处理 |
| 自动标注与波形特征 | caisr_features.py, waveforms.py | 睡眠结构/事件、血氧统计量和 N2 脑电频带相对功率 |
| 初版模型选择 | improve_sleep_models.py, replay_selection.py | 1080 人队列的嵌套验证与选模 |
| 特征/规模对照 | run_events.py, compare_scale.py, waveform_scale.py | 固定模型、同人群留一中心和训练池对照 |
| 稳健性与错误分析 | analyze_robustness.py, scale_sensitivity.py, waveform_sensitivity.py, diagnose_events.py, waveform_cases.py | 敏感性、配对增量、排序反转分析 |
| 校验与图表 | verify_results.py, check_official_metric.py, verify_waveforms.py, plot_events.py, plot_waveforms.py, test_*.py | 汇总审计、官方评分函数对照、离线单元测试及可视化 |

[数据处理与复现步骤](WAVEFORMS.md) · [自动标注事件实验](EVENTS.md) · [Small 波形实验](SMALL_WAVEFORMS.md) · [课堂汇报提纲](PRESENTATION.md)

## 复现及数据管理

只核对初版提交的聚合结果（无需患者数据）：

```bash
python verify_results.py
```

原始波形实验需要合法获取的 Small/Large 文件、正确的数据目录和 `requirements-events.txt` 所记录的环境，完整流程见 [WAVEFORMS.md](WAVEFORMS.md) 与 [LARGE_WAVEFORMS.md](LARGE_WAVEFORMS.md)。原始 PSG、逐人标签、逐人特征、预测、凭证和本地缓存不提交 Git。不能仅凭此仓库在没有授权输入的环境从零重训。

## 历史初版：1,080 人队列（与主实验不同）

- Analysis cohort: 1,080 participants; 83 positives (7.69%). Three sites.
- A: age and sex.
- D: A plus 17 sleep-structure features.
- E: D plus two SpO2 features (5th percentile and median).
- Nested model selection: 18 bounded candidates across logistic regression, random forest, ExtraTrees, and histogram gradient boosting with D/E features. The training portion alone selects hyperparameters using inner leave-one-site-out age-conditioned AUROC. Each outer test split remains separate.
- Two outer protocols: inherited fivefold and leave-one-site-out (LOSO); both use the same analysis cohort. Reported means are unweighted across folds/sites, not official pooled hidden test scores.

| Method | Fivefold age-conditioned AUROC | LOSO age-conditioned AUROC |
|---|---:|---:|
| A | 0.5326 | 0.5722 |
| D | 0.6063 | 0.6556 |
| E | 0.5879 | 0.6601 |
| Nested selection | 0.6211 | 0.6633 |

The paired fixed-prediction LOSO bootstrap mean change from D to nested selection is +0.0077, 95% interval [-0.0584, 0.0861]. The largest center's primary score fell from 0.6090 to 0.5922; mean AP also declined. Sleep structure gave the clearest descriptive gain; incremental gains from later model selection and oxygen features are not consistently demonstrated. The developmental full-cohort selected model (LR C=0.01, D) had selection score 0.6940, not a separate validation score.

该阶段复训使用 `python improve_sleep_models.py --results /path/to/authorized/feature_tables`，需要原先的 baseline_oof_predictions.csv、sleep_structure.csv 和 spo2_features.csv。对应的初版聚合结果见 [summary.csv](summary.csv)、[EXPERIMENTS.md](EXPERIMENTS.md)。该阶段原始三个输入特征表及早期特征提取程序不在交付内容中。各实验的筛选队列不同，不能直接将其分数相减。

## 局限性

结果均为已观察公开训练队列上的开发性评价。年龄条件 AUROC 是近龄阳性、阴性的排序指标，不是准确率。中心等权均值不等于合并人群得分。置信区间未覆盖重训变异和多重比较；样本组成、采集差异、类别不均衡和诊断观察可能影响结果。实际应用需要独立外部验证和风险校准。
