# Moody PhysioNet Challenge 2026 | Course reproduction

## Large 原始波形实验

[最终实验报告](LARGE_WAVEFORMS.md)汇总了同一批 5,347 名新增受试者的留一中心结果。事件模型加入脑电后，年龄条件 AUROC 从 0.6510 升至 0.6757，最大中心没有改善。

## 第二部分 · 自动标注事件与训练规模

见 [中文实验报告](EVENTS.md)、[训练规模对比图](events/training_scale.png) 和 [汇总结果](events/)。
本轮独立提取 Small、Large 的自动标注，在同一批 5,401 名新增受试者上轮流留出中心。事件模型的年龄条件 AUROC 从 0.6065 提高到 0.6489。
[Small 原始波形实验](SMALL_WAVEFORMS.md)已完成。三中心共纳入 1,063 人，睡眠结构基线主指标为 0.7050，加入事件、脑电和血氧后为 0.6988。另见[数据处理与复现步骤](WAVEFORMS.md)。以下第一部分沿用原 1,080 人队列。

Two-person medical AI course project, presentation on 2026-12-25 (10 minutes).
This is a retrospective development experiment on the small-data cohort, **not an official Challenge submission or leaderboard result**. The official phase closed on 2026-08-24. See the [Challenge page](https://moody-challenge.physionet.org/2026/) and [official scoring code](https://github.com/physionetchallenges/python-example-2026/blob/main/evaluate_model.py).

## Research question

Can sleep architecture and oxygen saturation add useful information about future cognitive impairment beyond age and sex?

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

## Repository contents

- `improve_sleep_models.py`: nested model comparison, not a raw EDF extractor.
- `scores.csv`, `summary.csv`, `inner_selection.csv`: aggregate evaluation and tuning records.
- `paired_bootstrap.csv`, `final_model_selection.csv`: previously generated aggregate results; generating code for these two outputs is not included in this delivery.
- `run_metadata.json`, `requirements.txt`: observed environment and dependencies.
- `实验结果说明.md`: existing experiment report.
- `verify_results.py`: standard-library audit of the committed aggregate results.
- `PRESENTATION.md`: classroom presentation outline.

## Verification and reproduction

Run the aggregate audit without access to participant data:

    python3 verify_results.py

For a locally authorized user with the three original feature tables and a matching environment, install the recorded requirements into a separate environment and run:

    python improve_sleep_models.py --results /path/to/authorized/feature_tables

Requires baseline_oof_predictions.csv, sleep_structure.csv and spo2_features.csv. This command writes private prediction outputs in the provided results directory. Do not commit these outputs. The original feature extraction, raw PSG files, participant labels, full trained weights and data access credentials are intentionally outside the repository. No claim is made that the original full workflow is independently reproducible using the repository alone.

## Limitations

Previously inspected cohorts; developmental evaluation only. No verified external hidden test, clinical validation, or official ranking. Selection may be sensitive to small centers, class imbalance, observation of diagnosis and cohort inclusion. Reuse the same eligibility manifest and check prediction coverage before attributing differences to a model.
