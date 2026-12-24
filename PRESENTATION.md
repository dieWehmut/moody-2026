# 2026-12-25 课程汇报｜Moody PhysioNet Challenge 2026

两人项目，单人主讲，整组10分钟；建议约9分05秒，以下是当前15页汇报顺序。

| 页 | 内容 | 数据/代码依据 |
|---:|---|---|
| 1 | 主题：单晚 PSG 预测未来认知障碍风险 | 官方赛题 |
| 2 | 输入、结局定义、随访价值 | 官方赛题 |
| 3 | 年龄条件 AUROC：年龄差≤2岁的正负配对 | run_events.py, check_official_metric.py |
| 4 | 自动睡眠分析、预训练、冠军集成、时序模型 | 相关研究与官方榜单 |
| 5 | Small/Large 重叠排除、留一中心；5347人、409阳性 | LARGE_WAVEFORMS.md, waveform_scale.py |
| 6 | 17结构、12事件、3血氧、5个N2脑电频带 | caisr_features.py, waveforms.py |
| 7 | 1080人早期消融及18个选模候选 | summary.csv, improve_sleep_models.py |
| 8 | 同一测试人群：事件模型 0.6060→0.6510 | events/waveform_scale_summary.csv |
| 9 | 加脑电 0.6757，AP 0.3560；置信区间 | events/waveform_scale_summary.csv, events/waveform_scale_intervals.csv |
| 10 | 官方冠亚军对照：不同测试人群，不能换算排名 | 官方榜单 |
| 11 | 多中心：最大中心脑电增益近零 | events/waveform_scale_scores.csv |
| 12 | 联合脑电和血氧后的配对反转、病例分差 | events/waveform_cases.csv, events/large_waveform_pairs.csv |
| 13 | 结论、限制与外部验证 | LARGE_WAVEFORMS.md |
| 14–15 | 文献与结束 | 汇报PPT |

区分初版1080人、Small波形1063人、主实验5347人。主实验是公开训练数据的本地留一中心评估，并非官方隐藏测试成绩。第11页是单加脑电，第12页是脑电与血氧共同加入后的排序分析。
