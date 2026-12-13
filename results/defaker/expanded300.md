# DefakerOne2 全画面生成检测

固定样本 300 条，判定阈值 0.5。下表摘自[实验记录](https://github.com/HungriestFool/ai-video-detection-lab/blob/33537bfaf4867794e279b5551d8ad76cee7c6955/reports/expanded300-r4-verified.md)，仅统计首次推理。

| 模型 | 数据集 | 有效 | 准确率 | AI 检出率 | 真实误报率 | AI 漏检 | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| DefakerOne2 preview | GenBuster-200K-mini | 100/100 | 100% | 50/50（100%） | 0/50（0%） | 0 | 1.0000 |
| DefakerOne2 preview | ViF-CoT source_videos | 100/100 | 66% | 17/50（34%） | 1/50（2%） | 33 | 0.8916 |
| DefakerOne2 preview | FilmBench | 100/100 | — | 77/100（77%） | — | 23 | — |
