# 视频人脸伪造检测与时段定位

本项目研究全画面 AI 生成检测与局部人脸篡改定位。系统对整段视频进行生成风险评分，同时逐人标记疑似篡改的起止时间。提供参考照后，系统还会将人脸轨迹与目标人物进行匹配。

![两条检测分支及其输入输出](docs/architecture.svg)

## 方法

全画面分支直接使用 DefakerOne2。人脸分支用 YuNet 检脸并建立单人轨迹。对每张脸，系统用 GenD-CLIP 提取视觉特征，用 ArcFace 计算与参考照的相似度。双向 GRU 结合这两组信息和人脸质量，按时间顺序给出逐帧分数。最后将相邻的高风险帧合并成可回看的区间。

人脸分支的训练分两步进行。先在 FF++ 上微调 CLIP ViT-L/14 的 LayerNorm 和分类头，再固定视觉网络，用同源真假轨迹合成局部篡改序列，结合 Google DFD 的跨场景身份配对训练 BiGRU。

## 实验结果

| 评测任务 | 测试数据 | 实验结果 |
|---|---|---|
| 全画面生成检测 | GenBuster-mini、ViF-CoT、FilmBench 各 100 条 | 阈值为 0.5 时，分别检出 50/50、17/50、77/100 条生成视频 |
| 单帧鉴伪模型的跨库泛化 | Celeb-DF-v2，518 条 | 对单帧分数取平均后，视频级 AUROC 为 94.89% |
| 局部篡改时段定位 | FF++ 混剪，115 条 | AP@tIoU 0.50 为 79.02%，其中 93 条至少有一个预测区间与标注匹配 |

[实验结果与计算方法](results/README.md) · [数据划分与训练用途](data/README.md) · [训练、推理及评测步骤](docs/methods.md) · [权重清单](weights/README.md)

现有记录对应分项实验和一次离线组合评测。[统一入口](main.py) 会同时运行两条分支，尚未在独立测试集上测得端到端成绩。提交文件不含视频、个人照片或大型预训练模型。

## 代码索引

[逐文件说明](docs/files.md) 列出了源码、配置、样本清单、权重及实验记录的用途。

| 目录 | 内容 |
|---|---|
| [main.py](main.py) · [configs](configs/) | 单视频推理入口和全画面模型配置 |
| [tests](tests/) · [docs](docs/) | 决策逻辑单元测试、系统架构和运行说明 |
| [src](src/) | [全画面模型](src/global_detector/defakerone2.py)、[人脸跟踪](src/face/tracker.py)、[视觉编码器](src/local_detector/gend.py)、[时序网络](src/local_detector/bigru.py)、[双分支推理](src/pipeline.py) |
| [data](data/) | 数据切分、样本清单与预处理 |
| [train](train/) | 两阶段训练及验证集校准 |
| [evaluate](evaluate/) | 分支评测、双分支联合评测与指标计算 |
| [weights](weights/) · [results](results/) | 小型权重、校准参数、训练记录和预测明细 |
