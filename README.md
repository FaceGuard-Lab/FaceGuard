# 视频人脸伪造检测与时段定位

给定一段视频和可选的人物参考照，我们分别判断整幅画面是否由 AI 生成、视频中哪张脸在哪段时间内可能经过篡改。全片分数高时仍保留逐人分析，避免漏掉局部换脸的起止时间。

![两条检测分支及其输入输出](docs/architecture.svg)

## 方法

全画面分支直接使用 DefakerOne2。人脸分支用 YuNet 检脸并建立单人轨迹。对每张脸，我们用 GenD-CLIP 提取视觉特征，用 ArcFace 计算与参考照的相似度。双向 GRU 结合这两组信息和人脸质量，按时间顺序给出逐帧分数。最后将相邻的高风险帧合并成可回看的区间。

本组训练分两步进行。先在 FF++ 上微调 CLIP ViT-L/14 的 LayerNorm 和分类头，再固定视觉网络，用同源真假轨迹合成局部篡改序列，结合 Google DFD 的跨场景身份配对训练 BiGRU。

## 主要实验

| 问题 | 评测数据 | 结果 |
|---|---|---|
| 整幅画面能否检出生成痕迹？ | 固定 300 条视频，阈值 0.5 | GenBuster、ViF-CoT、FilmBench 分别检出 50/50、17/50、77/100 条生成视频 |
| 单帧特征能否迁移到其他数据来源？ | Celeb-DF-v2，518 条 | 各帧分数取平均后，视频级 AUROC 为 94.89% |
| 能否定位局部篡改？ | FF++ 混剪，115 条 | 原实验 AP@tIoU 0.50 为 79.02%，93 条至少命中一段 |

[实验结果与计算方法](results/README.md) · [数据划分与训练用途](data/README.md) · [训练、推理及评测步骤](docs/methods.md) · [权重清单](weights/README.md)

在项目根目录执行以下命令即可核对已提交的权重和逐条预测，只需要 Python 标准库。

```bash
python evaluate/verify.py
```

现有记录对应分项实验和一次离线组合评测。新整理的 [统一入口](main.py) 会同时运行两条分支，尚未在独立测试集上测得端到端成绩。提交文件不含视频、个人照片或大型预训练模型。

## 代码索引

| 目录 | 内容 |
|---|---|
| [src](src/) | [全画面模型](src/global_detector/defakerone2.py)、[人脸跟踪](src/face/tracker.py)、[视觉编码器](src/local_detector/gend.py)、[时序网络](src/local_detector/bigru.py)、[双分支推理](src/pipeline.py) |
| [data](data/) | 数据切分、样本清单与预处理 |
| [train](train/) | 两阶段训练及验证集校准 |
| [evaluate](evaluate/) | 模型评测与已有结果复算 |
| [weights](weights/) · [results](results/) | 小型权重、校准参数、训练记录和预测明细 |
