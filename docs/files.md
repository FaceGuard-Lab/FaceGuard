# 项目文件索引

从 [main.py](../main.py) 查看单视频入口，从 [实验方法](methods.md) 查看训练与评测命令，从 [结果说明](../results/README.md) 查看实验结论。下表的路径均相对于项目根目录。

训练和评测默认写入 `work/`。其中 `crops/` 存放预处理人脸，`npz/` 存放轨迹特征，`runs/` 存放训练断点、模型和评测输出。可用环境变量 `FACEGUARD_CACHE_DIR` 更换工作目录。随项目提供的实验记录位于 `results/`。

## 入口与说明

| 文件 | 用途 |
|---|---|
| [`README.md`](../README.md) | 项目概览、系统结构和主要实验结论。 |
| [`main.py`](../main.py) | 解析单视频推理参数，检查外部模型文件，输出或保存 JSON 报告。 |
| [`requirements.txt`](../requirements.txt) | Python 依赖与版本要求。视频混剪另需系统安装 FFmpeg。 |
| [`.gitignore`](../.gitignore) | 排除本地环境、运行缓存、视频、压缩包和大型外部模型。 |
| [`configs/release.yaml`](../configs/release.yaml) | 设置全画面模型版本、采样帧数、像素预算、运行设备和告警阈值。 |
| [`docs/architecture.svg`](../docs/architecture.svg) | 展示视频与参考照如何进入两条检测分支，以及各分支输出。 |
| [`docs/methods.md`](../docs/methods.md) | 介绍训练目标、推理命令、评测输入格式和代码来源。 |
| [`docs/files.md`](../docs/files.md) | 按功能列出项目文件、数据流和输出位置。 |

## 视频推理与共享配置

| 文件 | 用途 |
|---|---|
| [`src/__init__.py`](../src/__init__.py) | 声明推理代码包，供训练、评测和单视频入口导入。 |
| [`src/config.py`](../src/config.py) | 定义数据缓存、权重和输出路径，以及人脸检测与图像归一化的默认参数。 |
| [`src/schemas.py`](../src/schemas.py) | 定义轨迹特征、可疑区间和判定结果的数据结构及序列化格式。 |
| [`src/pipeline.py`](../src/pipeline.py) | 调用全画面与人脸分支，分别汇总视频告警、局部告警和目标身份状态。 |
| [`src/global_detector/__init__.py`](../src/global_detector/__init__.py) | 声明全画面检测包。 |
| [`src/global_detector/defakerone2.py`](../src/global_detector/defakerone2.py) | 解码并采样整段视频，根据 DefakerOne2 首个输出位置的 Real/Fake 分数估计生成风险。仅使用视频输入，未实现论文的完整熵路由。 |

## 人脸检测与跟踪

| 文件 | 用途 |
|---|---|
| [`src/face/__init__.py`](../src/face/__init__.py) | 声明人脸检测、对齐、身份特征和跟踪模块所在的包。 |
| [`src/face/detector.py`](../src/face/detector.py) | 调用 YuNet 检测人脸，返回原图坐标下的边框、五点关键点和置信度。 |
| [`src/face/align.py`](../src/face/align.py) | 根据五点关键点对齐视频人脸，分别生成 ArcFace 的 112 像素和 CLIP 的 224 像素方形输入。 |
| [`src/face/reference.py`](../src/face/reference.py) | 对齐参考照片中的人脸，输出 112 × 112 的 RGB 图像。 |
| [`src/face/arcface.py`](../src/face/arcface.py) | 用 ArcFace 提取身份向量，计算参考照相似度与相邻帧的身份变化。 |
| [`src/face/quality.py`](../src/face/quality.py) | 计算面积、置信度、清晰度、偏航、对齐残差和运动速度六项质量特征。 |
| [`src/face/tracker.py`](../src/face/tracker.py) | 结合人脸框重叠程度和身份相似度，通过匈牙利算法关联相邻采样帧中的人脸。 |

## 局部鉴伪与定位

| 文件 | 用途 |
|---|---|
| [`src/local_detector/__init__.py`](../src/local_detector/__init__.py) | 声明局部人脸鉴伪与时段定位包。 |
| [`src/local_detector/engine.py`](../src/local_detector/engine.py) | 串联人脸检测、跟踪、视觉特征提取和时序判定，按人物轨迹返回结果。 |
| [`src/local_detector/gend.py`](../src/local_detector/gend.py) | 定义 GenD-CLIP、成对图像增强与训练损失。微调视觉编码器的 LayerNorm 和分类头。 |
| [`src/local_detector/features.py`](../src/local_detector/features.py) | 分批处理对齐人脸，按输入顺序返回视觉向量、真假分数和篡改类型分数。 |
| [`src/local_detector/bigru.py`](../src/local_detector/bigru.py) | 定义 TrackTempoNet 和联合损失。双向 GRU 融合视觉、身份与质量信息，输出逐帧及轨迹级预测。 |
| [`src/local_detector/calibrator.py`](../src/local_detector/calibrator.py) | 计算温度缩放、校准误差和负样本分位数阈值，并读写校准参数。 |
| [`src/local_detector/decoder.py`](../src/local_detector/decoder.py) | 用高低双阈值将帧分数转换为可疑区间，合并相邻片段，结合质量与身份信息判定轨迹状态。 |

## 数据准备

| 文件 | 用途 |
|---|---|
| [`data/README.md`](../data/README.md) | 列出各数据集的目录布局、样本规模和训练、验证、测试用途。 |
| [`data/__init__.py`](../data/__init__.py) | 声明数据划分与预处理包。 |
| [`data/splits.py`](../data/splits.py) | 读取 FF++ 划分，解析 DFD 演员和 Celeb-DF 访谈信息，检查参考样本的配对条件。 |
| [`data/splits/train.json`](../data/splits/train.json) | FF++ 训练集的原片编号对，覆盖 720 个原片 ID。 |
| [`data/splits/val.json`](../data/splits/val.json) | FF++ 验证集的原片编号对，覆盖 140 个原片 ID。 |
| [`data/splits/test.json`](../data/splits/test.json) | FF++ 测试集的原片编号对，覆盖 140 个原片 ID。 |
| [`data/manifests/expanded300.json`](../data/manifests/expanded300.json) | 固定全画面评测的 300 条样本，记录来源版本、文件路径、标签与校验信息。 |
| [`data/manifests/spliced.json`](../data/manifests/spliced.json) | 记录 65 条验证混剪和 115 条测试混剪的来源、篡改类型和标注时间区间。 |
| [`data/preprocess/__init__.py`](../data/preprocess/__init__.py) | 声明混剪重建、人脸提取与特征缓存包。 |
| [`data/preprocess/prepare.py`](../data/preprocess/prepare.py) | 按清单重建固定混剪，再调度人脸提取并生成样本索引。 |
| [`data/preprocess/splice.py`](../data/preprocess/splice.py) | 在标注时段混合同源真假视频帧，使用五帧余弦过渡并编码为 H.264 视频。 |
| [`data/preprocess/extract.py`](../data/preprocess/extract.py) | 采样视频、检测并对齐人脸，保存裁脸、质量信息、ArcFace 向量和轨迹编号。 |
| [`data/preprocess/cache.py`](../data/preprocess/cache.py) | 读取裁脸和跟踪数据，用选定的 GenD 权重重算视觉特征，按轨迹保存数组和索引。 |

## 训练与校准

| 文件 | 用途 |
|---|---|
| [`train/__init__.py`](../train/__init__.py) | 声明训练与校准包。 |
| [`train/train_gend.py`](../train/train_gend.py) | 配对同源真假帧并微调 CLIP，按 DFD 非测试监控集的 AUROC 选择增量权重。 |
| [`train/sequences.py`](../train/sequences.py) | 从轨迹缓存构造普通样本、在线混剪和跨场景身份配对，并计算时序网络的验证指标。 |
| [`train/train_bigru.py`](../train/train_bigru.py) | 固定视觉特征训练时序网络，按验证分数选取最佳轮次，再调用校准程序。 |
| [`train/calibrate.py`](../train/calibrate.py) | 用验证集拟合真假与身份温度，按负样本分位数确定告警阈值，按匹配准确率选择身份阈值。 |

## 评测与测试

| 文件 | 用途 |
|---|---|
| [`evaluate/__init__.py`](../evaluate/__init__.py) | 声明评测脚本与统计指标包。 |
| [`evaluate/eval_defaker.py`](../evaluate/eval_defaker.py) | 校验固定清单中的 300 条视频，记录全画面生成分数并按数据集和标签统计告警数。 |
| [`evaluate/eval_gend.py`](../evaluate/eval_gend.py) | 对每条视频的采样人脸分数取平均，输出四组测试集的逐视频预测、AUROC 和等错误率。 |
| [`evaluate/eval_temporal.py`](../evaluate/eval_temporal.py) | 从缓存轨迹评测篡改区间、逐帧判断、帧间稳定性和身份配对，保存定位明细与汇总指标。 |
| [`evaluate/eval_pipeline.py`](../evaluate/eval_pipeline.py) | 从带标签的视频清单运行双分支推理，逐条记录告警、未告警、证据不足或处理失败。 |
| [`evaluate/metrics.py`](../evaluate/metrics.py) | 计算时间区间重叠率、定位 AP、帧间翻转次数及自助采样置信区间等指标。 |
| [`tests/__init__.py`](../tests/__init__.py) | 声明测试包，供 unittest 自动发现测试用例。 |
| [`tests/test_pipeline.py`](../tests/test_pipeline.py) | 测试目标与非目标告警区分、证据不足、无参考照及全片告警后继续定位的逻辑。 |

## 模型文件与校准参数

| 文件 | 用途 |
|---|---|
| [`weights/README.md`](../weights/README.md) | 说明所附权重、外部模型的下载来源和放置位置。 |
| [`weights/YuNet.LICENSE`](../weights/YuNet.LICENSE) | YuNet 检测器的使用许可。 |
| [`weights/face_detection_yunet_2023mar.onnx`](../weights/face_detection_yunet_2023mar.onnx) | OpenCV Zoo 发布的 YuNet 人脸检测器。 |
| [`weights/gend_l14_sym_delta.pt`](../weights/gend_l14_sym_delta.pt) | 保存微调后的 LayerNorm 与分类头参数，需配合原始 CLIP ViT-L/14 权重加载。 |
| [`weights/track_tempo_l14_bigru.pt`](../weights/track_tempo_l14_bigru.pt) | 保存时序网络结构配置和参数，输入为配套视觉模型产生的轨迹特征。 |
| [`weights/calibration_params_l14.json`](../weights/calibration_params_l14.json) | 保存温度、身份与真假阈值、质量条件和区间合并参数。 |
| [`weights/checksums.json`](../weights/checksums.json) | 记录随项目提供的模型、校准文件、版本清单和许可的 SHA-256 校验值。 |
| [`weights/defakerone2.catalog.json`](../weights/defakerone2.catalog.json) | 记录外部 DefakerOne2 模型的仓库、版本与文件清单，不含模型参数。 |

## 实验记录

| 文件 | 用途 |
|---|---|
| [`results/README.md`](../results/README.md) | 汇总分项结果、评测方法及离线组合实验的适用范围。 |
| [`results/defaker/expanded300.md`](../results/defaker/expanded300.md) | 记录三个数据集上的首次全画面推理汇总和原始报告链接。 |
| [`results/gend/metrics.json`](../results/gend/metrics.json) | 汇总四组测试集与 DFD 非测试池的样本数、AUROC 与等错误率。 |
| [`results/gend/predictions.csv`](../results/gend/predictions.csv) | 保存四组实验共 1,995 行逐视频分数和标签。FF++ 与 FaceShifter 共享部分真片。 |
| [`results/temporal/metrics.json`](../results/temporal/metrics.json) | 保存时段定位、帧级检测、误报率和身份辅助任务指标。 |
| [`results/temporal/intervals.json`](../results/temporal/intervals.json) | 按视频编号保存 115 条测试混剪的预测区间，可与固定混剪清单对照。 |
| [`results/training/gend.json`](../results/training/gend.json) | 记录 GenD 的 8 轮损失、监控集指标及选轮结果。 |
| [`results/training/bigru.json`](../results/training/bigru.json) | 记录 BiGRU 最佳轮次、验证帧级 F1、身份 AUROC 与训练用时。 |
| [`results/pipeline/panel315.csv`](../results/pipeline/panel315.csv) | 保存 315 条离线组合实验的分支分数、标签和告警结果。 |
| [`results/pipeline/metrics.json`](../results/pipeline/metrics.json) | 汇总该批离线组合样本的阈值、F1 和 AUROC。 |
