# 权重与校准参数

| 已随项目提交 | 用途 |
|---|---|
| [face_detection_yunet_2023mar.onnx](face_detection_yunet_2023mar.onnx) | OpenCV Zoo 人脸检测器，附 [YuNet 许可](YuNet.LICENSE) |
| [gend_l14_sym_delta.pt](gend_l14_sym_delta.pt) | 第 8 轮的 LayerNorm 与分类头增量，需与 CLIP L/14 同时加载 |
| [track_tempo_l14_bigru.pt](track_tempo_l14_bigru.pt) | 第 6 轮时序网络及其结构参数，视觉特征维度 1024 |
| [calibration_params_l14.json](calibration_params_l14.json) | 与上述时序网络配套的温度、阈值和区间参数 |

[文件校验值](checksums.json)采用 SHA-256。只读实验结果或复算指标无需准备其他权重。

## 完整推理需要的外部文件

下表路径以本目录为起点。仅准备所列版本即可。

| 本地路径 | 来源 |
|---|---|
| `w600k_r50.onnx` | [InsightFace buffalo_l](https://github.com/deepinsight/insightface/releases/tag/v0.7) 中的 ArcFace 身份模型 |
| `clip-vit-large-patch14/` | [OpenAI CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/main) 的 `config.json` 和 `model.safetensors` |
| `defakerone2/preview/` | [DefakerOne2 preview](https://huggingface.co/qcf568/DefakerOne2/tree/00111bb17f534a42fa66ccd07bb82390a0019174/preview) 的模型、处理器、词表与模板，见[版本清单](defakerone2.catalog.json) |

ArcFace 文件 SHA-256 为 `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`。外部模型按各自的许可和使用范围获取。
