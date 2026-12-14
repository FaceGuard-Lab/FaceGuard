# 实验方法与运行说明

## 模型与训练

**视觉编码。** 对齐后的 224 × 224 人脸输入 CLIP ViT-L/14。每个训练样本由同一底片的真假帧组成，两帧使用相同的退化增强。冻结大部分视觉参数，更新 LayerNorm 和分类头，共 107,525 个可训练参数。训练目标包括真假分类、类型分类、特征对齐和均匀性约束。Adam 的学习率从 1e-5 预热至 3e-4，再按余弦下降。训练 8 轮，第 8 轮在 DFD 监控集上取得最高 AUROC 0.95308。

**时序判断。** 对一条轨迹的每个采样时刻，视觉网络输出 1024 维特征及真假、类型两组分数。ArcFace 的 512 维向量用于计算参考照相似度均值、最大值和相邻帧身份变化，再加上有无参考照的标记，共 4 维。网络还接收面积、检测置信度、清晰度、偏航、对齐残差和运动速度。双向 GRU 读取同一人的前后帧，输出逐帧真假判断，辅助预测身份和类型。

固定视觉网络后，每轮抽取 4,800 个序列，普通 FF++ 轨迹、动态混剪、DFD 配对的抽样概率分别为 35%、30%、35%。序列最长 96 步，每批 32 条。使用 AdamW，初始学习率 8e-4，训练 12 轮。按 0.6 × 帧 F1 + 0.4 × 身份 AUROC 选轮，第 6 轮的两项验证结果为 0.8800 和 0.9742。

**时间定位。** 时序分数经温度校准后，高于或等于 0.6828 时开始记录区间，低于高阈值的 65% 时结束。合并间隔不超过 0.3 秒的区间，以 0.5 秒为最短时长筛选片段，边界处允许半个采样间隔的误差。身份头使用独立的校准参数。低质量帧占比达到 70% 的轨迹单独标记。

## 运行

在项目根目录操作。建议使用 Python 3.11 或 3.12。完整推理默认使用支持 BF16 的 CUDA 设备，视频混剪依赖 FFmpeg。环境文件列出算法依赖，未锁定特定平台的 CUDA 安装包。

```bash
python -m unittest discover
```

这条命令使用 Python 标准库测试结果汇总逻辑。后续步骤需要安装依赖并按[权重说明](../weights/README.md)准备模型。

```bash
python -m pip install -r requirements.txt
python main.py --check
python main.py input.mp4 --reference person.jpg --output report.json
```

参考照可省略，也可重复传入最多三张同一人的照片，每张应只含一张清晰人脸。输出包含全片分数、轨迹编号、坐标、身份判断和可疑区间。没有参考照时不推断目标归属。若没有有效轨迹且全片未告警，返回证据不足。模型缺失或推理失败时终止并报告错误。

全片按每秒 2 帧、最多 32 帧采样，默认以 0.5 为全画面告警阈值。人脸分支按约每秒 8 帧、最多 240 帧采样，按帧号与帧率换算时间。长视频会降低人脸采样密度，可变帧率视频的时间戳可能存在偏差。全片告警不会自动归为某一人物的局部伪造。

## 重新训练与评测

以下命令均使用[规定的数据布局](../data/README.md)。将 DATA_ROOT、GLOBAL_ROOT 和 manifest.jsonl 替换成实际路径。默认产物写入 `work/`，与随项目提供的权重和结果分开。训练脚本会读取 `work/runs/` 下的 `train_gend_resume.pt` 和 `train_bigru_resume.pt`，从已完成的轮次继续。独立训练时请设置 `FACEGUARD_CACHE_DIR` 指向新的空目录，并将下方的 `work/runs` 替换为该目录下的 `runs`。

```bash
python -m data.preprocess.prepare DATA_ROOT
python -m train.train_gend
python -m data.preprocess.cache --weights work/runs
python -m train.train_bigru
python -m evaluate.eval_gend --weights work/runs
python -m evaluate.eval_temporal --weights work/runs
python -m evaluate.eval_defaker GLOBAL_ROOT
python -m evaluate.eval_pipeline manifest.jsonl --weights work/runs
```

若只评测所附权重，可省去两条训练命令，并去掉其余命令的 `--weights work/runs`。人脸缓存与视觉权重须配套，更换权重后应重新生成。时序训练结束后自动在验证集拟合校准参数。全画面评测单独运行，不依赖轨迹缓存。

独立系统评测的清单为每行一个 JSON 对象，例如 `{"video":"clips/a.mp4","label":1,"references":["refs/person.jpg"]}`。路径相对于清单所在目录，0 表示真片、1 表示存在异常。该入口分别统计告警、未告警、证据不足和失败数。历史组合评测的 315 条记录不含原视频，不能直接当作这份清单。

## 代码来源

- [人脸与训练仓库 · 08b1bf2](https://github.com/enred233/video-face-forgery-detection/tree/08b1bf29b5d4a2460c56afdc07090a430dfed9f5) 提供检测、跟踪、GenD、BiGRU、校准和实验记录。视觉微调参考 Yermakov 等人的 [Deepfake Detection that Generalizes Across Benchmarks](https://doi.org/10.60882/cispa.32781444)。
- [全画面实验仓库 · 33537bf](https://github.com/HungriestFool/ai-video-detection-lab/tree/33537bfaf4867794e279b5551d8ad76cee7c6955) 提供 DefakerOne2 的视频采样、Real/Fake 标签打分、配置和 300 条样本清单。
- [工作台仓库 · 792e6c4](https://github.com/A-123287/faceguard-workbench/blob/792e6c43203d7090c4495f8ff696a3e663982061/server.py#L222-L236) 提供参考照的五点相似变换。视频帧沿用训练时的双尺度对齐。

报告中的指标取自上述分支实验和离线组合记录。统一入口的单元测试只验证决策逻辑，尚无独立测试集上的全流程评测结果。
