# 数据集与划分

人脸分支使用 FF++ 和 Google DFD 训练。FF++ 提供同一底片的真实版本与伪造版本，便于构造局部篡改。DFD 含同一演员在不同场景中的录像，可把参考照和待检轨迹取自不同场景。

## 训练和验证

| 来源 | 样本规模 | 用途 |
|---|---|---|
| FF++ c23 | 1,000 条原片，每条对应 4 种伪造。按 720 / 140 / 140 个原片 ID 分组，完整配置对应 3,600 / 700 / 700 条视频 | 同源帧配对训练 GenD，常规轨迹和在线混剪训练 BiGRU |
| FF++ 在线混剪 | 每轮约 1,440 次抽样 | 在真实轨迹的中间一段混入同源伪造特征，按帧提供监督 |
| FF++ 固定混剪 | 验证 65 条，来自 53 个底片；测试 115 条，来自 81 个底片 | 固定视频用于选轮、校准及区间测试，两组底片 ID 无交集 |
| Google DFD | 非测试池 1,849 条，235 真、1,614 假。演员 01–14 用于训练，15–18 用于验证 | 训练时序网络的身份辅助任务。GenD 从非测试池最多取 200 真、200 假选轮，不用 DFD 更新视觉网络权重 |

FF++ 的四种方法为 Deepfakes、FaceSwap、Face2Face 和 NeuralTextures。划分规模按完整数据计算，未单独统计检脸和轨迹筛选后实际参与训练的独立视频数。DFD 中跨训练演员和验证演员的伪造对归到验证组，训练与验证可能包含相同演员。跨测试组与非测试组的混合样本排除。

[FF++ 划分文件](splits/) · [DFD 身份分组规则](splits.py) · [固定混剪标注](manifests/spliced.json)

## 测试

| 任务 | 使用数据 |
|---|---|
| 人脸鉴伪 | FF++ 700 条、FaceShifter 280 条、DFD 保留的 10 名演员 497 条、Celeb-DF-v2 518 条 |
| 区间定位 | 115 条混剪中有 35 条 Deepfakes、35 条 FaceSwap、22 条 Face2Face 和 23 条 NeuralTextures |
| 参考照与轨迹配对 | DFD 866 对、Celeb-DF-v2 966 对。配对数与视频数分别统计 |
| 全画面生成 | GenBuster-mini、ViF-CoT 各 50 真和 50 假，FilmBench 100 条生成视频。[样本清单](manifests/expanded300.json)保留来源、版本、相对路径和校验值 |

FaceShifter 复用 FF++ 测试原片。历史组合评测又抽取了其中部分样本，不能把各项样本数相加作为独立视频总数。

## 原始数据目录

视频由数据提供方分发。[FF++ 与 DFD](https://github.com/ondyari/FaceForensics) 和 [Celeb-DF-v2](https://github.com/yuezunli/celeb-deepfakeforensics) 按各自要求申请。将以下目录的共同父目录传给预处理脚本。尖括号代表方法名。

```text
FaceForensics++/original_sequences/youtube/c23/videos/
FaceForensics++/manipulated_sequences/<方法名>/c23/videos/
DFD/original_sequences/actors/c23/videos/
DFD/manipulated_sequences/DeepFakeDetection/c23/videos/
Celeb-DF-v2/List_of_testing_videos.txt
Celeb-DF-v2/Celeb-real/
Celeb-DF-v2/Celeb-synthesis/
Celeb-DF-v2/YouTube-real/
```

全画面评测另用一个根目录。解压 [GenBuster](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini)、[ViF-CoT](https://huggingface.co/datasets/JoeLeelyf/ViF-CoT-4K) 和 [FilmBench](https://huggingface.co/datasets/skylenage/FilmBench) 后，按清单中的 `dataset/archive_member` 放置对应文件。ViF-CoT 有 90 条样本缺少独立的 SHA-256 值，需在全画面评测根目录保留原始 `source_videos.zip`。评测程序先校验压缩包，再对照包内文件检查解压后的视频。
