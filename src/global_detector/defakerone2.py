"""解码并采样整段视频，根据 DefakerOne2 首个输出位置的 Real/Fake 分数估计生成风险。仅使用视频输入，未实现论文的完整熵路由。
推理时才加载模型依赖。"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import math
import random
import time
from pathlib import Path
from typing import Any

ADAPTER_VERSION = "defakerone2-video-only-v2"
SCORE_METHOD = "full_vocab_exact_label_variants_v1"
PROMPT = "Is this video real or fake? Answer only Real or Fake"
DEFAULT_REVISION = "00111bb17f534a42fa66ccd07bb82390a0019174"


@dataclasses.dataclass(frozen=True)
class Settings:
    """全画面模型的版本、解码预算、数据类型及分类阈值配置。"""
    model_id: str = "defakerone2-preview-video-only"
    hf_repo: str = "qcf568/DefakerOne2"
    revision: str = DEFAULT_REVISION
    subfolder: str = "preview"
    dtype: str = "bfloat16"
    device: str = "cuda:0"
    attn_implementation: str = "sdpa"
    fps: float = 2.0
    min_frames: int = 4
    max_frames: int = 32
    num_frames: int | None = None
    min_video_pixels: int = 4096
    max_video_pixels: int = 25165824
    threshold: float = 0.5
    minimum_label_mass: float = 0.01
    strict_output: bool = False
    seed: int = 20261209

    def validate(self) -> None:
        if not self.model_id or not self.revision or not self.hf_repo:
            raise ValueError("model_id, hf_repo and revision must be nonempty")
        if self.subfolder not in {"preview", "release"}:
            raise ValueError("subfolder must be preview or release")
        if self.dtype not in {"bfloat16", "float16", "float32"}:
            raise ValueError("dtype must be bfloat16, float16 or float32")
        if self.attn_implementation not in {"sdpa", "eager", "flash_attention_2"}:
            raise ValueError("unsupported attention implementation")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        if not 1 <= self.min_frames <= self.max_frames:
            raise ValueError("require 1 <= min_frames <= max_frames")
        if self.num_frames is not None and not 1 <= self.num_frames <= self.max_frames:
            raise ValueError("num_frames must be between 1 and max_frames")
        if not 1024 <= self.min_video_pixels <= self.max_video_pixels:
            raise ValueError("invalid total video pixel budget")
        if not 0 < self.threshold < 1 or not 0 <= self.minimum_label_mass <= 1:
            raise ValueError("invalid classification threshold or minimum_label_mass")
        if self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be cpu or cuda[:index]")


def sha256_file(path: Path) -> str:
    """计算文件的 SHA-256 摘要，供模型和样本完整性检查使用。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_settings(path: Path | None, overrides: dict[str, Any]) -> Settings:
    """读取 YAML 配置并应用调用方指定的非空覆盖项。"""
    values: dict[str, Any] = {}
    if path is not None:
        import yaml

        values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(values, dict):
            raise ValueError("model config must contain a mapping")
        unknown = set(values) - {field.name for field in dataclasses.fields(Settings)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
    values.update({key: value for key, value in overrides.items() if value is not None})
    if overrides.get("fps") is not None:
        values["num_frames"] = None
    if values.get("subfolder") == "release" and "model_id" not in overrides:
        values["model_id"] = "defakerone2-release-video-only"
    settings = Settings(**values)
    settings.validate()
    return settings


def exact_label_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Collect only single tokens whose decoded text is exactly Real or Fake.

    Substring matching would incorrectly include tokens such as 'faker'. The
    normalization sums disjoint token sets, including optional leading spaces.
    """
    found: dict[str, list[int]] = {}
    for name in ("real", "fake"):
        token_ids = set()
        for form in (name, name.capitalize(), name.upper()):
            for prefix in ("", " ", "\n"):
                encoded = tokenizer.encode(prefix + form, add_special_tokens=False)
                if len(encoded) != 1:
                    continue
                decoded = tokenizer.decode(encoded, skip_special_tokens=False)
                if decoded.strip().casefold() == name:
                    token_ids.add(int(encoded[0]))
        if not token_ids:
            raise ValueError(f"tokenizer has no exact single-token {name} label")
        found[name] = sorted(token_ids)
    if set(found["real"]) & set(found["fake"]):
        raise ValueError("Real and Fake token sets overlap")
    return found


def logsumexp(values: list[float]) -> float:
    """在对数域稳定合并多个候选词元的分数，避免直接取指数造成溢出。"""
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("class logits must be nonempty and finite")
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def conditional_fake_score(real_logits: list[float], fake_logits: list[float]) -> float:
    """Return P(Fake | next token belongs to an exact Real/Fake label set)."""
    real, fake = logsumexp(real_logits), logsumexp(fake_logits)
    delta = real - fake
    if delta >= 0:
        ratio = math.exp(-delta)
        return ratio / (1.0 + ratio)
    return 1.0 / (1.0 + math.exp(delta))


def sample_indices(total_frames: int, source_fps: float, settings: Settings) -> list[int]:
    """Uniform whole-video sampling matching the processor's FPS/count rule.

    The max_frames cap is explicitly smaller than the checkpoint's 768 default.
    Unlike the complete paper pipeline, there is no entropy routing or cropping.
    """
    if total_frames < 1 or source_fps <= 0 or not math.isfinite(source_fps):
        raise ValueError("video has no frames or valid FPS metadata")
    if settings.num_frames is None:
        count = min(
            max(int(total_frames / source_fps * settings.fps), settings.min_frames),
            settings.max_frames,
            total_frames,
        )
    else:
        count = min(settings.num_frames, total_frames)
    if count == 1:
        return [0]
    return [round(index * (total_frames - 1) / (count - 1)) for index in range(count)]


def decode_video(path: Path, settings: Settings) -> tuple[Any, Any]:
    """Decode RGB with PyAV, preserving original FPS and selected frame indices.

    Some MP4/WebM containers omit their frame count. Count frames in a separate
    pass in that case, without retaining the entire uncompressed video in RAM.
    """
    import av
    import numpy as np
    from transformers.video_utils import VideoMetadata

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("file has no video stream")
        stream = container.streams.video[0]
        total_frames = stream.frames
        source_fps = float(stream.average_rate or stream.guessed_rate or 0)
        if total_frames <= 0:
            total_frames = sum(1 for _ in container.decode(video=0))
    indices = sample_indices(total_frames, source_fps, settings)
    wanted = set(indices)
    frames, actual_indices = [], []
    with av.open(str(path)) as container:
        for frame_index, frame in enumerate(container.decode(video=0)):
            if frame_index in wanted:
                frames.append(frame.to_ndarray(format="rgb24"))
                actual_indices.append(frame_index)
            if frame_index >= indices[-1]:
                break
    if actual_indices != indices:
        raise ValueError("decoded frame count differs from container metadata; repair/remux the video")
    video = np.stack(frames)
    metadata = VideoMetadata(
        total_num_frames=total_frames,
        fps=source_fps,
        width=video.shape[2],
        height=video.shape[1],
        duration=total_frames / source_fps,
        video_backend="pyav",
        frames_indices=actual_indices,
    )
    return video, metadata


class DefakerOne2:
    """One video per forward pass; model weights stay loaded between samples."""

    def __init__(self, settings: Settings, model_path: Path | None = None):
        import torch
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        settings.validate()
        self.settings, self.torch = settings, torch
        self.device = torch.device(settings.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable; choose a GPU environment or explicitly use --device cpu --dtype float32"
            )
        if (
            self.device.type == "cuda"
            and settings.dtype == "bfloat16"
            and not torch.cuda.is_bf16_supported()
        ):
            raise RuntimeError("this GPU does not support bfloat16; select --dtype float16")
        random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(settings.seed)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
        local_path = model_path.expanduser().resolve() if model_path else None
        if local_path and not (local_path / "config.json").is_file():
            variant_path = local_path / settings.subfolder
            if (variant_path / "config.json").is_file():
                local_path = variant_path
            else:
                raise FileNotFoundError(
                    "model-path must contain config.json, or a preview/release subdirectory"
                )
        source = str(local_path) if local_path else settings.hf_repo
        load_kwargs = (
            {"local_files_only": True}
            if local_path
            else {"revision": settings.revision, "subfolder": settings.subfolder}
        )
        self.processor = AutoProcessor.from_pretrained(source, trust_remote_code=False, **load_kwargs)
        self.label_ids = exact_label_token_ids(self.processor.tokenizer)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            source,
            dtype=getattr(torch, settings.dtype),
            device_map={"": str(self.device)},
            attn_implementation=settings.attn_implementation,
            trust_remote_code=False,
            **load_kwargs,
        )
        self.model.eval()
        if self.model.config.model_type != "qwen3_5":
            raise ValueError("expected a Qwen3.5 DefakerOne2 checkpoint")
        processor_class = type(self.processor).__name__
        if processor_class not in {"Qwen3VLProcessor", "Qwen3_5Processor"}:
            raise ValueError(f"unexpected processor: {processor_class}")
        self.provenance = {
            "adapter_version": ADAPTER_VERSION,
            "score_method": SCORE_METHOD,
            "protocol": "video_only_uniform_whole_video_no_entropy_routing",
            "requested_hf_repo": settings.hf_repo,
            "requested_revision": settings.revision,
            "resolved_revision": getattr(self.model.config, "_commit_hash", None),
            "local_weights": bool(local_path),
            "local_revision_verified": False if local_path else None,
            "variant": settings.subfolder,
            "settings": dataclasses.asdict(settings),
            "label_token_ids": self.label_ids,
            "prompt": PROMPT,
            "processor_class": processor_class,
            "chat_template_sha256": hashlib.sha256(
                str(self.processor.chat_template).encode()
            ).hexdigest(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "torchvision", "transformers", "accelerate", "av", "numpy")
            },
            "device_name": torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda"
            else "cpu",
            "local_config_sha256": sha256_file(local_path / "config.json") if local_path else None,
        }

    def predict(self, path: Path) -> dict[str, Any]:
        torch, settings = self.torch, self.settings
        self.failure_context = {"stage": "validate_input"}
        if not path.is_file():
            raise FileNotFoundError(str(path))
        self.failure_context["stage"] = "device_preparation"
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        self.failure_context["stage"] = "decode_video"
        video, metadata = decode_video(path, settings)
        return self._predict_decoded(path, video, metadata, start)

    def _predict_decoded(self, path: Path, video: Any, metadata: Any, start: float) -> dict[str, Any]:
        # Shared original processor/forward/scoring body. The baseline predict()
        # keeps its original decoder, sampling, prompt, settings and timer start.
        torch, settings = self.torch, self.settings
        self.failure_context.update(
            stage="chat_template",
            decoded_video_type=type(video).__name__,
            decoded_video_shape=list(getattr(video, "shape", ())),
            video_metadata_type=type(metadata).__name__,
        )
        messages = [
            {
                "role": "user",
                "content": [{"type": "video", "video": str(path)}, {"type": "text", "text": PROMPT}],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        self.failure_context["stage"] = "processor"
        # Transformers 5.2 ignores flat return_tensors for a modality when that
        # modality also has a nested kwargs dictionary. Set it in both branches.
        # Metadata is supplied to the video processor for timestamps, then the
        # outer Qwen processor removes it before returning model input tensors.
        inputs = self.processor(
            text=[text],
            videos=[video],
            videos_kwargs={
                "video_metadata": [metadata],
                "do_sample_frames": False,
                "return_tensors": "pt",
                "return_metadata": True,
                "size": {
                    "shortest_edge": settings.min_video_pixels,
                    "longest_edge": settings.max_video_pixels,
                },
            },
            text_kwargs={"add_special_tokens": False, "return_tensors": "pt"},
        )
        inputs.pop("video_metadata", None)
        self.failure_context.update(
            stage="processor_tensor_contract",
            processor_output_types={key: type(value).__name__ for key, value in inputs.items()},
        )
        for key in ("input_ids", "pixel_values_videos", "video_grid_thw"):
            if key not in inputs or not torch.is_tensor(inputs[key]):
                raise TypeError(
                    f"processor must return {key} as a torch.Tensor; got "
                    f"{type(inputs.get(key)).__name__}"
                )
        grid = inputs.get("video_grid_thw")
        grid_list = grid.tolist() if grid is not None else None
        input_tokens = int(inputs["input_ids"].shape[-1])
        self.failure_context["stage"] = "move_inputs_to_device"
        inputs = {
            key: value.to(self.device) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        self.failure_context["stage"] = "model_forward"
        with torch.inference_mode():
            output = self.model(**inputs, logits_to_keep=1, use_cache=False)
            self.failure_context["stage"] = "score_labels"
            logits = output.logits[0, -1].float()
            real_values = logits[self.label_ids["real"]].tolist()
            fake_values = logits[self.label_ids["fake"]].tolist()
            score = conditional_fake_score(real_values, fake_values)
            all_label_ids = self.label_ids["real"] + self.label_ids["fake"]
            label_mass = float(
                torch.exp(
                    torch.logsumexp(logits[all_label_ids], dim=0) - torch.logsumexp(logits, dim=0)
                ).item()
            )
            top_id = int(logits.argmax().item())
            top_token = self.processor.tokenizer.decode([top_id], skip_special_tokens=False)
        if not math.isfinite(label_mass):
            raise ValueError("nonfinite probability mass from model logits")
        warnings = []
        if top_id not in all_label_ids:
            warnings.append("greedy_next_token_is_not_an_exact_real_fake_label")
        if label_mass < settings.minimum_label_mass:
            warnings.append("low_real_fake_token_probability_mass")
        if warnings and settings.strict_output:
            raise ValueError("unexpected classification output: " + ", ".join(warnings))
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        predicted_label = int(score >= settings.threshold)
        return {
            "score_fake": score,
            "label": predicted_label,
            "pred_label": predicted_label,
            "latency_s": time.perf_counter() - start,
            "error": None,
            "diagnostics": {
                "label_probability_mass": label_mass,
                "greedy_next_token": top_token,
                "warnings": warnings,
                "source_fps": metadata.fps,
                "source_total_frames": metadata.total_num_frames,
                "sampled_frame_indices": metadata.frames_indices,
                "sampled_timestamps_s": [index / metadata.fps for index in metadata.frames_indices],
                "video_grid_thw": grid_list,
                "input_tokens": input_tokens,
                "peak_allocated_gpu_gib": (
                    torch.cuda.max_memory_allocated(self.device) / 1024**3
                    if self.device.type == "cuda"
                    else None
                ),
            },
        }
