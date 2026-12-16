from pathlib import Path
from typing import Optional
import soundfile as sf
import math
import os
import site

from .audio_utils import AudioSegment, crop_audio


class FasterWhisperASR:
    def __init__(
        self,
        model_id: str = "distil-small.en",
        model_path: str | None = None,
        device: str = "auto",
        compute_type: str = "auto",
        language: str = "en",
        beam_size: int = 5,
    ):
        self.model_id = model_id
        self.model_path = model_path
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.model = None

    def _resolve_model_source(self) -> str:
        if not self.model_path:
            return self.model_id

        local_path = Path(self.model_path).expanduser()
        if not local_path.exists():
            project_root = Path(__file__).resolve().parents[3]
            local_path = project_root / self.model_path

        if local_path.exists() and any(local_path.iterdir()):
            return str(local_path)
        return self.model_id

    def load(self):
        if self.model is not None:
            return self.model

        self._configure_cuda_runtime_paths()

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is required for ASR. "
                "Install it with: pip install faster-whisper"
            ) from exc

        self.model = WhisperModel(
            self._resolve_model_source(),
            device=self.device,
            compute_type=self.compute_type,
            download_root=self.model_path,
        )
        return self.model

    @staticmethod
    def _configure_cuda_runtime_paths():
        if os.name != "nt":
            return
        package_roots = [Path(path) for path in site.getsitepackages()]
        package_roots.append(Path(site.getusersitepackages()))
        dll_dirs = ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime")
        paths = []
        for root in package_roots:
            for name in dll_dirs:
                path = root / "nvidia" / name / "bin"
                if path.is_dir() and str(path) not in paths:
                    paths.append(str(path))
        if paths:
            current = os.environ.get("PATH", "").split(os.pathsep)
            os.environ["PATH"] = os.pathsep.join(paths + [p for p in current if p not in paths])

    def transcribe(
        self,
        audio_path: str,
        start: Optional[float] = None,
        end: Optional[float] = None,
    ):
        source_audio = audio_path
        offset = 0.0
        if start is not None or end is not None:
            if start is None or end is None:
                raise ValueError("start and end must be provided together.")
            segment = crop_audio(audio_path, start=start, end=end)
            source_audio = segment.path
            offset = segment.start

        source_duration = sf.info(source_audio).duration

        model = self.load()
        segments, info = model.transcribe(
            source_audio,
            language=self.language,
            beam_size=self.beam_size,
            word_timestamps=False,
        )

        results = []
        text_parts = []
        timestamp_adjustments = []
        for segment in segments:
            text = segment.text.strip()
            if text:
                text_parts.append(text)
            raw_start, raw_end = float(segment.start), float(segment.end)
            valid = math.isfinite(raw_start) and math.isfinite(raw_end)
            bounded_start = min(source_duration, max(0.0, raw_start)) if valid else 0.0
            bounded_end = min(source_duration, max(bounded_start, raw_end)) if valid else 0.0
            if not valid or bounded_start != raw_start or bounded_end != raw_end:
                timestamp_adjustments.append({'segment_index': len(results),
                    'raw_start': raw_start if math.isfinite(raw_start) else None,
                    'raw_end': raw_end if math.isfinite(raw_end) else None,
                    'reason': 'ASR timestamps exceeded analyzed audio bounds or were invalid.'})
            results.append(
                {
                    "start": round(bounded_start + offset, 3),
                    "end": round(bounded_end + offset, 3),
                    "text": text,
                    "avg_logprob": round(float(segment.avg_logprob), 6),
                    "no_speech_prob": round(float(segment.no_speech_prob), 6),
                }
            )

        return {
            "text": " ".join(text_parts).strip(),
            "language": getattr(info, "language", self.language),
            "language_probability": round(float(getattr(info, "language_probability", 0.0)), 6),
            "segments": results,
            "analyzed_interval": {'start': round(offset, 3), 'end': round(offset + source_duration, 3)},
            "timestamp_adjustments": timestamp_adjustments,
            "timestamp_note": "Segment times are bounded ASR estimates, not word alignment; zero-length bounds mean timing is unresolved.",
        }
