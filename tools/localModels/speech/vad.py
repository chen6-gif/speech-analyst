from dataclasses import dataclass
from pathlib import Path
from typing import List

from .audio_utils import load_audio


@dataclass
class SpeechSegment:
    start: float
    end: float


class SileroVAD:
    def __init__(self, threshold: float = 0.5, model_path: str | None = None):
        self.threshold = threshold
        self.model_path = model_path
        self.model = None
        self.get_speech_timestamps = None

    def load(self):
        if self.model is not None:
            return self.model

        if self.model_path:
            local_path = Path(self.model_path).expanduser()
            if not local_path.exists():
                project_root = Path(__file__).resolve().parents[3]
                local_path = project_root / self.model_path
            if local_path.exists():
                try:
                    import torch
                    from silero_vad import get_speech_timestamps
                except ImportError as exc:
                    raise ImportError(
                        "torch and silero-vad are required to load local Silero VAD."
                    ) from exc

                self.model = torch.jit.load(str(local_path), map_location="cpu")
                self.get_speech_timestamps = get_speech_timestamps
                return self.model

        try:
            from silero_vad import load_silero_vad, get_speech_timestamps

            self.model = load_silero_vad()
            self.get_speech_timestamps = get_speech_timestamps
            return self.model
        except ImportError:
            pass

        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch or silero-vad is required for Silero VAD. Install dependencies with: "
                "pip install -r requirements.txt"
            ) from exc

        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
        )
        self.model = model
        self.get_speech_timestamps = utils[0]
        return self.model

    def detect(self, audio_path: str, sample_rate: int = 16000) -> List[SpeechSegment]:
        path = Path(audio_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        self.load()
        waveform, sample_rate = load_audio(str(path), sample_rate=sample_rate, mono=True)
        audio = waveform.squeeze(0)
        timestamps = self.get_speech_timestamps(
            audio,
            self.model,
            sampling_rate=sample_rate,
            threshold=self.threshold,
        )

        return [
            SpeechSegment(
                start=item["start"] / sample_rate,
                end=item["end"] / sample_rate,
            )
            for item in timestamps
        ]
