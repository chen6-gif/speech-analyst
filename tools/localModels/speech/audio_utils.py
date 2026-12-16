from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
from typing import List

import numpy as np
import torch


@dataclass
class AudioSegment:
    start: float
    end: float
    path: str | None = None


def load_audio(audio_path: str, sample_rate: int = 16000, mono: bool = True):
    try:
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise ImportError("soundfile and scipy are required for audio loading.") from exc

    path = Path(audio_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data, original_sample_rate = sf.read(str(path), dtype="float32", always_2d=True)

    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)

    if original_sample_rate != sample_rate:
        divisor = math.gcd(original_sample_rate, sample_rate)
        data = resample_poly(
            data,
            sample_rate // divisor,
            original_sample_rate // divisor,
            axis=0,
        ).astype(np.float32)

    peak = np.max(np.abs(data))
    if peak > 0:
        data = data / peak

    waveform = torch.from_numpy(data.T).float()
    return waveform, sample_rate


def _save_audio(audio_path: Path, waveform, sample_rate: int):
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError("soundfile is required for audio saving.") from exc

    data = waveform.detach().cpu().numpy().T
    if data.shape[1] == 1:
        data = data[:, 0]
    sf.write(str(audio_path), data, sample_rate)


def save_audio_segment(audio_path: str, output_path: str, start: float, end: float) -> AudioSegment:
    if start < 0:
        raise ValueError("start must be non-negative.")
    if end <= start:
        raise ValueError("end must be greater than start.")

    waveform, sample_rate = load_audio(audio_path)
    total_samples = waveform.shape[1]
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(total_samples, int(end * sample_rate))

    if end_sample <= start_sample:
        raise ValueError("Requested audio segment is empty.")

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    _save_audio(output, waveform[:, start_sample:end_sample], sample_rate)
    return AudioSegment(
        start=start_sample / sample_rate,
        end=end_sample / sample_rate,
        path=str(output),
    )


def crop_audio(audio_path: str, start: float, end: float) -> AudioSegment:
    if start < 0:
        raise ValueError("start must be non-negative.")
    if end <= start:
        raise ValueError("end must be greater than start.")

    waveform, sample_rate = load_audio(audio_path)
    total_samples = waveform.shape[1]
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(total_samples, int(end * sample_rate))

    if end_sample <= start_sample:
        raise ValueError("Requested audio segment is empty.")

    segment_dir = Path(tempfile.mkdtemp(prefix="speechagent_crops_"))
    segment_path = segment_dir / "crop.wav"
    _save_audio(segment_path, waveform[:, start_sample:end_sample], sample_rate)
    return AudioSegment(
        start=start_sample / sample_rate,
        end=end_sample / sample_rate,
        path=str(segment_path),
    )


def split_audio(
    audio_path: str,
    window_sec: float = 3.0,
    hop_sec: float = 1.5,
    min_duration_sec: float = 1.0,
) -> List[AudioSegment]:
    waveform, sample_rate = load_audio(audio_path)
    total_samples = waveform.shape[1]
    window_samples = int(window_sec * sample_rate)
    hop_samples = int(hop_sec * sample_rate)
    min_samples = int(min_duration_sec * sample_rate)

    if window_samples <= 0:
        raise ValueError("window_sec must be greater than 0.")
    if hop_samples <= 0:
        raise ValueError("hop_sec must be greater than 0.")

    segment_dir = Path(tempfile.mkdtemp(prefix="speechagent_segments_"))
    segments = []

    start_sample = 0
    index = 0
    while start_sample < total_samples:
        end_sample = min(start_sample + window_samples, total_samples)
        if end_sample - start_sample >= min_samples:
            segment_waveform = waveform[:, start_sample:end_sample]
            segment_path = segment_dir / f"segment_{index:06d}.wav"
            _save_audio(segment_path, segment_waveform, sample_rate)
            segments.append(
                AudioSegment(
                    start=start_sample / sample_rate,
                    end=end_sample / sample_rate,
                    path=str(segment_path),
                )
            )
            index += 1

        if end_sample == total_samples:
            break
        start_sample += hop_samples

    return segments


def split_audio_regions(
    audio_path: str,
    regions,
    window_sec: float = 3.0,
    hop_sec: float = 1.5,
    min_duration_sec: float = 1.0,
) -> List[AudioSegment]:
    """
    Split only selected time regions from an audio file.

    Each region must have start/end attributes or start/end dictionary keys.
    This is used after VAD so we avoid scoring silence.
    """
    waveform, sample_rate = load_audio(audio_path)
    total_samples = waveform.shape[1]
    window_samples = int(window_sec * sample_rate)
    hop_samples = int(hop_sec * sample_rate)
    min_samples = int(min_duration_sec * sample_rate)

    if window_samples <= 0:
        raise ValueError("window_sec must be greater than 0.")
    if hop_samples <= 0:
        raise ValueError("hop_sec must be greater than 0.")

    segment_dir = Path(tempfile.mkdtemp(prefix="speechagent_segments_"))
    segments = []
    index = 0

    for region in regions:
        region_start = region["start"] if isinstance(region, dict) else region.start
        region_end = region["end"] if isinstance(region, dict) else region.end

        start_sample = max(0, int(region_start * sample_rate))
        region_end_sample = min(total_samples, int(region_end * sample_rate))

        while start_sample < region_end_sample:
            end_sample = min(start_sample + window_samples, region_end_sample)
            if end_sample - start_sample >= min_samples:
                segment_waveform = waveform[:, start_sample:end_sample]
                segment_path = segment_dir / f"segment_{index:06d}.wav"
                _save_audio(segment_path, segment_waveform, sample_rate)
                segments.append(
                    AudioSegment(
                        start=start_sample / sample_rate,
                        end=end_sample / sample_rate,
                        path=str(segment_path),
                    )
                )
                index += 1

            if end_sample == region_end_sample:
                break
            start_sample += hop_samples

    return segments
