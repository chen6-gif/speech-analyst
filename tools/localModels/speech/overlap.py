"""Single-channel neural overlapped-speech detection with local pyannote weights."""

from pathlib import Path

import numpy as np
import torch


class NeuralOverlapDetector:
    def __init__(self, model_path, device="cuda", batch_size=32, threshold=0.5,
                 min_overlap_sec=0.0, merge_gap_sec=0.0):
        if not model_path:
            raise ValueError("model_path is required for neural overlap detection")
        self.model_path = Path(model_path)
        self.device = device
        self.batch_size = batch_size
        self.threshold = threshold
        self.min_overlap_sec = min_overlap_sec
        self.merge_gap_sec = merge_gap_sec
        self.inference = None

    def load(self):
        if self.inference is not None:
            return self.inference
        from pyannote.audio import Inference, Model
        from pyannote.audio.core.task import Problem, Resolution, Specifications

        checkpoint = self.model_path
        if checkpoint.is_dir():
            checkpoint = checkpoint / "pytorch_model.bin"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Overlap checkpoint not found: {checkpoint}")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for the configured overlap backend")
        # Keep weights-only loading enabled; allow only pyannote's metadata types.
        with torch.serialization.safe_globals(
                [torch.torch_version.TorchVersion, Problem, Resolution, Specifications]):
            model = Model.from_pretrained(str(checkpoint), map_location="cpu", strict=True)
        self.inference = Inference(
            model,
            device=torch.device(self.device),
            batch_size=self.batch_size,
            pre_aggregation_hook=lambda scores: np.partition(
                scores, -2, axis=-1)[:, :, -2, np.newaxis],
        )
        return self.inference

    def detect(self, audio_path):
        inference = self.load()
        raw = inference({"audio": str(audio_path), "uri": Path(audio_path).stem})
        scores = np.asarray(raw.data).reshape(-1)
        if not scores.size or not np.all(np.isfinite(scores)):
            raise ValueError("Neural overlap detector returned invalid frame scores")
        active_segments = [(raw.sliding_window[index], float(score))
                           for index, score in enumerate(scores) if score >= self.threshold]
        regions = []
        current = None
        for segment, score in active_segments:
            if current is None:
                current = {"start": float(segment.start), "end": float(segment.end),
                           "max_score": score}
            elif segment.start <= current["end"] + self.merge_gap_sec:
                current["end"] = float(segment.end)
                current["max_score"] = max(current["max_score"], score)
            else:
                self._append(regions, current)
                current = {"start": float(segment.start), "end": float(segment.end),
                           "max_score": score}
        if current is not None:
            self._append(regions, current)
        return {
            "overlap_regions": regions,
            "num_frames": int(scores.size),
            "score_min": float(scores.min()),
            "score_max": float(scores.max()),
            "threshold": float(self.threshold),
            "input_mode": "single_mixed_channel",
        }

    def _append(self, regions, region):
        duration = region["end"] - region["start"]
        if duration >= self.min_overlap_sec:
            regions.append({**region, "duration": duration})
