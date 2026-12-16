import logging
import math
import os
from pathlib import Path

import torch

from .audio_utils import load_audio


os.environ.setdefault("MODELSCOPE_LOG_LEVEL", "40")
logging.getLogger("modelscope").setLevel(logging.ERROR)


class SpeechEmotionModel:
    """Speech emotion recognition wrapper for SpeechAgent."""

    def __init__(
        self,
        model_id: str = "speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
        model_path: str | None = None,
        backend: str = "speechbrain_iemocap",
        device: str = "cpu",
        allow_lightweight_mode: bool = False,
        adapter_path: str | None = None,
    ):
        self.model_id = model_id
        self.model_path = model_path
        self.backend = backend
        self.device = device
        self.allow_lightweight_mode = allow_lightweight_mode
        self.adapter_path = adapter_path
        self.model = None
        self.checkpoint_audit = None

    def _resolve_model_source(self) -> tuple[str, str | None]:
        source = self.model_id
        savedir = None

        if self.model_path:
            local_path = Path(self.model_path).expanduser()
            if not local_path.exists():
                project_root = Path(__file__).resolve().parents[3]
                local_path = project_root / self.model_path

            if local_path.exists():
                savedir = str(local_path)
                if ((local_path / "hyperparams.yaml").exists()
                        or (local_path / "custom_interface.py").exists()
                        or (local_path / "wav2vec2.ckpt").exists()):
                    source = str(local_path)
            else:
                savedir = str(local_path)

        return source, savedir

    def load(self):
        if self.model is not None:
            return self.model

        if self.backend == "emotion2vec_plus_large":
            from funasr import AutoModel

            source, _ = self._resolve_model_source()
            if self.model_path:
                source = str(Path(__file__).resolve().parents[3] / self.model_path)
                if not (Path(source) / "model.pt").is_file():
                    raise FileNotFoundError(f"Local emotion2vec weights are missing: {source}")
            loaded = AutoModel(model=source, device=self.device, disable_update=True,
                               disable_pbar=True, trust_remote_code=False, ignore_init_mismatch=False)
            state = torch.load(Path(source) / "model.pt", map_location="cpu", weights_only=True, mmap=True)
            for key in ("state_dict", "model_state_dict", "model"):
                if key in state:
                    state = state[key]
            state = {k.removeprefix("d2v_model."): value for k, value in state.items()}
            expected = loaded.model.state_dict()
            missing = [key for key in expected if key not in state]
            # The released classifier omits its pretraining-only reconstruction decoder.
            required_missing = [key for key in missing if not key.startswith("modality_encoders.AUDIO.decoder.")]
            mismatched = [key for key in expected if key in state and expected[key].shape != state[key].shape]
            if required_missing or mismatched:
                raise ValueError(f"Incomplete emotion inference weights: missing={required_missing}, shape={mismatched}")
            self.checkpoint_audit = {"inference_weights_complete": True, "unused_pretraining_decoder_keys": missing}
            self.model = loaded
            return self.model

        if self.backend == "speechbrain_iemocap_cremad_adapter":
            from .adapted_emotion import LocalAdaptedEmotionClassifier

            source, _ = self._resolve_model_source()
            adapter_path = Path(self.adapter_path).expanduser() if self.adapter_path else None
            if adapter_path is not None and not adapter_path.is_absolute():
                adapter_path = Path(__file__).resolve().parents[3] / adapter_path
            if adapter_path is None:
                raise ValueError("adapter_path is required for the CREMA-D adapted emotion backend.")
            self.model = LocalAdaptedEmotionClassifier(Path(source), adapter_path, self.device)
            return self.model

        if self.backend != "speechbrain_iemocap":
            raise ValueError(f"Unsupported emotion backend: {self.backend}")

        from .iemocap import LocalIemocapClassifier

        source, _ = self._resolve_model_source()
        self.model = LocalIemocapClassifier(Path(source), self.device)
        return self.model

    def classify_file(self, audio_path: str) -> dict:
        path = Path(audio_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if self.backend == "emotion2vec_plus_large":
            output = self.load().generate(input=str(path), granularity="utterance", extract_embedding=False)
            if not isinstance(output, list) or len(output) != 1:
                raise ValueError("Expected exactly one emotion2vec utterance result.")
            return self._format_emotion2vec(output[0])

        if self.allow_lightweight_mode and self.model_path and not self._has_local_model_files():
            return self._classify_with_acoustic_features(path)

        try:
            return self._classify_with_speechbrain(path)
        except Exception:
            if not self.allow_lightweight_mode:
                raise
            return self._classify_with_acoustic_features(path)

    def _format_emotion2vec(self, output: dict) -> dict:
        labels, scores = output.get("labels", []), output.get("scores", [])
        if not labels or len(labels) != len(scores):
            raise ValueError("Emotion2vec labels and scores must be nonempty and aligned.")
        names = [str(label).rsplit("/", 1)[-1].strip().lower() for label in labels]
        names = ["unknown" if name == "<unk>" else name for name in names]
        if len(set(names)) != len(names):
            raise ValueError("Emotion2vec returned duplicate labels.")
        values = [float(score) for score in scores]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("Emotion2vec returned invalid class scores.")
        if not math.isclose(sum(values), 1.0, abs_tol=1e-3):
            raise ValueError("Emotion2vec class scores do not sum to one.")
        index = max(range(len(values)), key=values.__getitem__)
        return {"emotion": names[index], "confidence": round(values[index], 6),
                "class_index": index, "probabilities": {n: round(v, 6) for n, v in zip(names, values)},
                "backend_used": self.backend, "model_type": "pretrained_neural_classifier",
                "device": self.device}

    def _has_local_model_files(self) -> bool:
        local_path = Path(self.model_path).expanduser()
        if not local_path.exists():
            project_root = Path(__file__).resolve().parents[3]
            local_path = project_root / self.model_path
        return (local_path / "custom_interface.py").exists() or (local_path / "hyperparams.yaml").exists()

    def _classify_with_speechbrain(self, path: Path) -> dict:
        model = self.load()
        with torch.no_grad():
            out_prob, score, index, text_lab = model.classify_file(str(path))

        probabilities = out_prob.squeeze().detach().cpu().tolist()
        if not isinstance(probabilities, list):
            probabilities = [float(probabilities)]

        labels = getattr(model.hparams, "label_encoder", None)
        label_names = None
        if labels is not None and hasattr(labels, "ind2lab"):
            label_names = [labels.ind2lab[i] for i in range(len(probabilities))]

        top_label = text_lab[0] if isinstance(text_lab, list) else str(text_lab)
        confidence = float(score.detach().cpu().item()) if hasattr(score, "detach") else float(score)
        class_index = int(index.detach().cpu().item()) if hasattr(index, "detach") else int(index)

        if label_names:
            distribution = {
                label: round(float(probabilities[i]), 6)
                for i, label in enumerate(label_names)
            }
        else:
            distribution = {
                f"class_{i}": round(float(probability), 6)
                for i, probability in enumerate(probabilities)
            }

        return {
            "emotion": top_label,
            "confidence": round(confidence, 6),
            "class_index": class_index,
            "probabilities": distribution,
            "backend_used": self.backend,
        }

    def _classify_with_acoustic_features(self, path: Path) -> dict:
        waveform, sample_rate = load_audio(str(path), sample_rate=16000)
        signal = waveform.mean(dim=0).detach().cpu().numpy()
        duration = len(signal) / sample_rate if sample_rate else 0.0
        if len(signal) == 0:
            raise ValueError("Audio is empty.")

        import numpy as np

        rms = float(np.sqrt(np.mean(np.square(signal))))
        abs_signal = np.abs(signal)
        peak = float(np.max(abs_signal))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(signal)))))

        spectrum = np.abs(np.fft.rfft(signal))
        freqs = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)
        spectral_centroid = float(np.sum(freqs * spectrum) / max(np.sum(spectrum), 1e-8))

        voiced = signal[abs_signal > max(0.02, rms * 0.7)]
        activity_ratio = float(len(voiced) / len(signal))

        energy_score = min(rms / 0.12, 1.0)
        brightness_score = min(spectral_centroid / 2600.0, 1.0)
        roughness_score = min(zcr / 0.18, 1.0)
        activity_score = min(activity_ratio / 0.55, 1.0)

        active_score = 0.45 * energy_score + 0.25 * brightness_score + 0.30 * activity_score
        tense_score = 0.45 * energy_score + 0.35 * roughness_score + 0.20 * brightness_score
        calm_score = 0.50 * (1.0 - energy_score) + 0.30 * (1.0 - roughness_score) + 0.20 * (1.0 - activity_score)
        neutral_score = 1.0 - abs(active_score - 0.45) - abs(tense_score - 0.45) * 0.5

        scores = {
            "neutral": max(0.0, neutral_score),
            "happy_or_active": max(0.0, active_score),
            "angry_or_tense": max(0.0, tense_score),
            "sad_or_calm": max(0.0, calm_score),
        }
        total = sum(scores.values()) or 1.0
        probabilities = {label: value / total for label, value in scores.items()}
        emotion = max(probabilities, key=probabilities.get)
        confidence = probabilities[emotion]

        return {
            "emotion": emotion,
            "confidence": round(float(confidence), 6),
            "class_index": list(probabilities.keys()).index(emotion),
            "probabilities": {
                label: round(float(value), 6)
                for label, value in probabilities.items()
            },
            "backend_used": "lightweight_acoustic_features",
            "model_type": "rule_based_acoustic_features",
            "acoustic_features": {
                "duration": round(duration, 3),
                "rms": round(rms, 6),
                "peak": round(peak, 6),
                "zero_crossing_rate": round(zcr, 6),
                "spectral_centroid": round(spectral_centroid, 3),
                "activity_ratio": round(activity_ratio, 6),
            },
            "note": (
                "Lightweight acoustic-feature emotion analysis. Interpret the label "
                "as a coarse affect descriptor rather than a clinical assessment."
            ),
        }
