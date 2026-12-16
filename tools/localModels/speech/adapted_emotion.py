"""Inference wrapper for the actor-disjointly evaluated CREMA-D linear head."""

from types import SimpleNamespace

import numpy as np
import torch

from .iemocap import LocalIemocapClassifier


class _LabelEncoder:
    def __init__(self, labels):
        self.ind2lab = dict(enumerate(labels))

    def decode_torch(self, indices):
        return [self.ind2lab[int(index)] for index in indices.reshape(-1).tolist()]


class LocalAdaptedEmotionClassifier:
    LABELS = ("neu", "ang", "hap", "sad")

    def __init__(self, model_directory, adapter_path, device="cpu"):
        adapter_path = adapter_path.expanduser().resolve()
        if not adapter_path.is_file():
            raise FileNotFoundError(f"Missing emotion adapter: {adapter_path}")

        self.base = LocalIemocapClassifier(model_directory, device)
        with np.load(adapter_path, allow_pickle=False) as adapter:
            self.mean = adapter["mean"].astype(np.float32)
            self.scale = adapter["scale"].astype(np.float32)
            self.coefficients = adapter["coefficients"].astype(np.float32)
            self.intercept = adapter["intercept"].astype(np.float32)
            classes = adapter["classes"].astype(int).tolist()

        if classes != [0, 1, 2, 3]:
            raise ValueError(f"Unexpected adapted emotion class order: {classes}")
        if self.mean.shape != (768,) or self.scale.shape != (768,):
            raise ValueError("Emotion adapter feature dimensions do not match wav2vec2.")
        if self.coefficients.shape != (4, 768) or self.intercept.shape != (4,):
            raise ValueError("Emotion adapter classifier dimensions are invalid.")
        if not all(np.isfinite(array).all() for array in
                   (self.mean, self.scale, self.coefficients, self.intercept)):
            raise ValueError("Emotion adapter contains non-finite parameters.")
        if np.any(self.scale <= 0):
            raise ValueError("Emotion adapter contains invalid feature scales.")

        self.device = self.base.device
        self.hparams = SimpleNamespace(label_encoder=_LabelEncoder(self.LABELS))
        self._captured_features = []
        self._hook = self.base.head.register_forward_pre_hook(
            lambda _module, inputs: self._captured_features.append(
                inputs[0].detach().cpu().numpy().reshape(-1).copy()
            )
        )

    def classify_file(self, path):
        self._captured_features.clear()
        self.base.classify_file(path)
        if len(self._captured_features) != 1:
            raise RuntimeError("Expected exactly one pooled wav2vec2 feature vector.")

        features = self._captured_features[0]
        normalized = (features - self.mean) / self.scale
        logits = self.coefficients @ normalized + self.intercept
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        output = torch.as_tensor(probabilities, dtype=torch.float32, device=self.device).unsqueeze(0)
        score, index = output.max(dim=-1)
        label = self.hparams.label_encoder.decode_torch(index)
        return output, score, index, label
