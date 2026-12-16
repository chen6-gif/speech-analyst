"""Offline inference for the published SpeechBrain IEMOCAP checkpoints."""

from types import SimpleNamespace
import json

import torch
import torch.nn.functional as F


class LocalIemocapClassifier:
    def __init__(self, directory, device="cpu"):
        # Import Transformers first to avoid SpeechBrain lazy-import recursion.
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        from speechbrain.dataio.encoder import CategoricalEncoder
        from speechbrain.nnet.pooling import StatisticsPooling
        from speechbrain.nnet.linear import Linear

        for name in ("config.json", "preprocessor_config.json", "wav2vec2.ckpt",
                     "model.ckpt", "label_encoder.txt"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing emotion model asset: {directory / name}")
        self.device = torch.device(device)
        config = Wav2Vec2Config.from_pretrained(str(directory), local_files_only=True)
        config.apply_spec_augment = False
        self.encoder = Wav2Vec2Model(config)
        state = torch.load(directory / "wav2vec2.ckpt", map_location="cpu", weights_only=True)
        if not all(key.startswith("model.") for key in state):
            raise ValueError("Unexpected IEMOCAP encoder checkpoint keys.")
        self.encoder.load_state_dict({key[6:]: value for key, value in state.items()}, strict=True)
        self.pool = StatisticsPooling(return_std=False)
        self.head = Linear(input_size=config.hidden_size, n_neurons=4, bias=False)
        torch.nn.ModuleList([self.head]).load_state_dict(
            torch.load(directory / "model.ckpt", map_location="cpu", weights_only=True),
            strict=True,
        )
        labels = CategoricalEncoder()
        labels.load(str(directory / "label_encoder.txt"))
        labels.expect_len(4)
        self.hparams = SimpleNamespace(label_encoder=labels)
        self.normalize = json.loads((directory / "preprocessor_config.json").read_text())["do_normalize"]
        for module in (self.encoder, self.pool, self.head):
            module.to(self.device).eval()

    @torch.inference_mode()
    def classify_file(self, path):
        import soundfile as sf
        from scipy.signal import resample_poly
        from math import gcd

        signal, rate = sf.read(str(path), dtype="float32", always_2d=True)
        signal = signal.mean(axis=1)
        if rate != 16000:
            divisor = gcd(rate, 16000)
            signal = resample_poly(signal, 16000 // divisor, rate // divisor)
        if len(signal) < 400:
            raise ValueError("Emotion analysis requires at least 25 ms of audio.")
        wav = torch.as_tensor(signal, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.normalize:
            wav = F.layer_norm(wav, wav.shape[1:])
        features = self.encoder(wav).last_hidden_state
        features = F.layer_norm(features, features.shape[1:])
        pooled = self.pool(features, torch.ones(1, device=self.device)).flatten(1)
        probabilities = self.head(pooled).softmax(dim=-1)
        score, index = probabilities.max(dim=-1)
        return probabilities, score, index, self.hparams.label_encoder.decode_torch(index)
