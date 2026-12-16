import logging
import os
from pathlib import Path

import torch

from .audio_utils import load_audio


os.environ.setdefault("MODELSCOPE_LOG_LEVEL", "40")
logging.getLogger("modelscope").setLevel(logging.ERROR)


class SpeakerEmbeddingModel:
    """
    Speaker embedding / verification model wrapper.

    This class is the single place where we connect open-source speaker models
    such as ERes2NetV2 or CAM++ to SpeechAgent.
    """

    def __init__(
        self,
        model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        model_path: str | None = None,
        backend: str = "speechbrain_ecapa",
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.model_path = model_path
        self.backend = backend
        self.device = device
        self.model = None

    def load(self):
        if self.model is not None:
            return self.model

        if self.backend == "campp_voxceleb":
            from funasr.models.campplus.model import CAMPPlus

            if not self.model_path:
                raise ValueError("A local model_path is required for CAM++.")
            source = Path(self.model_path).expanduser()
            if not source.is_absolute():
                source = Path(__file__).resolve().parents[3] / source
            self.model = CAMPPlus(feat_dim=80, embedding_size=512)
            weights = torch.load(source / "campplus_voxceleb.bin", map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights, strict=True)
            self.model.to(self.device).eval()
            return self.model

        if self.backend == "speechbrain_ecapa":
            try:
                from speechbrain.inference.speaker import EncoderClassifier
                from speechbrain.utils.fetching import LocalStrategy
            except ImportError:
                try:
                    from speechbrain.pretrained import EncoderClassifier
                    from speechbrain.utils.fetching import LocalStrategy
                except ImportError as exc:
                    raise ImportError(
                        "speechbrain is required to use the English ECAPA speaker model. "
                        "Install it with: pip install speechbrain"
                    ) from exc

            source = self.model_id
            savedir = None
            if self.model_path:
                local_path = Path(self.model_path).expanduser()
                if not local_path.exists():
                    project_root = Path(__file__).resolve().parents[3]
                    local_path = project_root / self.model_path
                if (local_path / "hyperparams.yaml").exists():
                    source = str(local_path)
                    savedir = str(local_path)
                else:
                    savedir = str(local_path)

            overrides = {}
            if source == savedir and savedir:
                overrides["pretrained_path"] = savedir
            local_strategy = (
                LocalStrategy.NO_LINK
                if source == savedir and savedir
                else LocalStrategy.COPY
            )

            self.model = EncoderClassifier.from_hparams(
                source=source,
                savedir=savedir,
                overrides=overrides,
                local_strategy=local_strategy,
                run_opts={"device": self.device},
            )
            return self.model

        try:
            from modelscope.pipelines import pipeline
            logging.getLogger("modelscope").setLevel(logging.ERROR)
        except ImportError as exc:
            raise ImportError(
                "modelscope is required to use the ERes2NetV2 speaker model. "
                "Install it with: pip install modelscope"
            ) from exc

        model_source = self.model_id
        if self.model_path:
            local_path = Path(self.model_path).expanduser()
            if not local_path.exists():
                project_root = Path(__file__).resolve().parents[3]
                local_path = project_root / self.model_path
            if local_path.exists():
                model_source = str(local_path)

        self.model = pipeline(
            task="speaker-verification",
            model=model_source,
        )
        return self.model

    def _score_with_speechbrain(self, reference_audio: str, candidate_audio: str) -> float:
        model = self.load()
        reference_waveform, sample_rate = load_audio(reference_audio, sample_rate=16000)
        candidate_waveform, _ = load_audio(candidate_audio, sample_rate=16000)

        with torch.no_grad():
            reference_embedding = model.encode_batch(reference_waveform)
            candidate_embedding = model.encode_batch(candidate_waveform)
            score = torch.nn.functional.cosine_similarity(
                reference_embedding.squeeze(1),
                candidate_embedding.squeeze(1),
            )
        return float(score.item())

    def score_files(self, reference_audio: str, candidate_audio: str) -> float:
        if self.backend == "campp_voxceleb":
            from torchaudio.compliance.kaldi import fbank

            model = self.load()
            embeddings = []
            with torch.inference_mode():
                for source in (reference_audio, candidate_audio):
                    waveform, sample_rate = load_audio(source, sample_rate=16000)
                    if waveform.shape[-1] < sample_rate * 0.1:
                        raise ValueError("CAM++ requires at least 0.1 seconds of audio.")
                    features = fbank(waveform, num_mel_bins=80, sample_frequency=sample_rate,
                                     dither=0.0)
                    features = features - features.mean(dim=0, keepdim=True)
                    embeddings.append(model(features.unsqueeze(0).to(self.device)))
                score = torch.nn.functional.cosine_similarity(embeddings[0], embeddings[1])
            return float(score.item())

        if self.backend == "speechbrain_ecapa":
            return self._score_with_speechbrain(reference_audio, candidate_audio)

        model = self.load()
        result = model([reference_audio, candidate_audio])

        if isinstance(result, dict) and "score" in result:
            return float(result["score"])

        raise ValueError(f"Unexpected speaker verification result: {result}")

    def extract_embedding(self, audio_path: str):
        """Return an L2-normalized 1D float32 speaker embedding tensor."""
        model = self.load()
        waveform, sample_rate = load_audio(audio_path, sample_rate=16000)
        if waveform.shape[-1] < int(sample_rate * 0.1):
            raise ValueError("Speaker embedding extraction requires at least 0.1 seconds of audio.")

        with torch.inference_mode():
            if self.backend == "campp_voxceleb":
                from torchaudio.compliance.kaldi import fbank

                features = fbank(waveform, num_mel_bins=80, sample_frequency=sample_rate, dither=0.0)
                features = features - features.mean(dim=0, keepdim=True)
                emb = model(features.unsqueeze(0).to(self.device)).squeeze(0).float().cpu()
            elif self.backend == "speechbrain_ecapa":
                emb = model.encode_batch(waveform).reshape(-1).float().cpu()
            else:
                raise ValueError(f"extract_embedding is not supported for backend: {self.backend}")
        return torch.nn.functional.normalize(emb, p=2, dim=0)
