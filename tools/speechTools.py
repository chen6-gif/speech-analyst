import json
from datetime import datetime
from pathlib import Path

from .localModels.speech import (
    FasterWhisperASR,
    NeuralOverlapDetector,
    SileroVAD,
    SpeechEmotionModel,
    SpeakerEmbeddingModel,
    WindowsSapiTTS,
    crop_audio,
    load_audio,
    save_audio_segment,
    split_audio_regions,
)
from .register import function_register


def _not_configured_response(module: str, backend: str, guidance: str, **payload):
    return {
        "status": "not_configured",
        "module": module,
        "backend": backend,
        "guidance": guidance,
        **payload,
    }


@function_register.register(
    description=(
        "Inspect audio metadata and basic signal quality before running a speech workflow. "
        "This tool does not load a speech model."
    ),
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the audio file.",
        }
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Audio duration, format, channels, level measurements, and compatibility flags.",
    },
)
def inspectAudio(audio_path: str, config: dict = None):
    """Return lightweight audio metadata without altering the source file."""
    try:
        import numpy as np
        import soundfile as sf
    except ImportError as exc:
        raise ImportError("inspectAudio requires numpy and soundfile.") from exc

    path = Path(audio_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    info = sf.info(str(path))
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0
    duration = float(info.frames / info.samplerate) if info.samplerate else 0.0
    expected = (config or {}).get("audio", {})
    expected_sample_rate = expected.get("sample_rate", 16000)
    expected_mono = expected.get("mono", True)
    is_quiet = peak < 0.01 or rms < 0.002
    compatible = info.samplerate == expected_sample_rate and (
        not expected_mono or info.channels == 1
    )

    return {
        "status": "ok",
        "audio_path": str(path),
        "duration_sec": round(duration, 3),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "format": info.format,
        "subtype": info.subtype,
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "is_probably_silent": is_quiet,
        "expected_audio": {
            "sample_rate": expected_sample_rate,
            "mono": expected_mono,
        },
        "compatible_without_resampling": compatible,
        "public_summary": (
            f"Audio inspection: {duration:.2f} s, {info.samplerate} Hz, "
            f"{info.channels} channel(s), {'quiet' if is_quiet else 'non-silent'} signal."
        ),
    }


def _segment_rms(audio_path: str, start: float, end: float) -> float:
    waveform, sample_rate = load_audio(audio_path)
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(waveform.shape[1], int(end * sample_rate))
    if end_sample <= start_sample:
        return 0.0
    segment = waveform[:, start_sample:end_sample]
    return float((segment.pow(2).mean().sqrt()).item())


def _speech_overlap_ratio(window_start: float, window_end: float, speech_segments) -> float:
    window_duration = max(0.0, window_end - window_start)
    if window_duration == 0:
        return 0.0

    overlap = 0.0
    for segment in speech_segments:
        seg_start = segment["start"] if isinstance(segment, dict) else segment.start
        seg_end = segment["end"] if isinstance(segment, dict) else segment.end
        overlap += max(0.0, min(window_end, seg_end) - max(window_start, seg_start))
    return overlap / window_duration


def _candidate_reference_windows(speech_segments, target_duration: float, max_candidates: int):
    candidates = []
    for segment in speech_segments:
        seg_start = segment["start"] if isinstance(segment, dict) else segment.start
        seg_end = segment["end"] if isinstance(segment, dict) else segment.end
        duration = seg_end - seg_start
        if duration >= target_duration:
            candidates.append((seg_start, seg_start + target_duration))
        elif duration >= target_duration * 0.45:
            center = (seg_start + seg_end) / 2
            candidates.append((max(0.0, center - target_duration / 2), center + target_duration / 2))

    unique = []
    seen = set()
    for start, end in candidates:
        key = (round(start, 1), round(end, 1))
        if key not in seen:
            unique.append((start, end))
            seen.add(key)
    return unique[:max_candidates]


@function_register.register(
    description="Detect speech activity segments in an audio file using Silero VAD.",
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the audio file.",
        }
    ],
    returns={
        "type": "List[Dict[str, float]]",
        "description": "Detected speech segments with start and end timestamps in seconds.",
    },
)
def detectSpeechSegments(audio_path: str, config: dict = None):
    threshold = 0.5
    sample_rate = 16000
    if config:
        threshold = config.get("vad", {}).get("threshold", threshold)
        sample_rate = config.get("audio", {}).get("sample_rate", sample_rate)

    vad = SileroVAD(threshold=threshold)
    segments = vad.detect(audio_path, sample_rate=sample_rate)
    return [
        {
            "start": round(segment.start, 3),
            "end": round(segment.end, 3),
        }
        for segment in segments
    ]


@function_register.register(
    description="Compare two audio files and return a speaker similarity score.",
    parameters=[
        {
            "name": "reference_audio",
            "type": "string",
            "description": "Path to the reference speaker audio file.",
        },
        {
            "name": "candidate_audio",
            "type": "string",
            "description": "Path to the candidate audio file to compare.",
        },
    ],
    returns={
        "type": "Dict[str, float | bool]",
        "description": "Speaker similarity score and same-speaker decision.",
    },
)
def compareSpeakers(reference_audio: str, candidate_audio: str, config: dict = None):
    if not config:
        raise ValueError("Missing config for speaker model.")

    speaker_config = config.get("speaker_search", {})
    model_id = speaker_config.get("model_id")
    threshold = speaker_config.get("threshold", 0.45)
    if not model_id:
        raise ValueError("speaker_search.model_id is empty.")

    model = SpeakerEmbeddingModel(
        model_id=model_id,
        model_path=speaker_config.get("model_path"),
        backend=speaker_config.get("backend", "speechbrain_ecapa"),
        device=speaker_config.get("device", "cpu"),
    )
    score = model.score_files(reference_audio, candidate_audio)
    same_speaker = score >= threshold
    return {
        "score": round(score, 6),
        "threshold": threshold,
        "same_speaker": same_speaker,
        "score_type": ("cosine_similarity" if speaker_config.get("backend", "speechbrain_ecapa")
                       == "speechbrain_ecapa" else "uncalibrated_similarity"),
        "score_is_calibrated": False,
        "public_summary": (
            f"Speaker verification: {'passed' if same_speaker else 'did not pass'} "
            f"the match threshold (similarity {score:.3f}, threshold {threshold:.3f})."
        ),
    }




def _merge_time_regions(regions, merge_gap_sec: float):
    if not regions:
        return []

    regions = sorted(regions, key=lambda item: item["start"])
    merged = [regions[0].copy()]
    for item in regions[1:]:
        current = merged[-1]
        if item["start"] <= current["end"] + merge_gap_sec:
            current["end"] = max(current["end"], item["end"])
            current["active_speakers"] = sorted(
                set(current.get("active_speakers", [])) | set(item.get("active_speakers", []))
            )
            current["num_active_speakers"] = max(
                current.get("num_active_speakers", 0),
                item.get("num_active_speakers", 0),
            )
        else:
            merged.append(item.copy())
    return merged


def _regions_overlap(window_start: float, window_end: float, regions) -> bool:
    for region in regions:
        if min(window_end, region["end"]) > max(window_start, region["start"]):
            return True
    return False


def _detect_multitrack_overlap(
    speaker_audios,
    config: dict,
    min_active_speakers: int,
    min_overlap_sec: float,
    merge_gap_sec: float,
):
    vad_config = config.get("vad", {})
    audio_config = config.get("audio", {})
    vad = SileroVAD(
        threshold=vad_config.get("threshold", 0.5),
        model_path=vad_config.get("model_path"),
    )

    speaker_segments = []
    events = []
    for speaker_index, audio_path in enumerate(speaker_audios):
        segments = vad.detect(
            audio_path,
            sample_rate=audio_config.get("sample_rate", 16000),
        )
        converted = []
        for segment in segments:
            item = {
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
            }
            converted.append(item)
            events.append((segment.start, 1, speaker_index))
            events.append((segment.end, -1, speaker_index))
        speaker_segments.append(
            {
                "speaker_index": speaker_index,
                "audio_path": audio_path,
                "num_segments": len(converted),
                "segments": converted,
            }
        )

    events.sort(key=lambda item: (item[0], -item[1]))
    active = set()
    previous_time = None
    overlaps = []

    for time, event_type, speaker_index in events:
        if previous_time is not None and time > previous_time:
            duration = time - previous_time
            if len(active) >= min_active_speakers and duration >= min_overlap_sec:
                overlaps.append(
                    {
                        "start": round(previous_time, 3),
                        "end": round(time, 3),
                        "duration": round(duration, 3),
                        "num_active_speakers": len(active),
                        "active_speakers": sorted(active),
                    }
                )

        if event_type == 1:
            active.add(speaker_index)
        else:
            active.discard(speaker_index)
        previous_time = time

    merged = _merge_time_regions(overlaps, merge_gap_sec=merge_gap_sec)
    for item in merged:
        item["duration"] = round(item["end"] - item["start"], 3)

    return speaker_segments, merged

def _merge_matches(matches, merge_gap_sec: float):
    if not matches:
        return []

    matches = sorted(matches, key=lambda item: item["start"])
    merged = [matches[0].copy()]

    for item in matches[1:]:
        current = merged[-1]
        if item["start"] <= current["end"] + merge_gap_sec:
            current["end"] = max(current["end"], item["end"])
            current["score"] = max(current["score"], item["score"])
        else:
            merged.append(item.copy())

    return merged


@function_register.register(
    description="Find target speaker segments in a long audio file.",
    parameters=[
        {
            "name": "reference_audio",
            "type": "string",
            "description": "Path to the target speaker reference audio file.",
        },
        {
            "name": "search_audio",
            "type": "string",
            "description": "Path to the long audio file to search.",
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Matched target speaker segments with timestamps and scores.",
    },
)
def findTargetSpeaker(reference_audio: str, search_audio: str, config: dict = None):
    if not config:
        raise ValueError("Missing config for speaker search.")

    audio_config = config.get("audio", {})
    speaker_config = config.get("speaker_search", {})

    model_id = speaker_config.get("model_id")
    threshold = speaker_config.get("threshold", 0.45)
    merge_gap_sec = speaker_config.get("merge_gap_sec", 0.8)
    max_results = speaker_config.get("max_results", 100)

    if not model_id:
        raise ValueError("speaker_search.model_id is empty.")

    vad_config = config.get("vad", {})
    vad = SileroVAD(
        threshold=vad_config.get("threshold", 0.5),
        model_path=vad_config.get("model_path"),
    )
    speech_regions = vad.detect(
        search_audio,
        sample_rate=audio_config.get("sample_rate", 16000),
    )

    model = SpeakerEmbeddingModel(
        model_id=model_id,
        model_path=speaker_config.get("model_path"),
        backend=speaker_config.get("backend", "speechbrain_ecapa"),
        device=speaker_config.get("device", "cpu"),
    )
    segments = split_audio_regions(
        search_audio,
        regions=speech_regions,
        window_sec=audio_config.get("window_sec", 3.0),
        hop_sec=audio_config.get("hop_sec", 1.5),
        min_duration_sec=audio_config.get("min_segment_sec", 1.0),
    )

    matches = []
    for segment in segments:
        score = model.score_files(reference_audio, segment.path)
        if score >= threshold:
            matches.append({
                "start": round(segment.start, 3),
                "end": round(segment.end, 3),
                "score": round(score, 6),
            })

    merged = _merge_matches(matches, merge_gap_sec=merge_gap_sec)
    return {
        "reference_audio": reference_audio,
        "search_audio": search_audio,
        "threshold": threshold,
        "num_speech_regions": len(speech_regions),
        "num_segments_scanned": len(segments),
        "num_raw_matches": len(matches),
        "matches": merged[:max_results],
    }


@function_register.register(
    description="Transcribe an audio file or a selected time segment using faster-whisper ASR.",
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the audio file.",
        },
        {
            "name": "start",
            "type": "float",
            "description": "Optional segment start time in seconds.",
            "required": False,
        },
        {
            "name": "end",
            "type": "float",
            "description": "Optional segment end time in seconds.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Transcribed text and timestamped ASR segments.",
    },
)
def transcribeAudio(audio_path: str, start: float = None, end: float = None, config: dict = None):
    if not config:
        raise ValueError("Missing config for ASR model.")

    asr_config = config.get("asr", {})
    model_kwargs = {
        "model_id": asr_config.get("model_id", "distil-small.en"),
        "model_path": asr_config.get("model_path"),
        "device": asr_config.get("device", "auto"),
        "compute_type": asr_config.get("compute_type", "auto"),
        "language": asr_config.get("language", "en"),
        "beam_size": asr_config.get("beam_size", 5),
    }
    model = FasterWhisperASR(**model_kwargs)
    runtime = {
        "backend": "faster_whisper",
        "device": model_kwargs["device"],
        "compute_type": model_kwargs["compute_type"],
    }
    try:
        result = model.transcribe(audio_path, start=start, end=end)
    except Exception as exc:
        message = str(exc).lower()
        cuda_issue = any(token in message for token in ["cuda", "cublas", "cudnn", "float16"])
        if not cuda_issue or model_kwargs["device"] == "cpu":
            raise
        cpu_kwargs = model_kwargs.copy()
        cpu_kwargs["device"] = "cpu"
        cpu_kwargs["compute_type"] = "int8"
        model = FasterWhisperASR(**cpu_kwargs)
        result = model.transcribe(audio_path, start=start, end=end)
        runtime = {
            "backend": "faster_whisper",
            "device": "cpu",
            "compute_type": "int8",
            "mode": "portable_cpu_retry",
        }
    result["audio_path"] = audio_path
    result["runtime"] = runtime
    if start is not None and end is not None:
        result["requested_segment"] = {"start": start, "end": end}
    transcript = result.get("text", "").strip()
    result["public_summary"] = (
        f"ASR transcript: {transcript}" if transcript else "ASR did not detect a clear transcript."
    )
    return result


@function_register.register(
    description="Recognize the speaker's emotion from an audio file or selected time segment.",
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the audio file.",
        },
        {
            "name": "start",
            "type": "float",
            "description": "Optional segment start time in seconds.",
            "required": False,
        },
        {
            "name": "end",
            "type": "float",
            "description": "Optional segment end time in seconds.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Predicted emotion label, confidence, class probabilities, and analyzed segment metadata.",
    },
)
def recognizeSpeechEmotion(audio_path: str, start: float = None, end: float = None, config: dict = None):
    if not config:
        raise ValueError("Missing config for emotion recognition model.")

    if (start is None) != (end is None):
        raise ValueError("start and end must be provided together.")

    emotion_config = config.get("emotion", {})
    model = SpeechEmotionModel(
        model_id=emotion_config.get("model_id", "speechbrain/emotion-recognition-wav2vec2-IEMOCAP"),
        model_path=emotion_config.get("model_path"),
        backend=emotion_config.get("backend", "speechbrain_iemocap"),
        device=emotion_config.get("device", "cpu"),
        allow_lightweight_mode=emotion_config.get("allow_lightweight_mode", False),
        adapter_path=emotion_config.get("adapter_path"),
    )

    analyzed_audio = audio_path
    segment = None
    analysis_scope = {"kind": "whole_recording"}
    if start is not None and end is not None:
        if start < 0:
            raise ValueError("start must be non-negative.")
        if end <= start:
            raise ValueError("end must be greater than start.")
        cropped = crop_audio(audio_path, start=start, end=end)
        analyzed_audio = cropped.path
        segment = {
            "start": round(cropped.start, 3),
            "end": round(cropped.end, 3),
            "duration": round(cropped.end - cropped.start, 3),
        }
        analysis_scope = {"kind": "interval", "start": segment["start"], "end": segment["end"]}

    result = model.classify_file(analyzed_audio)
    effective_backend = result.get("backend_used") or emotion_config.get("backend", "speechbrain_iemocap")
    effective_model = (
        emotion_config.get("model_id", "speechbrain/emotion-recognition-wav2vec2-IEMOCAP")
        if effective_backend in {"speechbrain_iemocap", "speechbrain_iemocap_cremad_adapter", "emotion2vec_plus_large"}
        else "lightweight_acoustic_features"
    )
    result.update(
        {
            "audio_path": audio_path,
            "analyzed_audio": analyzed_audio,
            "segment": segment,
            "analysis_scope": analysis_scope,
            "model_id": effective_model,
            "backend": effective_backend,
            "score_type": "uncalibrated_model_score",
            "score_is_calibrated": False,
            "note": (
                "The confidence and probabilities fields are uncalibrated model "
                "outputs, not probabilities of correct recognition. A score near "
                "one does not establish the speaker's actual emotional state."
            ),
            "public_summary": (
                f"Emotion cue: {result.get('emotion')} "
                f"(uncalibrated model score {result.get('confidence')}). "
                "This score is not an accuracy estimate; the label is an auxiliary acoustic prediction."
            ),
        }
    )
    return result


@function_register.register(
    description="List locally available lightweight text-to-speech voices.",
    parameters=[],
    returns={
        "type": "Dict[str, any]",
        "description": "Installed Windows SAPI voices available for lightweight TTS.",
    },
)
def listTextToSpeechVoices(config: dict = None):
    tts_config = (config or {}).get("tts", {})
    tts = WindowsSapiTTS(
        voice=tts_config.get("voice"),
        rate=tts_config.get("rate", 0),
        volume=tts_config.get("volume", 100),
    )
    voices = tts.list_voices()
    return {
        "backend": "windows_sapi",
        "num_voices": len(voices),
        "voices": voices,
    }


@function_register.register(
    description="Synthesize text into a WAV audio file using a lightweight local TTS backend.",
    parameters=[
        {
            "name": "text",
            "type": "string",
            "description": "Text to synthesize.",
        },
        {
            "name": "output_path",
            "type": "string",
            "description": "Optional output WAV path.",
            "required": False,
        },
        {
            "name": "voice",
            "type": "string",
            "description": "Optional installed Windows voice name.",
            "required": False,
        },
        {
            "name": "rate",
            "type": "integer",
            "description": "Optional speaking rate from -10 to 10.",
            "required": False,
        },
        {
            "name": "volume",
            "type": "integer",
            "description": "Optional volume from 0 to 100.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Output WAV path and TTS synthesis metadata.",
    },
)
def synthesizeSpeech(
    text: str,
    output_path: str = None,
    voice: str = None,
    rate: int = None,
    volume: int = None,
    config: dict = None,
):
    from datetime import datetime
    from pathlib import Path

    tts_config = (config or {}).get("tts", {})
    output_path = output_path or str(
        Path("results") / "tts" / f"speechagent_tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    )
    tts = WindowsSapiTTS(
        voice=voice if voice is not None else tts_config.get("voice"),
        rate=rate if rate is not None else tts_config.get("rate", 0),
        volume=volume if volume is not None else tts_config.get("volume", 100),
    )
    result = tts.synthesize(text=text, output_path=output_path)
    result.update(
        {
            "text": text,
            "characters": len(text),
            "note": (
                "Lightweight local TTS backend for generating spoken summaries in "
                "local deployments."
            ),
            "public_summary": f"TTS output generated at {result.get('output_path')}.",
        }
    )
    return result


def _estimate_asr_confidence(asr_result):
    segments = asr_result.get("segments", [])
    if not segments:
        return {
            "label": "low",
            "avg_logprob": None,
            "max_no_speech_prob": None,
        }

    avg_logprob = sum(item.get("avg_logprob", -10.0) for item in segments) / len(segments)
    max_no_speech_prob = max(item.get("no_speech_prob", 1.0) for item in segments)

    if avg_logprob > -0.6 and max_no_speech_prob < 0.3:
        label = "high"
    elif avg_logprob > -1.0 and max_no_speech_prob < 0.6:
        label = "medium"
    else:
        label = "low"

    return {
        "label": label,
        "avg_logprob": round(avg_logprob, 6),
        "max_no_speech_prob": round(max_no_speech_prob, 6),
    }


@function_register.register(
    description=(
        "Run the main SpeechAgent pipeline: find a target speaker in a long audio "
        "file, transcribe each matched segment, and return structured results."
    ),
    parameters=[
        {
            "name": "reference_audio",
            "type": "string",
            "description": "Path to the target speaker reference audio file.",
        },
        {
            "name": "search_audio",
            "type": "string",
            "description": "Path to the long audio file to analyze.",
        },
        {
            "name": "speaker_audios",
            "type": "array",
            "description": "Optional list of individual speaker/headset tracks for overlap detection.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Target speaker timestamps, speaker scores, ASR text, overlap risk, and confidence labels.",
    },
)
def analyzeTargetSpeaker(reference_audio: str, search_audio: str, speaker_audios: list = None, config: dict = None):
    if not config:
        raise ValueError("Missing config for target speaker analysis.")

    speaker_result = findTargetSpeaker(reference_audio, search_audio, config=config)
    overlap_result = None
    overlap_regions = []
    if speaker_audios or config.get("overlap_detection", {}).get("backend") == "pyannote_segmentation_3_0":
        overlap_result = detectOverlapSegments(
            speaker_audios=speaker_audios,
            audio_path=None if speaker_audios else search_audio,
            config=config,
        )
        overlap_regions = overlap_result.get("overlap_regions", [])

    results = []

    for match in speaker_result.get("matches", []):
        asr_result = transcribeAudio(
            search_audio,
            start=match["start"],
            end=match["end"],
            config=config,
        )
        asr_confidence = _estimate_asr_confidence(asr_result)
        speaker_score = match.get("score", 0.0)

        overlap_risk = _regions_overlap(match["start"], match["end"], overlap_regions)

        if speaker_score >= speaker_result.get("threshold", 0.45) and asr_confidence["label"] != "low" and not overlap_risk:
            status = "ok"
        elif overlap_risk:
            status = "overlap_uncertain"
        else:
            status = "uncertain"

        results.append(
            {
                "start": match["start"],
                "end": match["end"],
                "speaker_score": speaker_score,
                "speaker_threshold": speaker_result.get("threshold"),
                "text": asr_result.get("text", ""),
                "asr_confidence": asr_confidence,
                "overlap_risk": overlap_risk,
                "status": status,
                "asr_segments": asr_result.get("segments", []),
            }
        )

    return {
        "reference_audio": reference_audio,
        "search_audio": search_audio,
        "pipeline": [
            "vad",
            "speaker_search",
            "asr",
            "confidence_estimation",
            "structured_output",
        ],
        "speaker_search_summary": {
            "threshold": speaker_result.get("threshold"),
            "num_speech_regions": speaker_result.get("num_speech_regions"),
            "num_segments_scanned": speaker_result.get("num_segments_scanned"),
            "num_raw_matches": speaker_result.get("num_raw_matches"),
            "num_merged_matches": len(speaker_result.get("matches", [])),
        },
        "overlap_summary": None if overlap_result is None else {
            "backend": overlap_result.get("backend"),
            "num_overlap_regions": overlap_result.get("num_overlap_regions"),
            "num_input_tracks": overlap_result.get("num_input_tracks"),
        },
        "num_results": len(results),
        "results": results,
    }

@function_register.register(
    description="Automatically select a clean reference speech segment from an individual speaker audio file.",
    parameters=[
        {
            "name": "speaker_audio",
            "type": "string",
            "description": "Path to an individual speaker/headset audio file.",
        },
        {
            "name": "output_path",
            "type": "string",
            "description": "Path where the selected reference wav should be saved.",
            "required": False,
        },
        {
            "name": "duration_sec",
            "type": "float",
            "description": "Target reference duration in seconds.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Selected reference audio path, timestamps, speech ratio, RMS, and ranked candidates.",
    },
)
def autoSelectReference(
    speaker_audio: str,
    output_path: str = None,
    duration_sec: float = 6.0,
    config: dict = None,
):
    if not config:
        raise ValueError("Missing config for reference selection.")

    vad_config = config.get("vad", {})
    audio_config = config.get("audio", {})
    vad = SileroVAD(
        threshold=vad_config.get("threshold", 0.5),
        model_path=vad_config.get("model_path"),
    )
    speech_segments = vad.detect(
        speaker_audio,
        sample_rate=audio_config.get("sample_rate", 16000),
    )
    if not speech_segments:
        raise ValueError("No speech detected in speaker_audio.")

    candidates = []
    for start, end in _candidate_reference_windows(
        speech_segments,
        target_duration=duration_sec,
        max_candidates=120,
    ):
        speech_ratio = _speech_overlap_ratio(start, end, speech_segments)
        rms = _segment_rms(speaker_audio, start, end)
        # Prefer speech-dense, audible, stable windows. RMS has a small weight to avoid picking silence.
        score = speech_ratio * 0.85 + min(rms / 0.08, 1.0) * 0.15
        candidates.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(end - start, 3),
                "speech_ratio": round(speech_ratio, 6),
                "rms": round(rms, 6),
                "selection_score": round(score, 6),
            }
        )

    if not candidates:
        raise ValueError("No usable reference candidates found in speaker_audio.")

    candidates = sorted(
        candidates,
        key=lambda item: (item["selection_score"], item["speech_ratio"], item["rms"]),
        reverse=True,
    )
    best = candidates[0]

    if output_path is None:
        from pathlib import Path
        source = Path(speaker_audio)
        output_path = str(source.with_name(f"{source.stem}.reference_{int(best['start'])}s.wav"))

    saved = save_audio_segment(
        speaker_audio,
        output_path=output_path,
        start=best["start"],
        end=best["end"],
    )

    return {
        "speaker_audio": speaker_audio,
        "reference_audio": saved.path,
        "start": round(saved.start, 3),
        "end": round(saved.end, 3),
        "duration": round(saved.end - saved.start, 3),
        "speech_ratio": best["speech_ratio"],
        "rms": best["rms"],
        "selection_score": best["selection_score"],
        "num_speech_segments": len(speech_segments),
        "top_candidates": candidates[:5],
    }

@function_register.register(
    description=(
        "Detect possible overlapped speech regions. With multi_track_vad, provide at least "
        "two synchronized individual speaker/headset tracks. With a single-channel neural "
        "backend, provide audio_path for one mixed recording instead; input modes are not interchangeable."
    ),
    parameters=[
        {
            "name": "speaker_audios",
            "type": "array",
            "description": "Individual speaker/headset tracks for multi_track_vad only.",
            "required": False,
        },
        {
            "name": "audio_path",
            "type": "string",
            "description": "Single mixed-channel recording for a neural overlap backend.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Detected overlap regions, backend, and explicit input-mode provenance.",
    },
)
def detectOverlapSegments(speaker_audios: list = None, audio_path: str = None, config: dict = None):
    if not config:
        raise ValueError("Missing config for overlap detection.")

    overlap_config = config.get("overlap_detection", {})
    backend = overlap_config.get("backend", "multi_track_vad")
    if backend == "pyannote_segmentation_3_0":
        if speaker_audios:
            raise ValueError(
                "The single-channel neural overlap backend requires audio_path, not speaker_audios."
            )
        if not audio_path:
            raise ValueError("audio_path is required for the single-channel neural overlap backend.")
        detector = NeuralOverlapDetector(
            model_path=overlap_config.get("model_path"),
            device=overlap_config.get("device", "cuda"),
            batch_size=overlap_config.get("batch_size", 32),
            threshold=overlap_config.get("threshold", 0.5),
            min_overlap_sec=overlap_config.get("min_overlap_sec", 0.0),
            merge_gap_sec=overlap_config.get("merge_gap_sec", 0.0),
        )
        result = detector.detect(audio_path)
        result.update({
            "backend": backend,
            "audio_path": audio_path,
            "min_overlap_sec": overlap_config.get("min_overlap_sec", 0.0),
            "merge_gap_sec": overlap_config.get("merge_gap_sec", 0.0),
            "num_overlap_regions": len(result["overlap_regions"]),
            "public_summary": (
                f"Single-channel neural overlap detection found {len(result['overlap_regions'])} region(s)."
            ),
        })
        return result

    if backend != "multi_track_vad":
        raise ValueError(
            f"Unsupported overlap backend: {backend}. "
            "Available backends: multi_track_vad, pyannote_segmentation_3_0."
        )
    if audio_path:
        raise ValueError("multi_track_vad requires speaker_audios, not a single mixed audio_path.")
    if not speaker_audios or len(speaker_audios) < 2:
        raise ValueError("speaker_audios must contain at least two audio files for multi_track_vad.")

    speaker_segments, overlaps = _detect_multitrack_overlap(
        speaker_audios=speaker_audios,
        config=config,
        min_active_speakers=overlap_config.get("min_active_speakers", 2),
        min_overlap_sec=overlap_config.get("min_overlap_sec", 0.3),
        merge_gap_sec=overlap_config.get("merge_gap_sec", 0.2),
    )

    return {
        "backend": backend,
        "input_mode": "multiple_synchronized_worn_tracks",
        "min_active_speakers": overlap_config.get("min_active_speakers", 2),
        "min_overlap_sec": overlap_config.get("min_overlap_sec", 0.3),
        "num_input_tracks": len(speaker_audios),
        "num_overlap_regions": len(overlaps),
        "public_summary": (
            f"Overlap detection found {len(overlaps)} region(s) where multiple speaker tracks were active."
        ),
        "overlap_regions": overlaps,
        "speaker_tracks": [
            {
                "speaker_index": item["speaker_index"],
                "audio_path": item["audio_path"],
                "num_segments": item["num_segments"],
            }
            for item in speaker_segments
        ],
    }


@function_register.register(
    description=(
        "Prepare a lightweight contextual inference packet for an overlapped or uncertain "
        "speech segment. It transcribes the target segment and nearby context, checks "
        "overlap evidence when speaker tracks are provided, and returns a conservative "
        "recovery suggestion without performing heavy speech separation."
    ),
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the mixed/long audio file.",
        },
        {
            "name": "start",
            "type": "float",
            "description": "Start time of the uncertain or overlapped segment in seconds.",
        },
        {
            "name": "end",
            "type": "float",
            "description": "End time of the uncertain or overlapped segment in seconds.",
        },
        {
            "name": "reference_audio",
            "type": "string",
            "description": "Optional target speaker reference audio for speaker evidence.",
            "required": False,
        },
        {
            "name": "speaker_audios",
            "type": "array",
            "description": "Optional individual speaker/headset tracks for overlap evidence.",
            "required": False,
        },
        {
            "name": "context_sec",
            "type": "float",
            "description": "Seconds of left/right context to transcribe around the target segment.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Overlap evidence, ASR context, speaker evidence, and conservative recovery guidance.",
    },
)
def inferOverlapSegment(
    audio_path: str,
    start: float,
    end: float,
    reference_audio: str = None,
    speaker_audios: list = None,
    context_sec: float = 6.0,
    config: dict = None,
):
    if not config:
        raise ValueError("Missing config for overlap inference.")
    if start < 0:
        raise ValueError("start must be non-negative.")
    if end <= start:
        raise ValueError("end must be greater than start.")

    waveform, sample_rate = load_audio(audio_path)
    audio_duration = waveform.shape[1] / sample_rate
    context_start = max(0.0, start - context_sec)
    context_end = min(audio_duration, end + context_sec)

    target_asr = transcribeAudio(audio_path, start=start, end=end, config=config)
    context_asr = transcribeAudio(audio_path, start=context_start, end=context_end, config=config)
    target_confidence = _estimate_asr_confidence(target_asr)
    context_confidence = _estimate_asr_confidence(context_asr)

    overlap_regions = []
    overlapping_regions = []
    if speaker_audios or config.get("overlap_detection", {}).get("backend") == "pyannote_segmentation_3_0":
        overlap_result = detectOverlapSegments(
            speaker_audios=speaker_audios,
            audio_path=None if speaker_audios else audio_path,
            config=config,
        )
        overlap_regions = overlap_result.get("overlap_regions", [])
        overlapping_regions = [
            region for region in overlap_regions
            if min(end, region["end"]) > max(start, region["start"])
        ]

    speaker_evidence = None
    if reference_audio:
        from pathlib import Path
        import tempfile

        segment_path = Path(tempfile.mkdtemp(prefix="speechagent_overlap_")) / "target_segment.wav"
        save_audio_segment(audio_path, str(segment_path), start=start, end=end)
        speaker_evidence = compareSpeakers(reference_audio, str(segment_path), config=config)

    overlap_risk = bool(overlapping_regions)
    exact_text = target_asr.get("text", "").strip()
    context_text = context_asr.get("text", "").strip()

    if not exact_text:
        recovery_status = "unrecovered"
        recovered_text = ""
        confidence = "low"
        guidance = (
            "No reliable transcript was detected for this region. Keep the segment "
            "flagged for review or analyze it with a stronger acoustic backend."
        )
    elif overlap_risk or target_confidence["label"] == "low":
        recovery_status = "contextual_tentative"
        recovered_text = exact_text
        confidence = "low" if target_confidence["label"] == "low" else "medium"
        guidance = (
            "Use the exact ASR text as the primary evidence. The agent may lightly clean "
            "punctuation or obvious repetitions using neighboring context while preserving "
            "the original meaning."
        )
    else:
        recovery_status = "not_required"
        recovered_text = exact_text
        confidence = target_confidence["label"]
        guidance = "No strong overlap risk was found for this segment; the ASR text can be used directly."

    return {
        "summary": {
            "status": recovery_status,
            "text": recovered_text,
            "confidence": confidence,
            "overlap_risk": overlap_risk,
            "interpretation": guidance,
        },
        "audio_path": audio_path,
        "segment": {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
        },
        "context_window": {
            "start": round(context_start, 3),
            "end": round(context_end, 3),
            "context_sec": context_sec,
        },
        "overlap_risk": overlap_risk,
        "overlap_regions": overlapping_regions,
        "speaker_evidence": speaker_evidence,
        "target_asr": {
            "text": exact_text,
            "confidence": target_confidence,
            "segments": target_asr.get("segments", []),
        },
        "context_asr": {
            "text": context_text,
            "confidence": context_confidence,
            "segments": context_asr.get("segments", []),
        },
        "recovery": {
            "status": recovery_status,
            "recovered_text": recovered_text,
            "confidence": confidence,
            "is_inferred": recovery_status == "contextual_tentative",
            "guidance": guidance,
        },
    }

@function_register.register(
    description=(
        "Route an uncertain speech segment to the next recovery action based on "
        "speaker score, ASR confidence, overlap risk, and optional overlap inference status."
    ),
    parameters=[
        {
            "name": "speaker_score",
            "type": "float",
            "description": "Speaker similarity score for the segment.",
        },
        {
            "name": "speaker_threshold",
            "type": "float",
            "description": "Speaker decision threshold used for the segment.",
        },
        {
            "name": "asr_confidence_label",
            "type": "string",
            "description": "ASR confidence label, e.g. high/medium/low.",
        },
        {
            "name": "overlap_risk",
            "type": "boolean",
            "description": "Whether the segment overlaps with simultaneous speech.",
        },
        {
            "name": "recovery_status",
            "type": "string",
            "description": "Optional recovery status from inferOverlapSegment.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Recommended next action for the uncertain segment.",
    },
)
def routeUncertainSegment(
    speaker_score: float,
    speaker_threshold: float,
    asr_confidence_label: str,
    overlap_risk: bool,
    recovery_status: str = None,
    config: dict = None,
):
    score_margin = speaker_score - speaker_threshold

    if not overlap_risk and asr_confidence_label == "high" and score_margin >= 0.05:
        route = "accept_raw_asr"
        priority = "low"
        reason = "Speaker score is safely above threshold and no overlap risk is present."
    elif overlap_risk and asr_confidence_label in {"high", "medium"}:
        route = "contextual_recovery"
        priority = "medium"
        reason = "Overlap risk is present, but ASR still provides usable evidence for conservative recovery."
    elif overlap_risk and asr_confidence_label == "low":
        route = "manual_review"
        priority = "high"
        reason = "Overlap risk and low ASR confidence make the segment too uncertain for automatic correction."
    elif score_margin < 0:
        route = "manual_review"
        priority = "high"
        reason = "Speaker score is below threshold, so speaker attribution is not reliable enough."
    else:
        route = "contextual_recovery"
        priority = "medium"
        reason = "The segment is uncertain and should be reviewed with contextual evidence first."

    if recovery_status == "unrecovered":
        route = "manual_review"
        priority = "high"
        reason = "The segment currently has insufficient reliable text evidence."

    return {
        "route": route,
        "priority": priority,
        "reason": reason,
        "public_summary": (
            f"Recommended route: {route}. Priority: {priority}. "
            f"Reason: {reason}"
        ),
        "inputs": {
            "speaker_score": round(speaker_score, 6),
            "speaker_threshold": round(speaker_threshold, 6),
            "score_margin": round(score_margin, 6),
            "asr_confidence_label": asr_confidence_label,
            "overlap_risk": overlap_risk,
            "recovery_status": recovery_status,
        },
    }


@function_register.register(
    description=(
        "Prepare structured evidence for conservative LLM-based contextual recovery "
        "of an uncertain speaker-attributed speech segment. This tool does not perform "
        "speech separation and must not invent missing speech. It packages raw ASR text, "
        "neighboring context, speaker evidence, ASR confidence, and overlap risk so the "
        "agent can decide whether to keep, lightly correct, or mark the segment for review."
    ),
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the mixed or long audio file that contains the uncertain segment.",
        },
        {
            "name": "start",
            "type": "float",
            "description": "Start time of the uncertain segment in seconds.",
        },
        {
            "name": "end",
            "type": "float",
            "description": "End time of the uncertain segment in seconds.",
        },
        {
            "name": "target_speaker",
            "type": "string",
            "description": "Target speaker ID or label, for example P05.",
        },
        {
            "name": "raw_asr",
            "type": "string",
            "description": "Raw ASR text for the uncertain segment.",
        },
        {
            "name": "left_context",
            "type": "string",
            "description": "Neighboring ASR text before the uncertain segment.",
            "required": False,
        },
        {
            "name": "right_context",
            "type": "string",
            "description": "Neighboring ASR text after the uncertain segment.",
            "required": False,
        },
        {
            "name": "speaker_score",
            "type": "float",
            "description": "Speaker similarity score for the segment.",
        },
        {
            "name": "speaker_threshold",
            "type": "float",
            "description": "Speaker decision threshold used by the current configuration.",
        },
        {
            "name": "asr_confidence_label",
            "type": "string",
            "description": "ASR confidence label: high, medium, or low.",
        },
        {
            "name": "overlap_risk",
            "type": "boolean",
            "description": "Whether this segment is likely affected by overlapped speech.",
        },
        {
            "name": "recovery_mode",
            "type": "string",
            "description": "Recovery mode: conservative, moderate, or evidence.",
            "required": False,
        },
        {
            "name": "alternative_asr",
            "type": "string",
            "description": "Optional ASR output from an additional audio track covering the same interval.",
            "required": False,
        },
        {
            "name": "alternative_audio_path",
            "type": "string",
            "description": "Source audio path for the alternative ASR output.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": (
            "Structured recovery packet containing evidence, risk level, allowed edit policy, "
            "and the required output schema for conservative contextual recovery."
        ),
    },
)
def contextualSpeechRecovery(
    audio_path: str,
    start: float,
    end: float,
    target_speaker: str,
    raw_asr: str,
    left_context: str = "",
    right_context: str = "",
    speaker_score: float = 0.0,
    speaker_threshold: float = 0.2,
    asr_confidence_label: str = "medium",
    overlap_risk: bool = False,
    recovery_mode: str = "conservative",
    config: dict = None,
    alternative_asr: str = "",
    alternative_audio_path: str = "",
):
    if start < 0:
        raise ValueError("start must be non-negative.")
    if end <= start:
        raise ValueError("end must be greater than start.")

    raw_asr = (raw_asr or "").strip()
    left_context = (left_context or "").strip()
    right_context = (right_context or "").strip()
    alternative_asr = (alternative_asr or "").strip()
    alternative_audio_path = (alternative_audio_path or "").strip()
    has_alternative = bool(alternative_asr and alternative_audio_path)
    speaker_margin = speaker_score - speaker_threshold
    confidence = asr_confidence_label.lower().strip()
    requested_mode = (recovery_mode or "conservative").lower().strip()
    if requested_mode not in {"conservative", "moderate", "evidence"}:
        raise ValueError("recovery_mode must be 'conservative', 'moderate', or 'evidence'.")

    risk_flags = []
    if overlap_risk:
        risk_flags.append("overlap_risk")
    if confidence in {"low", "medium"}:
        risk_flags.append(f"asr_confidence_{confidence}")
    if abs(speaker_margin) <= 0.05:
        risk_flags.append("speaker_score_near_threshold")
    if speaker_margin < 0:
        risk_flags.append("speaker_score_below_threshold")
    if not raw_asr:
        risk_flags.append("empty_raw_asr")
    if requested_mode == "evidence" and not has_alternative:
        risk_flags.append("missing_alternative_audio_evidence")
    if has_alternative:
        risk_flags.append("alternative_alignment_and_speaker_not_verified")

    if not raw_asr:
        recommended_action = "manual_review"
        policy_mode = "do_not_infer"
    elif requested_mode == "evidence" and not has_alternative:
        recommended_action = "manual_review"
        policy_mode = "missing_alternative_audio_evidence"
    elif requested_mode == "evidence":
        recommended_action = "compare_audio_evidence"
        policy_mode = "alternative_audio_supported_edits"
    elif requested_mode == "conservative" and speaker_margin < 0 and overlap_risk:
        recommended_action = "manual_review"
        policy_mode = "speaker_attribution_uncertain"
    elif requested_mode == "moderate" and speaker_margin < -0.08 and overlap_risk:
        recommended_action = "manual_review"
        policy_mode = "speaker_attribution_uncertain"
    elif overlap_risk or confidence in {"low", "medium"} or abs(speaker_margin) <= 0.05:
        recommended_action = f"{requested_mode}_contextual_recovery"
        if requested_mode == "moderate":
            policy_mode = "moderate_evidence_supported_edits"
        else:
            policy_mode = "minor_evidence_supported_edits_only"
    else:
        recommended_action = "accept_or_minor_cleanup"
        policy_mode = "minimal_cleanup_only"

    allow_moderate_edits = requested_mode == "moderate" and policy_mode == "moderate_evidence_supported_edits"
    allow_evidence_edits = policy_mode == "alternative_audio_supported_edits"
    allow_fluency_cleanup = requested_mode == "conservative"

    return {
        "task": f"{requested_mode}_contextual_recovery",
        "public_summary": {
            "recommended_action": recommended_action,
            "risk_flags": risk_flags,
            "raw_asr": raw_asr,
            "suggested_output": raw_asr,
            "confidence": "low" if not raw_asr or speaker_margin < 0 else confidence,
            "interpretation": (
                "Use the raw ASR as primary evidence and apply only evidence-supported "
                "minor corrections. Keep uncertainty visible when overlap or speaker "
                "attribution is weak."
            ),
        },
        "audio_path": audio_path,
        "segment": {
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
        },
        "target_speaker": target_speaker,
        "evidence": {
            "raw_asr": raw_asr,
            "alternative_asr": alternative_asr if has_alternative else None,
            "alternative_audio_path": alternative_audio_path if has_alternative else None,
            "alternative_source_note": (
                "Caller-provided track and time alignment; target identity and alignment "
                "are not verified by this tool."
                if has_alternative else None
            ),
            "left_context": left_context,
            "right_context": right_context,
            "speaker_score": round(speaker_score, 6),
            "speaker_threshold": round(speaker_threshold, 6),
            "speaker_margin": round(speaker_margin, 6),
            "asr_confidence_label": confidence,
            "overlap_risk": overlap_risk,
            "risk_flags": risk_flags,
        },
        "recovery_guidance": {
            "requested_mode": requested_mode,
            "recommended_action": recommended_action,
            "recovery_mode": policy_mode,
            "allow_punctuation_cleanup": True,
            "allow_filler_cleanup": allow_fluency_cleanup,
            "allow_repeated_word_cleanup": allow_fluency_cleanup,
            "allow_minor_function_word_recovery": False,
            "allow_obvious_substitution_correction": allow_moderate_edits or allow_evidence_edits,
            "allow_short_gap_recovery_from_context": False,
            "allow_word_insertions_or_deletions": allow_evidence_edits,
            "allow_speaker_attribution_reasoning": True,
            "allow_semantic_expansion": False,
            "allow_new_facts": False,
            "prefer_correction_when_evidence_is_clear": allow_moderate_edits or allow_evidence_edits,
            "if_raw_asr_empty": "do_not_infer; mark manual_review",
            "if_evidence_conflicts": "keep raw_asr and mark manual_review",
        },
        "output_contract": {
            "raw_asr": "string",
            "recovered_text": "string",
            "changed": "boolean",
            "confidence": "high|medium|low",
            "speaker_attribution": "target|non_target|uncertain",
            "edit_type": "none|punctuation|minor_cleanup|obvious_substitution|contextual_recovery|manual_review",
            "needs_manual_review": "boolean",
            "reason": "short evidence-based explanation",
        },
        "safety_rules": [
            "Do not perform or claim acoustic speech separation.",
            "Do not invent words when raw_asr is empty.",
            "Do not add new semantic content unsupported by raw_asr or context.",
            "Do not copy neighboring context into recovered_text unless it directly resolves the target segment.",
            "Do not make grammar-only or fluency-only edits for articles, fillers, or repetitions.",
            "In moderate mode, only make small one-for-one lexical substitutions; do not insert or delete words.",
            "In evidence mode, allow word insertions, deletions, or substitutions only when the alternative ASR supports them; its source alignment and speaker identity require verification.",
            "Alternative ASR may itself be wrong. Mark disputed or unsupported content for manual review rather than inventing words.",
            "Preserve spoken disfluencies unless there is direct evidence that they are ASR artifacts.",
            "Preserve uncertainty when speaker attribution or content is ambiguous.",
        ],
    }


@function_register.register(
    description=(
        "Reserve a speaker-diarization interface for identifying all speakers and their "
        "time spans in a mixed recording. The current public prototype does not ship a "
        "diarization backend."
    ),
    parameters=[
        {
            "name": "audio_path",
            "type": "string",
            "description": "Path to the mixed audio file.",
        },
        {
            "name": "num_speakers",
            "type": "integer",
            "description": "Optional expected number of speakers.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Reserved diarization result schema or not_configured status.",
    },
)
def _cluster_embeddings(embeddings: list, num_speakers: int = None, threshold: float = 0.35) -> list[int]:
    """Agglomerative average-linkage cosine clustering for speaker diarization."""
    import numpy as np

    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    vecs = np.stack([e.detach().cpu().numpy() if hasattr(e, "detach") else np.asarray(e, dtype=np.float32) for e in embeddings])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-8)

    clusters = [[i] for i in range(n)]
    while len(clusters) > 1:
        if num_speakers is not None and len(clusters) <= num_speakers:
            break
        best_sim = -2.0
        best_pair = None
        for i in range(len(clusters)):
            ci = vecs[clusters[i]].mean(axis=0)
            ci = ci / max(float(np.linalg.norm(ci)), 1e-8)
            for j in range(i + 1, len(clusters)):
                cj = vecs[clusters[j]].mean(axis=0)
                cj = cj / max(float(np.linalg.norm(cj)), 1e-8)
                sim = float(np.dot(ci, cj))
                if sim > best_sim:
                    best_sim = sim
                    best_pair = (i, j)
        if num_speakers is None and best_sim < threshold:
            break
        i, j = best_pair
        clusters[i].extend(clusters[j])
        clusters.pop(j)

    # Order clusters deterministically by first appearance.
    clusters.sort(key=lambda c: min(c))
    labels = [0] * n
    for cid, members in enumerate(clusters):
        for idx in members:
            labels[idx] = cid
    return labels


def diarizeSpeakers(audio_path: str, num_speakers: int = None, config: dict = None):
    if num_speakers is not None and num_speakers < 1:
        raise ValueError("num_speakers must be at least 1 when provided.")

    diarization_config = (config or {}).get("diarization", {})
    if not diarization_config.get("enabled", False):
        return _not_configured_response(
            module="speaker_diarization",
            backend=diarization_config.get("backend", "reserved"),
            guidance=(
                "Configure a diarization backend and local weights to enable all-speaker "
                "segmentation. Until then, use target-speaker search with a reference clip."
            ),
            audio_path=audio_path,
            requested_num_speakers=num_speakers,
            speaker_segments=[],
            public_summary="Speaker diarization is a reserved interface; no backend is configured.",
        )

    import tempfile

    path = Path(audio_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    sample_rate = (config or {}).get("audio", {}).get("sample_rate", 16000)
    vad_threshold = (config or {}).get("vad", {}).get("threshold", 0.5)
    window_sec = float(diarization_config.get("window_sec", 1.5))
    hop_sec = float(diarization_config.get("hop_sec", 0.75))
    min_seg_sec = float(diarization_config.get("min_segment_sec", 0.5))
    cluster_threshold = float(diarization_config.get("cluster_threshold", 0.35))
    merge_gap_sec = float(diarization_config.get("merge_gap_sec", 0.4))

    vad = SileroVAD(threshold=vad_threshold)
    speech_segments = vad.detect(str(path), sample_rate=sample_rate)
    if not speech_segments:
        return {
            "status": "ok",
            "module": "speaker_diarization",
            "backend": diarization_config.get("backend", "vad_embedding_cluster"),
            "audio_path": str(path),
            "requested_num_speakers": num_speakers,
            "num_speakers_estimated": 0,
            "speaker_segments": [],
            "public_summary": f"No speech activity detected for diarization in {path.name}.",
        }

    windows = []
    for seg in speech_segments:
        s, e = float(seg.start), float(seg.end)
        if e - s < min_seg_sec:
            continue
        if e - s <= window_sec:
            windows.append((s, e))
        else:
            cur = s
            while cur + min_seg_sec <= e:
                w_end = min(e, cur + window_sec)
                windows.append((cur, w_end))
                if w_end >= e:
                    break
                cur += hop_sec

    spk_cfg = (config or {}).get("speaker_search", {})
    embedder = SpeakerEmbeddingModel(
        model_id=spk_cfg.get("model_id", "speechbrain/spkrec-ecapa-voxceleb"),
        model_path=spk_cfg.get("model_path"),
        backend=spk_cfg.get("backend", "speechbrain_ecapa"),
        device=spk_cfg.get("device", "cpu"),
    )

    embeddings = []
    valid_windows = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, (ws, we) in enumerate(windows):
            clip_path = Path(tmp_dir) / f"win_{idx}.wav"
            save_audio_segment(str(path), str(clip_path), start=ws, end=we, sample_rate=sample_rate)
            try:
                emb = embedder.extract_embedding(str(clip_path))
            except ValueError:
                continue
            embeddings.append(emb)
            valid_windows.append((ws, we))

    labels = _cluster_embeddings(embeddings, num_speakers=num_speakers, threshold=cluster_threshold)
    merged = []
    for (ws, we), cid in zip(valid_windows, labels):
        spk = f"SPEAKER_{cid:02d}"
        if merged and merged[-1]["speaker"] == spk and ws <= merged[-1]["end"] + merge_gap_sec:
            merged[-1]["end"] = round(max(merged[-1]["end"], we), 3)
            merged[-1]["duration"] = round(merged[-1]["end"] - merged[-1]["start"], 3)
        else:
            merged.append({
                "speaker": spk,
                "start": round(ws, 3),
                "end": round(we, 3),
                "duration": round(we - ws, 3),
            })

    est_speakers = len({m["speaker"] for m in merged})
    return {
        "status": "ok",
        "module": "speaker_diarization",
        "backend": diarization_config.get("backend", "vad_embedding_cluster"),
        "embedding_backend": spk_cfg.get("backend", "speechbrain_ecapa"),
        "audio_path": str(path),
        "requested_num_speakers": num_speakers,
        "num_speakers_estimated": est_speakers,
        "speaker_segments": merged,
        "public_summary": (
            f"Speaker diarization estimated {est_speakers} speaker cluster(s) across "
            f"{len(merged)} segment(s) in {path.name} (reference-free clustering)."
        ),
    }


@function_register.register(
    description=(
        "Reserve a neural text-to-speech response interface. The current public prototype "
        "does not bundle a portable neural TTS model."
    ),
    parameters=[
        {
            "name": "text",
            "type": "string",
            "description": "Text intended for synthesis.",
        },
        {
            "name": "output_path",
            "type": "string",
            "description": "Optional requested audio output path.",
            "required": False,
        },
        {
            "name": "voice",
            "type": "string",
            "description": "Optional requested voice identifier.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Reserved neural TTS result schema or not_configured status.",
    },
)
def synthesizeSpeechResponse(
    text: str,
    output_path: str = None,
    voice: str = None,
    config: dict = None,
):
    if not text or not text.strip():
        raise ValueError("text must not be empty.")

    tts_config = (config or {}).get("neural_tts", {})
    return _not_configured_response(
        module="neural_text_to_speech",
        backend=tts_config.get("backend", "reserved"),
        guidance=(
            "Configure a portable neural TTS backend and its local model path to enable this "
            "interface. The existing synthesizeSpeech tool remains available for Windows SAPI."
        ),
        text=text,
        requested_output_path=output_path,
        requested_voice=voice,
        audio_path=None,
        public_summary="Neural TTS is a reserved interface; no backend is configured.",
    )


def _report_segments(analysis_result):
    if isinstance(analysis_result, dict):
        for key in ("segments", "results", "matches", "speaker_segments", "transcript_segments"):
            value = analysis_result.get(key)
            if isinstance(value, list):
                return value
        # Prefer transcription segments over unrelated nested lists, such as scores.
        for key in ("transcription", "transcript", "asr", "analysis_result", "analysis"):
            value = analysis_result.get(key)
            if isinstance(value, (dict, list)):
                segments = _report_segments(value)
                if segments:
                    return segments
        return []
    return analysis_result if isinstance(analysis_result, list) else []


def _markdown_report(analysis_result: dict | list, title: str) -> str:
    payload = analysis_result if isinstance(analysis_result, dict) else {"segments": analysis_result}
    segments = _report_segments(payload)
    lines = [f"# {title}", "", "## Summary", ""]
    lines.append(f"- Generated: {datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- Segments: {len(segments)}")

    summary = payload.get("public_summary") or payload.get("summary") if isinstance(payload, dict) else None
    if isinstance(summary, str) and summary.strip():
        lines.append(f"- Result: {summary.strip()}")

    if segments:
        lines.extend(["", "## Segment Evidence", ""])
        lines.append("| Time (s) | Score | Status | Transcript |")
        lines.append("| --- | ---: | --- | --- |")
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            start = segment.get("start", "-")
            end = segment.get("end", "-")
            score = segment.get("speaker_score", segment.get("score", "-"))
            status = segment.get("status", "-")
            text = str(segment.get("text", segment.get("transcript", ""))).replace("|", "\\|").replace("\n", " ")
            time_range = f"{start}-{end}" if start != "-" or end != "-" else "-"
            lines.append(f"| {time_range} | {score} | {status} | {text} |")

    overlap = payload.get("overlap_summary") if isinstance(payload, dict) else None
    if overlap:
        lines.extend(["", "## Overlap", "", f"```json\n{json.dumps(overlap, ensure_ascii=False, indent=2)}\n```"])
    emotion = payload.get("emotion")
    if isinstance(emotion, dict) and emotion.get("emotion"):
        lines.extend([
            "", "## Emotion Estimate", "",
            f"- Predicted label: {emotion['emotion']}",
            f"- Uncalibrated model score: {emotion.get('confidence', '-')}",
            "- This score is not a probability of correct recognition.",
        ])
    return "\n".join(lines) + "\n"


@function_register.register(
    description=(
        "Generate a compact Markdown or JSON research report from structured SpeechAgent "
        "analysis output. Collect evidence first; never pass null placeholders. "
        "Reuse successful tool results instead of rerunning models. This tool does not run speech models."
    ),
    parameters=[
        {
            "name": "analysis_result",
            "type": "object",
            "description": "Structured result returned by a SpeechAgent analysis tool, or a list of segments.",
        },
        {
            "name": "output_path",
            "type": "string",
            "description": "Optional report file path. If omitted, report content is returned without writing a file.",
            "required": False,
        },
        {
            "name": "format",
            "type": "string",
            "description": "Report format: markdown or json.",
            "required": False,
        },
        {
            "name": "title",
            "type": "string",
            "description": "Optional report title.",
            "required": False,
        },
    ],
    returns={
        "type": "Dict[str, any]",
        "description": "Report content, output path when requested, and segment summary.",
    },
)
def generateSpeechReport(
    analysis_result: dict | list,
    output_path: str = None,
    format: str = "markdown",
    title: str = "SpeechAgent Analysis Report",
    config: dict = None,
):
    report_format = (format or "markdown").lower().strip()
    if report_format not in {"markdown", "json"}:
        raise ValueError("format must be 'markdown' or 'json'.")
    if not isinstance(analysis_result, (dict, list)):
        raise ValueError("analysis_result must be a dictionary or list of segments.")
    if isinstance(analysis_result, dict):
        if not analysis_result or all(value is None for value in analysis_result.values()):
            raise ValueError("Report evidence is empty. Collect tool results before exporting.")
        for key in ("transcription", "asr", "emotion", "analysis_result", "analysis"):
            if key == "emotion" and isinstance(analysis_result.get(key), str) and "confidence" in analysis_result:
                continue
            if key in analysis_result and (
                not isinstance(analysis_result[key], (dict, list)) or not analysis_result[key]
            ):
                raise ValueError(f"Report evidence '{key}' is missing. Reuse the actual tool result.")

    segments = _report_segments(analysis_result)
    content = (
        _markdown_report(analysis_result, title)
        if report_format == "markdown"
        else json.dumps(analysis_result, ensure_ascii=False, indent=2)
    )
    written_path = None
    if output_path:
        path = Path(output_path).expanduser()
        if path.suffix.lower() not in {".md", ".json"}:
            path = path.with_suffix(".md" if report_format == "markdown" else ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written_path = str(path)

    return {
        "status": "ok",
        "format": report_format,
        "title": title,
        "num_segments": len(segments),
        "output_path": written_path,
        "content": content,
        "public_summary": (
            f"Generated a {report_format} report for {len(segments)} segment(s)"
            + (f" at {written_path}." if written_path else ".")
        ),
    }
