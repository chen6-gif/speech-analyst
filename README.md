# SpeechAnalyst: A Modular LLM-Driven Agent for Interactive Speech Analysis

Anonymous code release for double-blind review (IEEE ICME 2027).

## Overview
**SpeechAnalyst** is a stateful LLM-driven agent runtime for multi-turn interactive speech analysis. It decouples high-level language-model planning from deterministic acoustic execution and evidence management through four core modules:

1. **Scope-Aware Coordination & SHA-256 Content-Hashed Reuse** (`utils/evidence.py`): Indexes read-only acoustic tool outputs by normalized scope arguments, backend configuration, and SHA-256 audio file digests to prevent stale cache reads and redundant GPU inference.
2. **Multi-Item Deterministic Report Assembly** (`utils/evidence.py`, `main.py`): Decouples compact `evidence_ids` selection from verbatim JSON/Markdown export with per-item source and interval bindings, supporting multi-interval and multi-reference comparisons.
3. **Reference-Free Single-Channel Diarization** (`tools/speechTools.py`, `tools/localModels/speech/speaker_embedding.py`): Combines Silero VAD, L2-normalized CAM++ embeddings, and average-linkage cosine agglomerative clustering for unknown-speaker segmentation.
4. **Policy-Gated Conditional Answer Verification** (`utils/answer_policy.py`, `main.py`): Applies zero-cost deterministic screening rules to trigger LLM verification only when explicit policy, numeric-drift, or tool-error risks are detected.

## Directory Structure
- `main.py`, `prompt.py`, `shell.py`, `ui_app.py`: Agent runtime, prompt templates, CLI shell, and desktop UI.
- `utils/`: Evidence store (`evidence.py`), conditional verification gate (`answer_policy.py`), and tool-call parser (`parseCalling.py`).
- `tools/`: Speech tool registry (`speechTools.py`) and local GPU acoustic model wrappers (`localModels/speech/`).
- `config/`: Runtime configurations (`icme_strong_gpu.json`, `config.json`, `local_llm_config.json`).
- `scripts/`: Reproducible evaluation scripts for 7-turn conflict stress tests (`run_multiturn_stress_test.py`), scope-change comparisons (`run_icme_scope_agents.py`), end-to-end Omni baseline (`run_omni_baseline.py`), and CREMA-D emotion benchmarks (`eval_emotion2vec_cremad.py`).
- `tests/`: Unit tests verifying SHA-256 caching, multi-item export, diarization clustering, and conditional verification.

## Quick Start
```bash
pip install -r requirements.txt
```

Set API credentials via environment variables (never hardcode keys):
```bash
export SPEECHAGENT_API_KEY="your-llm-api-key"
export SPEECHAGENT_BASE_URL="https://api.deepseek.com"
export SPEECHAGENT_CONFIG="config/icme_strong_gpu.json"
```

Run the interactive CLI:
```bash
python main.py
```

## Reproducing Evaluations & Unit Tests
Run the core unit test suite (no API key or GPU weights required):
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the 7-turn multi-candidate conflict stress test:
```bash
python scripts/run_multiturn_stress_test.py prepare
python scripts/run_multiturn_stress_test.py run --profiles prompted_ordinary speech_analyst_conditional speech_analyst_always
```

Run the end-to-end Omni LLM baseline (OpenAI-compatible multimodal endpoint):
```bash
export OMNI_API_KEY="your-omni-api-key"
python scripts/run_omni_baseline.py --model qwen3-omni-flash
```
