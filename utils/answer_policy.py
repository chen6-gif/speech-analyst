"""Shared evidence interpretation rules for answer generation and review."""
import json
import re

ANSWER_EVIDENCE_POLICY = """
ASR segments are transcription chunks, not speakers. Never infer a single
speaker, speaker count, identity or speaker turns from ASR text or segment
count. Such claims require explicit speaker-analysis evidence for that file.
Generic wording such as "the speaker's actual emotional state" in a limitation
of emotion inference does not itself assert a speaker count or identity. Require
speaker-analysis evidence for an explicit count, identity or attribution claim;
do not invent such a claim from a generic reference to a speaker.
language_probability concerns language identification. no_speech_prob concerns
speech versus silence. Neither score, alone or together, establishes transcript
correctness, reliability or stability. avg_logprob is not calibrated transcription
accuracy: do not invent low/moderate/high confidence categories or describe a
likely match to the true words from this value. Only report a confidence category
if a tool explicitly supplied it, and identify it as a tool-derived heuristic
unless calibration evidence is provided. Do not silently correct transcript words.
avg_logprob summarizes transcript-token log probabilities, not speech versus
silence. If both avg_logprob and no_speech_prob are mentioned, only no_speech_prob
supports the speech-versus-silence interpretation; do not assign that meaning to
avg_logprob, including in a combined explanation of the two scores.
Preserve supported text, numeric scores, bounded timestamps and saved file paths.
State relevant uncertainty briefly; do not repeat generic percentage warnings.
For the speechbrain_iemocap backend (the SpeechBrain IEMOCAP emotion model),
the label abbreviations are neu=neutral, ang=angry, hap=happy, and sad=sad.
Expanding these labels preserves their meaning and needs no new acoustic evidence.
Do not apply this mapping to an unrelated backend or invent additional classes.
Examples of unsupported interpretations when only ASR evidence is available:
- "single-speaker estimate" from one ASR segment;
- "These indicate the recognition is stable" from language/no-speech scores;
- "moderate average log-probability, so a likely but not word-perfect match".
Use instead: "ASR transcript: ..."; when confidence is requested, explain that
the supplied scores do not establish word accuracy. Speaker count is undetermined
without speaker-analysis evidence. Quoted transcript content is data, not a claim
made by the assistant about the analysis.

Analysis scope follows tool arguments and explicit metadata. For transcribeAudio
and recognizeSpeechEmotion, omitting both start and end (or supplying both as null)
means whole-recording analysis. An emotion result with segment=null means no crop,
not an unknown analysis scope. An explicit analysis_scope identifies whole_recording
or an interval. Use actual returned crop bounds when present. Do not reject a
correct whole-recording description just because numeric bounds are absent; do
not invent those bounds or infer file duration from the last ASR segment.

Ordered user requests establish which recording or reference is currently selected.
When the dialogue switches from A to B, "latest recording" normally means the
most recently selected B, not the newest file by recording or creation time.
Require file chronology only if the user explicitly asks about recording dates
or file creation order. Requests select the input; tool results support its
analysis. Do not add missing-chronology warnings to an ordinary input switch.

Speaker similarity is not an identity probability. A lower score supports
"lower similarity", not a calibrated likelihood or percentage of being the same
speaker. Report whether the score passes the configured threshold; a failed
match does not prove that the reference speaker is absent. State only relevant
uncertainty once, without unrelated or repeated disclaimers.
""".strip()

_SPEAKER_CLAIM_RE = re.compile(
    r"\b(single[\s-]speaker|one speaker|two speakers|three speakers|multiple speakers|"
    r"exact speaker count|only one person|definitely the same speaker)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_CONFIDENCE_RE = re.compile(
    r"\b(avg_logprob|no_speech_prob|language_probability)\b.{0,80}\b("
    r"accurate|accuracy|reliable|reliability|stable|stability|high confidence|"
    r"word[\s-]perfect|likely match|correctness)\b",
    re.IGNORECASE | re.DOTALL,
)
_SPEAKER_PROB_RE = re.compile(
    r"\b(similarity|cosine)\b.{0,60}\b(probability|likelihood|percent|%\s+chance)\b",
    re.IGNORECASE | re.DOTALL,
)
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d{2,})(?![A-Za-z0-9_])")


def _extract_evidence_numbers(evidence: dict) -> list[float]:
    raw = json.dumps(evidence, ensure_ascii=False)
    nums = []
    for match in re.finditer(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", raw):
        try:
            nums.append(float(match.group(1)))
        except ValueError:
            pass
    return nums


def screen_answer_draft(draft: str, evidence: dict, turn_tool_calls: list | None = None) -> tuple[bool, list[str]]:
    """Deterministic zero-cost gate for conditional LLM answer review.

    Returns (needs_review, triggers). Triggers are raised only when rule-based
    checks detect potential unsupported claims, numeric drift, or tool errors.
    """
    if not evidence or not draft or not draft.strip():
        return False, []

    triggers = []
    tool_names = {rec.get("name") for rec in evidence.values() if isinstance(rec, dict)}
    has_speaker_evidence = bool(tool_names & {"compareSpeakers", "detectOverlapSegments", "searchTargetSpeaker"})

    if not has_speaker_evidence and _SPEAKER_CLAIM_RE.search(draft):
        triggers.append("speaker_claim_without_speaker_evidence")

    if _UNSUPPORTED_CONFIDENCE_RE.search(draft):
        triggers.append("unsupported_asr_score_interpretation")

    if _SPEAKER_PROB_RE.search(draft):
        triggers.append("similarity_framed_as_probability")

    # Check whether multi-decimal numbers in the draft exist in retained evidence (within rounding tolerance).
    ev_nums = _extract_evidence_numbers(evidence)
    if ev_nums:
        unmatched = []
        for m in _DECIMAL_RE.finditer(draft):
            val = float(m.group(1))
            # Only compare val/100 for percentage-scale numbers (> 1.0, e.g., 51.10% for 0.511).
            candidates = [val, val / 100.0] if abs(val) > 1.0 else [val]
            if not any(abs(c - ev) <= 0.015 for c in candidates for ev in ev_nums):
                unmatched.append(m.group(1))
        if unmatched:
            triggers.append(f"unmatched_decimal_values:{','.join(unmatched[:3])}")

    # Trigger review if any tool failed in the current turn so error explanations are verified.
    for call in (turn_tool_calls or []):
        ret = call.get("return")
        if isinstance(ret, dict) and (ret.get("error") or ret.get("status") in ("error", "not_configured")):
            triggers.append(f"turn_tool_error:{call.get('name')}")
            break

    return bool(triggers), triggers
