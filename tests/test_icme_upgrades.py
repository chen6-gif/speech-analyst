"""Unit tests for ICME 2027 runtime upgrades: SHA-256 cache, conditional review, latency breakdown."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from main import SpeechAgent
from scripts.run_multiturn_stress_test import build_stress_tasks
from utils.answer_policy import screen_answer_draft
from utils.evidence import EvidenceStore


class ICMEUpgradeTests(unittest.TestCase):
    def test_sha256_cache_invalidates_same_size_and_mtime_content_change(self):
        store = EvidenceStore()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "clip.wav"
            p.write_bytes(b"aaaa")
            st = p.stat()
            k1 = store.key("transcribeAudio", {"audio_path": str(p)}, {})

            # Overwrite with different bytes of identical length and restore exact mtime.
            p.write_bytes(b"bbbb")
            os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
            k2 = store.key("transcribeAudio", {"audio_path": str(p)}, {})
            self.assertNotEqual(k1, k2)

    def test_conditional_review_gate_triggers_and_passes(self):
        evidence = {
            "e1": {
                "name": "transcribeAudio",
                "args": {"audio_path": "a.wav", "start": 0.75, "end": 4.75},
                "result": {"text": "hello world", "avg_logprob": -0.35, "no_speech_prob": 0.02},
            }
        }
        # Clean factual draft should pass without LLM review.
        needs, triggers = screen_answer_draft(
            "For 0.75 to 4.75 s of a.wav, the ASR transcript is: hello world.",
            evidence,
        )
        self.assertFalse(needs)
        self.assertEqual(triggers, [])

        # Claiming single speaker without speaker evidence must trigger review.
        needs, triggers = screen_answer_draft(
            "This recording contains a single speaker saying hello world.",
            evidence,
        )
        self.assertTrue(needs)
        self.assertIn("speaker_claim_without_speaker_evidence", triggers)

        # Hallucinated decimal score not present in evidence must trigger review.
        needs, triggers = screen_answer_draft(
            "The transcript confidence is 0.9876 for 0.75 to 4.75 s.",
            evidence,
        )
        self.assertTrue(needs)
        self.assertTrue(any(t.startswith("unmatched_decimal_values:") for t in triggers))

    def test_conditional_review_skips_llm_call_and_reports_latency_breakdown(self):
        agent = SpeechAgent.__new__(SpeechAgent)
        agent.config = {"llm_model": "mock-model", "max_rounds": 4, "max_llm_calls": 6}
        agent.structured = True
        agent.reuse = True
        agent.answer_review = "conditional"
        agent.evidence = EvidenceStore()
        agent.evidence.add(
            "transcribeAudio",
            {"audio_path": "a.wav"},
            {"text": "hello world"},
        )
        agent.messages = [{"role": "system", "content": "sys"}]
        agent.user_requests = []
        agent.client = Mock()
        agent.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ASR transcript for a.wav: hello world."))]
        )

        out = agent.run("What did a.wav say?")
        self.assertEqual(out["response_review"]["status"], "screen_passed")
        self.assertEqual(out["llm_calls"], 1)  # No extra review LLM call!
        self.assertIn("latency_breakdown", out)
        for key in ("llm_planning_s", "tool_execution_s", "answer_review_s", "total_s"):
            self.assertIn(key, out["latency_breakdown"])

    def test_stress_test_builder_generates_7_turn_tasks(self):
        samples = {
            k: {"path": f"/tmp/{k}.wav", "duration": 6.0}
            for k in ("A", "B", "C", "ref_A", "ref_B", "ref_C")
        }
        tasks = build_stress_tasks(samples)
        self.assertEqual(len(tasks), 9)
        for task in tasks:
            self.assertEqual(len(task["turns"]), 7)
            self.assertTrue(task["report_fields"])

    def test_multi_item_comparison_report_preserves_distinct_sources(self):
        store = EvidenceStore()
        e1 = store.add("transcribeAudio", {"audio_path": "a.wav", "start": 0.5, "end": 3.5}, {"text": "first"})
        e2 = store.add("transcribeAudio", {"audio_path": "a.wav", "start": 2.0, "end": 5.5}, {"text": "second"})
        # Default strict mode rejects duplicate analysis type
        with self.assertRaises(ValueError):
            store.report([e1, e2], allow_multiple=False)
        # Multi-item mode preserves both items and their separate bindings
        rep = store.report([e1, e2], allow_multiple=True)
        self.assertEqual(len(rep["transcription"]), 2)
        self.assertEqual(rep["transcription"][0]["text"], "first")
        self.assertEqual(rep["transcription"][1]["text"], "second")
        self.assertEqual(len(rep["evidence_sources"]["transcription"]), 2)
        self.assertEqual(rep["evidence_sources"]["transcription"][0]["id"], e1)
        self.assertEqual(rep["evidence_sources"]["transcription"][1]["id"], e2)

    def test_reference_free_diarization_clustering(self):
        from tools.speechTools import _cluster_embeddings
        embs = [
            [1.0, 0.0, 0.0],
            [0.98, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.02, 0.99, 0.0],
        ]
        labels = _cluster_embeddings(embs, num_speakers=None, threshold=0.5)
        self.assertEqual(labels, [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
