import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from main import SpeechAgent
from prompt import getSystemPrompt
from utils.answer_policy import ANSWER_EVIDENCE_POLICY
from utils.evidence import EvidenceStore


class AnswerPolicyTests(unittest.TestCase):
    def agent(self, review):
        agent = SpeechAgent.__new__(SpeechAgent)
        agent.config = {}
        agent.evidence = EvidenceStore()
        agent.evidence.add('transcribeAudio', {'audio_path': 'a.wav'},
                           {'text': 'Hello.', 'public_summary': 'ASR transcript: Hello.'})
        agent.client = Mock()
        agent.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(review)))])
        return agent

    def test_shared_rules_reach_both_models(self):
        self.assertIn(ANSWER_EVIDENCE_POLICY, getSystemPrompt([], {}))
        agent = self.agent({'supported': True, 'issues': [], 'answer': 'Hello.'})
        agent.review_response('Transcribe.', 'Hello.')
        instructions = agent.client.chat.completions.create.call_args.kwargs['messages'][0]['content']
        self.assertIn(ANSWER_EVIDENCE_POLICY, instructions)

    def test_scope_selection_and_similarity_rules_are_shared(self):
        for rule in ('segment=null means no crop', 'not an unknown analysis scope',
                     'most recently selected B', 'Speaker similarity is not an identity probability'):
            self.assertIn(rule, ANSWER_EVIDENCE_POLICY)

    def test_review_receives_user_requests_but_not_runtime_messages(self):
        agent = self.agent({'supported': True, 'issues': [], 'answer': 'B.wav results.'})
        agent.messages = []
        requests = ['Analyze A.wav.', 'Switch to B.wav.', 'Export only the latest recording.']
        agent.prepare_user_message(requests[0])
        agent.messages.append({'role': 'user', 'content': '<RETURN> runtime data'})
        for query in requests[1:]:
            agent.prepare_user_message(query)
        agent.review_response(requests[-1], 'B.wav results.')
        messages = agent.client.chat.completions.create.call_args.kwargs['messages']
        payload = json.loads(messages[1]['content'])
        self.assertEqual(payload['user_requests'], requests)
        self.assertNotIn('<RETURN>', json.dumps(payload['user_requests']))
        self.assertIn('not acoustic facts', messages[0]['content'])

    def test_standalone_review_includes_current_request(self):
        agent = self.agent({'supported': True, 'issues': [], 'answer': 'Hello.'})
        agent.review_response('Transcribe.', 'Hello.')
        payload = json.loads(agent.client.chat.completions.create.call_args.kwargs['messages'][1]['content'])
        self.assertEqual(payload['user_requests'], ['Transcribe.'])

    def test_reset_clears_user_requests(self):
        agent = self.agent({'supported': True, 'issues': [], 'answer': 'Hello.'})
        agent.system_prompt = 'Test instructions.'
        agent.messages = []
        agent.prepare_user_message('Analyze A.wav.')
        agent.reset()
        self.assertEqual(agent.user_requests, [])
        self.assertFalse(agent.evidence.records)
        agent.prepare_user_message('Analyze B.wav.')
        self.assertEqual(agent.user_requests, ['Analyze B.wav.'])

    def test_accepted_draft_cannot_be_silently_rewritten(self):
        agent = self.agent({'supported': True, 'issues': [], 'answer': 'Invented words.'})
        answer, review = agent.review_response('Transcribe.', 'Hello.')
        self.assertEqual(answer, 'Hello.')
        self.assertEqual(review['answer'], answer)

    def test_rejected_draft_uses_correction(self):
        agent = self.agent({'supported': False, 'issues': ['Unsupported speaker count.'],
                            'answer': 'ASR transcript: Hello.'})
        answer, review = agent.review_response('Transcribe.', 'A single speaker says Hello.')
        self.assertEqual(answer, 'ASR transcript: Hello.')
        self.assertEqual(review['status'], 'reviewed')

    def test_invalid_reviews_fail_closed(self):
        invalid = [
            {'supported': True, 'issues': ['Unsupported.'], 'answer': 'Bad draft'},
            {'supported': False, 'issues': [], 'answer': 'Changed'},
            {'supported': False, 'issues': ['Unsupported.'], 'answer': 'Bad draft'},
            {'supported': True, 'issues': 'none', 'answer': 'Bad draft'},
            {'supported': True, 'issues': [1], 'answer': 'Bad draft'},
            {'supported': True, 'answer': 'Bad draft'},
        ]
        for response in invalid:
            with self.subTest(response=response):
                answer, review = self.agent(response).review_response('Transcribe.', 'Bad draft')
                self.assertEqual(review['status'], 'summary_fallback')
                self.assertIn('ASR transcript: Hello.', answer)
                self.assertNotIn('Bad draft', answer)


if __name__ == '__main__':
    unittest.main()
