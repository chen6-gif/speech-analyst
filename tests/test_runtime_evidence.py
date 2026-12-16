import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from main import SpeechAgent
from utils.evidence import EvidenceStore
from tools.speechTools import generateSpeechReport
from types import SimpleNamespace
from unittest.mock import Mock


class RuntimeEvidenceTests(unittest.TestCase):
    def agent(self):
        agent=SpeechAgent.__new__(SpeechAgent)
        agent.config={}
        agent.evidence=EvidenceStore()
        agent.messages=[{'role':'assistant','content':''}]
        return agent

    def call(self, agent, text):
        agent.messages.append({'role':'assistant','content':text})
        agent.handle_tool_calls(text)
        return agent.last_tool_calls[0]

    def test_invented_report_rejected_real_evidence_copied(self):
        agent=self.agent()
        agent.evidence.add('recognizeSpeechEmotion',{'audio_path':'a.wav'}, {'emotion':'neu','confidence':1.0})
        with patch('main.function_register.get_function',return_value=generateSpeechReport):
            bad=self.call(agent,'<FUNCTION> generateSpeechReport\n<ARGS> {"analysis_result":{"emotion":"ang","confidence":0.993}}')
            self.assertIn('error',bad['return'])
            good=self.call(agent,'<FUNCTION> generateSpeechReport\n<ARGS> {"evidence_ids":["e1"],"format":"json"}')
            self.assertIn('"neu"',good['return']['content'])
            self.assertNotIn('0.993',good['return']['content'])

    def test_duplicate_read_cached_and_refresh_reexecutes(self):
        agent=self.agent()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'input.wav'; path.write_bytes(b'data')
            import json
            args=json.dumps({'audio_path':str(path)})
            with patch('main.function_register.get_function') as registry:
                registry.return_value.return_value={'text':'hello'}
                first=self.call(agent,'<FUNCTION> transcribeAudio\n<ARGS> '+args)
                second=self.call(agent,'<FUNCTION> transcribeAudio\n<ARGS> '+args)
                self.assertEqual(first['evidence_id'],second['evidence_id'])
                self.assertTrue(second['cache_hit'])
                self.assertEqual(registry.return_value.call_count,1)
                refresh=json.dumps({'audio_path':str(path),'refresh':True})
                self.call(agent,'<FUNCTION> transcribeAudio\n<ARGS> '+refresh)
                self.assertEqual(registry.return_value.call_count,2)

    def test_empty_response_retries_once_without_context_pollution(self):
        agent=self.agent()
        agent.client=Mock()
        def completion(text): return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        agent.client.chat.completions.create.side_effect=[completion(''),completion('Done')]
        count=len(agent.messages)
        self.assertEqual(agent.call_model(),'Done')
        self.assertEqual(len(agent.messages),count+1)
        agent.client.chat.completions.create.side_effect=[completion(None),completion(' ')]
        with self.assertRaises(RuntimeError): agent.call_model()

if __name__=='__main__': unittest.main()
