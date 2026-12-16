import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from utils.evidence import EvidenceStore
from tools.localModels.speech.asr import FasterWhisperASR

class EvidenceTests(unittest.TestCase):
    def test_report_copies_and_rejects_unknown(self):
        store=EvidenceStore()
        result={'emotion':'neu','confidence':1.0}
        eid=store.add('recognizeSpeechEmotion',{'audio_path':'a.wav'},result)
        result['emotion']='ang'
        report=store.report([eid])
        self.assertEqual(report['emotion']['emotion'],'neu')
        report['emotion']['emotion']='sad'
        self.assertEqual(store.report([eid])['emotion']['emotion'],'neu')
        with self.assertRaises(ValueError): store.report(['e999'])
        self.assertIsNone(store.add('x',{}, {'error':'failed'}))

    def test_cache_invalidates(self):
        store=EvidenceStore()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.wav'; p.write_bytes(b'abc')
            args={'audio_path':str(p)}
            k=store.key('transcribeAudio',args,{})
            self.assertNotEqual(k,store.key('transcribeAudio',args,{'new':1}))
            p.write_bytes(b'longer')
            self.assertNotEqual(k,store.key('transcribeAudio',args,{}))

    def test_timing_bounds_preserve_text(self):
        model=FasterWhisperASR()
        segments=[SimpleNamespace(start=-1,end=5,text='hello',avg_logprob=-1,no_speech_prob=.1)]
        fake=SimpleNamespace(transcribe=lambda *a,**kw:(segments,SimpleNamespace(language='en',language_probability=1)))
        with patch.object(model,'load',return_value=fake), patch('tools.localModels.speech.asr.sf.info',return_value=SimpleNamespace(duration=2)):
            result=model.transcribe('unused.wav')
        self.assertEqual(result['text'],'hello')
        self.assertEqual((result['segments'][0]['start'],result['segments'][0]['end']),(0,2))
        self.assertEqual(len(result['timestamp_adjustments']),1)

    def test_report_reuse_requires_existing_unchanged_file(self):
        store=EvidenceStore()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'report.json'; p.write_text('real evidence')
            args={'output_path':str(p),'analysis_result':{'text':'real'}}
            eid=store.add('generateSpeechReport',args,{'output_path':str(p),'content':'real evidence'})
            self.assertEqual(store.reusable_report(args),eid)
            p.write_text('external change')
            self.assertIsNone(store.reusable_report(args))
            p.unlink()
            self.assertIsNone(store.reusable_report(args))

if __name__=='__main__': unittest.main()
