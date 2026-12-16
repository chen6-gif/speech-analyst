"""Conversation-scoped tool evidence and file-aware read-only result reuse."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

READ_TOOLS = {'inspectAudio', 'detectSpeechSegments', 'transcribeAudio',
              'recognizeSpeechEmotion', 'compareSpeakers', 'detectOverlapSegments',
              'diarizeSpeakers'}
REPORT_KEYS = {'transcribeAudio': 'transcription', 'recognizeSpeechEmotion': 'emotion',
               'inspectAudio': 'inspection', 'detectSpeechSegments': 'speech_activity',
               'compareSpeakers': 'speaker_comparison', 'detectOverlapSegments': 'overlap_summary',
               'diarizeSpeakers': 'diarization'}


def successful(result):
    return not (isinstance(result, dict) and
                (result.get('error') or result.get('status') in ('error', 'not_configured')))


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class EvidenceStore:
    def __init__(self):
        self.records = {}
        self.cache = {}

    def key(self, name, args, config):
        if name not in READ_TOOLS:
            return None
        clean = deepcopy(args)
        files = []
        for field, value in clean.items():
            if field in ('audio_path', 'reference_audio', 'candidate_audio', 'speaker_audios'):
                paths = value if isinstance(value, list) else [value]
                normalized = []
                for item in paths:
                    path = Path(item).expanduser().resolve()
                    files.append((str(path), _file_sha256(path)))
                    normalized.append(str(path))
                clean[field] = normalized if isinstance(value, list) else normalized[0]
        raw = json.dumps([name, clean, config, files], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def add(self, name, args, result, key=None):
        if not successful(result):
            return None
        evidence_id = f'e{len(self.records) + 1}'
        self.records[evidence_id] = deepcopy({'name': name, 'args': args, 'result': result})
        if key:
            self.cache[key] = evidence_id
        return evidence_id

    def report(self, evidence_ids, allow_multiple=False):
        if not isinstance(evidence_ids, list) or not evidence_ids:
            raise ValueError('Select existing evidence_ids before exporting a report.')
        payload = {}
        sources = {}
        for evidence_id in dict.fromkeys(evidence_ids):
            if evidence_id not in self.records:
                raise ValueError(f'Unknown evidence ID: {evidence_id}')
            record = self.records[evidence_id]
            if record['name'] == 'generateSpeechReport':
                raise ValueError('Select the original analysis evidence, not a prior report.')
            field = REPORT_KEYS.get(record['name'], record['name'])
            source_entry = {'id': evidence_id, 'tool': record['name'], 'args': deepcopy(record['args'])}
            result_copy = deepcopy(record['result'])
            if field in payload:
                if not allow_multiple:
                    raise ValueError('Select one result per analysis type per report; export separate files for multiple inputs.')
                if not isinstance(payload[field], list):
                    payload[field] = [payload[field]]
                    sources[field] = [sources[field]]
                payload[field].append(result_copy)
                sources[field].append(source_entry)
            else:
                payload[field] = result_copy
                sources[field] = source_entry
        payload['evidence_sources'] = sources
        return payload

    def reusable_report(self, args):
        for evidence_id, record in reversed(list(self.records.items())):
            if record['name'] != 'generateSpeechReport' or record['args'] != args:
                continue
            result = record['result']
            path = result.get('output_path')
            if not path:
                return evidence_id
            try:
                if Path(path).read_text(encoding='utf-8') == result['content']:
                    return evidence_id
            except OSError:
                pass
        return None
