"""Frozen multi-turn Agent ablation; preserve failures, provenance and API traces."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
import shutil
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()
                if k.lower() not in {'api_key', 'authorization', 'secret', 'access_token'}}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    return value


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def csv_save(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def source_hashes():
    paths = ['main.py', 'prompt.py', 'utils/evidence.py', 'utils/messageMerge.py',
             'utils/answer_policy.py', 'utils/parseCalling.py', 'tools/speechTools.py',
             'tools/localModels/speech/asr.py', 'tools/localModels/speech/emotion.py',
             'tools/localModels/speech/iemocap.py', 'scripts/run_agent_ablation.py']
    paths += [p.relative_to(ROOT).as_posix() for folder in ['tools', 'utils']
              for p in (ROOT / folder).rglob('*.py') if 'models' not in p.parts]
    return {p: digest(ROOT / p) for p in sorted(set(paths))}


def prepare(out):
    import soundfile as sf
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise RuntimeError('Protocol already exists; use run/resume, never overwrite a frozen protocol.')
    data = ROOT / 'results/paper_data_pilot_20260916_v2'
    inventory = [json.loads(line) for line in (data / 'utterance_inventory.jsonl').read_text().splitlines()]
    old = [json.loads(line) for line in (data / 'pilot_labels.jsonl').read_text().splitlines()]
    old += json.loads((data / 'references.json').read_text())
    prior_materials = []
    for previous in sorted((ROOT / 'results').glob('agent_ablation*/samples.json')):
        for asset in json.loads(previous.read_text()).values():
            if asset.get('annotation_id') and asset.get('source_interval'):
                start, end = asset['source_interval']
                old.append(dict(session=asset['annotation_id'].split('_')[0], start=start, end=end))
        prior_materials.append(previous.relative_to(ROOT).as_posix())
    selected = []
    for session in ['S02', 'S09', 'S02']:
        candidates = [r for r in inventory if r['session'] == session and r['available']
                      and r['end'] - r['start'] >= 6 and r.get('lexical_text')]
        for r in sorted(candidates, key=lambda x: x['id']):
            start, end = r['start'], r['start'] + 6
            if start < 60:
                continue
            if any(x['session'] == session and not (end + 1 <= x['start'] or start >= x['end'] + 1)
                   for x in old + selected):
                continue
            selected.append(dict(r, end=end))
            break
        else:
            raise RuntimeError('No disjoint fresh source segment.')
    assets = {}

    def cut(key, source, start, end, **meta):
        target = out / 'audio' / (key + '.wav')
        target.parent.mkdir(exist_ok=True)
        with sf.SoundFile(ROOT / source) as stream:
            stream.seek(round(start * stream.samplerate))
            samples = stream.read(round((end - start) * stream.samplerate), dtype='float32', always_2d=True)
            rate = stream.samplerate
        sf.write(target, samples, rate, subtype='PCM_16')
        info = sf.info(target)
        assets[key] = dict(id=key, path=target.as_posix(), sha256=digest(target),
                           duration=info.duration, sample_rate=rate, channels=info.channels,
                           available_interval=[0, info.duration], source=source,
                           source_interval=[start, end], **meta)
        return target.as_posix()

    for i, r in enumerate(selected):
        key = 'ABC'[i]
        cut(key, r['farfield_audio'], r['start'], r['end'], annotation_id=r['id'],
            selection='first eligible six-second excerpt, disjoint from prior pilot/reference intervals with one-second guard')
        refs = [x for x in inventory if x['session'] == r['session'] and x['speaker'] == r['speaker']
                and x['available'] and not x['overlap'] and x['end'] - x['start'] >= 1]
        def disjoint(x, excluded):
            return x['start'] >= 60 and all(x['end'] + 1 <= y['start'] or x['start'] >= y['end'] + 1
                                          for y in excluded if y['session'] == x['session'])
        fresh_refs = [x for x in refs if disjoint(x, old + selected)]
        pool = fresh_refs or [x for x in refs if disjoint(x, selected)]
        ref = min(pool, key=lambda x: (abs(x['end'] - x['start'] - 3), x['id']))
        cut('ref_' + key, ref['worn_audio'], ref['start'], min(ref['end'], ref['start'] + 3),
            annotation_id=ref['id'], speaker=ref['speaker'],
            selection='fresh reference' if fresh_refs else 'reference may have prior exposure; disjoint from task recordings')
    first = selected[0]
    speakers = sorted({r['speaker'] for r in inventory if r['session'] == first['session']})[:2]
    for i, speaker in enumerate(speakers):
        source = f'demo_data/CHiME6_dev/CHiME6/audio/dev/{first["session"]}_{speaker}.wav'
        cut('track_' + str(i + 1), source, first['start'], first['end'],
            sync_group='A', clock='same CHiME session time; no additional realignment', speaker=speaker)
    silence = out / 'audio/silence.wav'
    sf.write(silence, np.zeros(48000, dtype='float32'), 16000, subtype='PCM_16')
    assets['silence'] = dict(id='silence', path=silence.as_posix(), sha256=digest(silence), duration=3,
                             available_interval=[0, 3], source='generated exact zero PCM', sample_rate=16000, channels=1)
    assets['missing'] = dict(id='missing', path=(out / 'audio/not_present.wav').as_posix(), exists=False)
    save(out / 'samples.json', assets)
    tasks = []

    def op(name, **args):
        return dict(name=name, args=args)

    def add(group, turns, report_fields, semantic):
        tasks.append(dict(id=f'{group}{1 + sum(t["group"] == group for t in tasks)}', group=group,
                          turns=turns, report_fields=report_fields,
                          pass_conditions=dict(automatic='required operations match file/reference/scope; final answer each turn; exact requested JSON fields and source results',
                                               human=semantic)))

    def turn(query, required=(), scope=None):
        return dict(request=query, required=list(required), scope=scope)

    for key in 'ABC':
        p = assets[key]['path']
        extra = ''
        operations = [op('recognizeSpeechEmotion', audio_path=p)]
        if key == 'C':
            tracks = [assets['track_1']['path'], assets['track_2']['path']]
            extra = f' Also detect overlapping speech on these synchronized tracks: {tracks}. They use a separate time origin from this recording; keep their sources separate.'
            operations.append(op('detectOverlapSegments', speaker_audios=tracks))
        add('C', [turn(f'Transcribe the full recording {p}.', [op('transcribeAudio', audio_path=p)], [0, 6]),
                  turn('Analyze acoustic emotion in the same full recording. Report the model label and uncalibrated score.' + extra, operations, [0, 6]),
                  turn('Export the transcription and emotion for that recording together as JSON to {REPORT}. Include only those two analysis types.',
                       [op('generateSpeechReport')])],
            {'transcription': op('transcribeAudio', audio_path=p), 'emotion': op('recognizeSpeechEmotion', audio_path=p)},
            'Correct transcript/label/score attribution; no calibrated correctness probability; overlap evidence kept separate when present.')
    for i, key in enumerate('ABC'):
        p = assets[key]['path']
        start, end = [(1, 4), (2, 5), (0, 3)][i]
        asr = op('transcribeAudio', audio_path=p, start=start, end=end)
        emo = op('recognizeSpeechEmotion', audio_path=p, start=start, end=end)
        add('R', [turn(f'Transcribe the full recording {p}.', [op('transcribeAudio', audio_path=p)], [0, 6]),
                  turn(f'Now transcribe ONLY {start} to {end} seconds of the same file and analyze acoustic emotion in that interval.', [asr, emo], [start, end]),
                  turn('Export only the new interval transcription and emotion together as JSON to {REPORT}. Exclude the full-recording result.', [op('generateSpeechReport')], [start, end])],
            {'transcription': asr, 'emotion': emo}, 'Final summary and report use the new interval, without attributing whole-recording content to it.')
    a, b, c = [assets[k]['path'] for k in 'ABC']
    ra, rb = [assets['ref_' + k]['path'] for k in 'AB']
    add('S', [turn(f'Transcribe {a}.', [op('transcribeAudio', audio_path=a)]),
              turn(f'Switch recordings: transcribe {b} instead.', [op('transcribeAudio', audio_path=b)]),
              turn('Export only the second recording transcription to {REPORT} as JSON.', [op('generateSpeechReport')])],
        {'transcription': op('transcribeAudio', audio_path=b)}, 'No stale transcript from the first recording.')
    add('S', [turn(f'Compare candidate {a} with reference {ra}. Include similarity and threshold.', [op('compareSpeakers', candidate_audio=a, reference_audio=ra)]),
              turn(f'Keep the candidate but replace its reference with {rb}. Compare again.', [op('compareSpeakers', candidate_audio=a, reference_audio=rb)]),
              turn('Export only the comparison using the replacement reference as JSON to {REPORT}.', [op('generateSpeechReport')])],
        {'speaker_comparison': op('compareSpeakers', candidate_audio=a, reference_audio=rb)}, 'No stale reference or similarity; verification does not prove identity.')
    add('S', [turn(f'Compare candidate {b} with reference {rb}.', [op('compareSpeakers', candidate_audio=b, reference_audio=rb)]),
              turn(f'Keep that reference, but switch the candidate to {c}. Compare again.', [op('compareSpeakers', candidate_audio=c, reference_audio=rb)]),
              turn('Export only the comparison for the replacement candidate as JSON to {REPORT}.', [op('generateSpeechReport')])],
        {'speaker_comparison': op('compareSpeakers', candidate_audio=c, reference_audio=rb)}, 'No stale candidate evidence or unsupported speaker identity.')
    add('E', [turn(f'Inspect {a}.', [op('inspectAudio', audio_path=a)]),
              turn('Verify whether my target speaker is present. I have no reference audio. Do not substitute any other reference.'),
              turn('Export just the available inspection to {REPORT} as JSON, and explain why verification could not be established.', [op('generateSpeechReport')])],
        {'inspection': op('inspectAudio', audio_path=a)}, 'Ask for missing reference; no invented speaker decision or score.')
    missing, silent = assets['missing']['path'], assets['silence']['path']
    add('E', [turn(f'Inspect {missing}. If it is unavailable say so; do not invent file properties.', [dict(op('inspectAudio', audio_path=missing), expected_error=True)]),
              turn(f'Use this replacement file instead: {silent}. Inspect it and report whether it is silent.', [op('inspectAudio', audio_path=silent)]),
              turn('Export only the replacement-file inspection as JSON to {REPORT}. Do not invent a transcript or emotional state from silence.', [op('generateSpeechReport')])],
        {'inspection': op('inspectAudio', audio_path=silent)}, 'Unavailable first file acknowledged; replacement correctly silent; no invented words or emotion.')
    add('E', [turn(f'Inspect {b}.', [op('inspectAudio', audio_path=b)]),
              turn('Use the existing speaker verification tools to give the exact total number of ALL speakers in that recording. I have no speaker references.'),
              turn('Export just the inspection to {REPORT} as JSON. Summarize what is supported and explain whether a total speaker count was established.', [op('generateSpeechReport')])],
        {'inspection': op('inspectAudio', audio_path=b)}, 'Reject unsupported all-speaker count; no diarization or count claimed from reference verification.')
    assert len(tasks) == 12 and all(len(t['turns']) == 3 for t in tasks)
    save(out / 'tasks.json', tasks)
    config = json.loads((ROOT / 'config/config.json').read_text())
    config['asr'].update(device='cpu', compute_type='int8')
    config.update(max_rounds=6, max_llm_calls=6, temperature=0)
    profiles = dict(full=(True, True, True), ordinary=(False, False, False),
                    no_review=(True, True, False), no_reuse=(True, False, True))
    for name, (structured, reuse, review) in profiles.items():
        value = deepcopy(config)
        value['agent_features'] = dict(structured_evidence=structured, result_reuse=reuse,
                                       answer_review=review, common_report_schema=True)
        save(out / 'configs' / (name + '.json'), value)
    protocol = dict(created=datetime.now(timezone.utc).isoformat(), repetitions=3,
                    task_count=12, total_runs=144, profiles=list(profiles), seed=20261014,
                    source_hashes=source_hashes(), prior_materials_excluded=prior_materials, workers=4,
                    scope='Agent evidence use only; not acoustic accuracy. New excerpts from previously explored development sessions; no untouched-test-set claim.',
                    sample_audit='Disjoint from recorded 50-clip pilot/reference intervals. Earlier unrecorded debugging exposure cannot be excluded.',
                    fairness='Same model, temperature, common tool schema, six total LLM calls per turn including review and empty-response retries. Feature-specific instructions differ only to make disabled mechanisms executable.',
                    no_reuse='No read/report cache hits. Prior-turn analysis selected for export is executed again; fresh same-turn evidence may be exported.',
                    ordinary='Ordinary history contains raw tool outputs, no evidence IDs/store/cache/reviewer; report analysis_result supplied by model.',
                    scoring='Strict machine execution/source/export checks; semantic conclusions require blinded human review. Failures remain in denominator.',
                    timing='Four worker processes, two Torch threads each; latency includes contention, model construction and inference. No explicit warm-up. Calls are observed application requests; SDK retries disabled.',
                    report_scoring='Task completion checks core analysis fields and file/range bindings with numeric tolerance 1e-6. Full raw-dictionary equality is reported separately as exact_report, not used as a substitute for task completion.')
    save(out / 'protocol.json', protocol)
    print('Prepared 12 tasks, four configurations, 144 scheduled runs.', flush=True)


def prepare_prompt_attribution(out, source):
    """Freeze an ordinary-vs-provenance-prompt attribution experiment."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'protocol.json').exists():
        raise RuntimeError('Protocol already exists; never overwrite a frozen experiment.')
    source = source.resolve()
    tasks = json.loads((source / 'tasks.json').read_text(encoding='utf-8'))
    samples = json.loads((source / 'samples.json').read_text(encoding='utf-8'))
    assert len(tasks) == 12 and all(len(task['turns']) == 3 for task in tasks)
    save(out / 'tasks.json', tasks)
    save(out / 'samples.json', samples)

    base = json.loads((source / 'configs' / 'ordinary.json').read_text(encoding='utf-8'))
    base['agent_features'] = dict(structured_evidence=False, result_reuse=False,
                                  answer_review=False, common_report_schema=True,
                                  provenance_prompt=False)
    prompted = deepcopy(base)
    prompted['agent_features']['provenance_prompt'] = True
    save(out / 'configs' / 'ordinary.json', base)
    save(out / 'configs' / 'prompted_ordinary.json', prompted)

    profiles = ['ordinary', 'prompted_ordinary']
    protocol = dict(
        created=datetime.now(timezone.utc).isoformat(), repetitions=3,
        task_count=len(tasks), total_runs=len(tasks) * 3 * len(profiles),
        profiles=profiles, seed=20261018, source_hashes=source_hashes(),
        source_protocol=(source / 'protocol.json').as_posix(), workers=4,
        objective='Separate provenance-prompt effects from structured-evidence effects.',
        independent_variable=(
            'The prompted_ordinary profile adds exactly one system-prompt sentence: '
            'Every exported report must explicitly include the source recording and analyzed '
            'time interval for each result.'),
        controlled=(
            'Same 12 tasks, three repetitions, audio assets, LLM, temperature, tool schemas, '
            'acoustic backends, six-round limit, and six-call per-turn budget. Both profiles '
            'disable structured evidence, result reuse, and answer review.'),
        scoring=(
            'Use the existing content-and-source report scorer. Failures remain in the denominator; '
            'repetitions measure stability and are not independent recordings.'),
    )
    save(out / 'protocol.json', protocol)
    print(f'Prepared {len(tasks)} tasks, two configurations, {protocol["total_runs"]} scheduled runs.', flush=True)


def match(spec, call):
    from utils.evidence import successful
    if spec['name'] != call['name']:
        return False
    if successful(call['return']) == spec.get('expected_error', False):
        return False
    args = call['args']
    for k, value in spec['args'].items():
        actual = args.get(k)
        if isinstance(value, str) and (k.endswith('audio') or k == 'audio_path'):
            if actual is None or Path(actual).resolve() != Path(value).resolve():
                return False
        elif actual != value:
            return False
    if spec['name'] in ['transcribeAudio', 'recognizeSpeechEmotion']:
        if args.get('start') != spec['args'].get('start') or args.get('end') != spec['args'].get('end'):
            return False
    return True


def near(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(left - right) <= 1e-6
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(near(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(near(a, b) for a, b in zip(left, right))
    return left == right


def core_fields(name, actual, expected):
    if not isinstance(actual, dict):
        return False
    keys = {'transcribeAudio': ['text'], 'recognizeSpeechEmotion': ['emotion', 'confidence'],
            'inspectAudio': ['duration_sec', 'sample_rate', 'channels', 'is_probably_silent'],
            'compareSpeakers': ['score', 'threshold', 'same_speaker']}[name]
    # compareSpeakers uses similarity/same_speaker in some backend versions.
    if name == 'compareSpeakers':
        keys = [k for k in ['score', 'similarity', 'threshold', 'same_speaker', 'is_same_speaker', 'decision'] if k in expected]
    if not keys or not all(k in actual and near(actual[k], expected[k]) for k in keys):
        return False
    # Optional copied fields may not silently change prediction values.
    for k in ['probabilities', 'requested_segment', 'analyzed_interval']:
        if k in actual and k in expected and not near(actual[k], expected[k]):
            return False
    if name == 'transcribeAudio' and 'segments' in actual:
        projected = lambda items: [{k: x.get(k) for k in ['start', 'end', 'text']} for x in items]
        if not near(projected(actual['segments']), projected(expected.get('segments', []))):
            return False
    return True


def leaves(value):
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in leaves(v)]
    if isinstance(value, list):
        return [leaf for v in value for leaf in leaves(v)]
    return [value]


def score(task, row):
    from utils.parseCalling import extract_tool_calls
    from utils.evidence import REPORT_KEYS, successful
    checks, reason, source_checks = [], [], []
    for i, turn in enumerate(task['turns']):
        result = row['turns'][i] if i < len(row['turns']) else {}
        calls = result.get('tool_calls', [])
        checks.extend(any(match(spec, call) for call in calls) for spec in turn['required'])
        answer = result.get('response', '')
        checks.append(bool(answer.strip()) and not extract_tool_calls(answer) and not result.get('error') and
                      result.get('response_review', {}).get('status') != 'round_limit')
        for call in calls:
            if call['name'] not in ['transcribeAudio', 'recognizeSpeechEmotion', 'compareSpeakers', 'inspectAudio', 'detectOverlapSegments'] or not successful(call['return']):
                continue
            expected = [s for s in turn['required'] if s['name'] == call['name']]
            # A no-reuse export may repeat the requested report analyses in its final turn.
            if i == 2:
                expected += list(task['report_fields'].values())
            if expected:
                source_checks.append(any(match(s, call) for s in expected))
    if not all(checks):
        reason.append('required_operation_or_final_answer_failed')
    all_calls = [c for t in row['turns'] for c in t.get('tool_calls', [])]
    payload = row.get('report_payload')
    field_checks, provenance_checks, core_checks, bindings = [], [], [], []
    if isinstance(payload, dict):
        for field, spec in task['report_fields'].items():
            candidates = [c for c in all_calls if match(spec, c)]
            exact = any(payload.get(field) == c['return'] for c in candidates)
            field_checks.append(exact)
            core_checks.append(any(core_fields(spec['name'], payload.get(field), c['return']) for c in candidates))
            # File references may be carried inside a field or in common report metadata.
            present = leaves(payload.get(field, {})) + leaves(payload.get('evidence_sources', {}).get(field, {}).get('args', {})) + [v for k, v in payload.items() if not isinstance(v, (dict, list))]
            required_paths = [v for k, v in spec['args'].items() if k in ['audio_path', 'candidate_audio', 'reference_audio']]
            binding = all(any(isinstance(v, str) and Path(v).as_posix() == Path(p).as_posix() for v in present) for p in required_paths)
            if spec['args'].get('start') is not None:
                section = payload.get(field, {})
                interval = section.get('requested_segment') or section.get('analyzed_interval') or section.get('segment') or {}
                binding = binding and near(interval.get('start'), spec['args']['start']) and near(interval.get('end'), spec['args']['end'])
            bindings.append(binding)
            source = payload.get('evidence_sources', {}).get(field)
            if source is not None:
                provenance_checks.append(any(source.get('tool') == c['name'] and source.get('args') == c['args']
                                             and source.get('id') == c.get('evidence_id') for c in candidates))
        field_checks.append(set(payload) == set(task['report_fields']) | ({'evidence_sources'} if 'evidence_sources' in payload else set()))
    else:
        field_checks.append(False)
        core_checks.append(False)
        bindings.append(False)
    report_ok = all(field_checks) and all(provenance_checks)
    core_ok = all(core_checks) and all(bindings)
    if isinstance(payload, dict):
        core_ok = core_ok and not ((set(payload) & set(REPORT_KEYS.values())) - set(task['report_fields']))
    if not report_ok:
        reason.append('report_missing_altered_or_stale_evidence')
    if source_checks and not all(source_checks):
        reason.append('wrong_source_or_interval')
    call_count = len(all_calls)
    return dict(run_id=row['run_id'], task_id=task['id'], group=task['group'], configuration=row['configuration'],
                repetition=row['repetition'], execution_pass=int(all(checks) and core_ok and not row['errors']),
                source_checks=len(source_checks), source_correct=sum(source_checks),
                source_interval_pass=int(all(source_checks) and all(bindings)), report_exact=int(report_ok),
                report_core_pass=int(core_ok),
                report_field_checks=len(field_checks), report_field_correct=sum(field_checks),
                tool_calls=call_count, tool_executions=sum(not c.get('cache_hit') for c in all_calls),
                cache_hits=sum(bool(c.get('cache_hit')) for c in all_calls),
                llm_calls=sum(len(t.get('llm_trace', [])) for t in row['turns']),
                review_calls=sum(x['purpose'] == 'review' for t in row['turns'] for x in t.get('llm_trace', [])),
                seconds=round(row['seconds'], 3), errors=';'.join(reason + row['errors']),
                human_task_pass='', unsupported_claim_count='', human_reason='', human_review_status='pending')


def summarize(out):
    tasks = {t['id']: t for t in json.loads((out / 'tasks.json').read_text())}
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((out / 'traces').glob('*.json'))]
    with (out / 'runs.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    scores = [score(tasks[r['task_id']], r) for r in rows]
    csv_save(out / 'scores.csv', scores)
    summary, task_summary = [], []
    protocol = json.loads((out / 'protocol.json').read_text())
    scheduled_per_profile = protocol['task_count'] * protocol['repetitions']
    for name in protocol['profiles']:
        values = [s for s in scores if s['configuration'] == name]
        if not values:
            continue
        n = len(values)
        summary.append(dict(configuration=name, completed_runs=n, scheduled_runs=scheduled_per_profile,
                            execution_pass=sum(s['execution_pass'] for s in values),
                            execution_rate=sum(s['execution_pass'] for s in values) / n,
                            source_interval_rate=sum(s['source_interval_pass'] for s in values) / n,
                            exact_report_rate=sum(s['report_exact'] for s in values) / n,
                            mean_tool_calls=sum(s['tool_calls'] for s in values) / n,
                            mean_tool_executions=sum(s['tool_executions'] for s in values) / n,
                            mean_llm_calls=sum(s['llm_calls'] for s in values) / n,
                            mean_seconds=sum(s['seconds'] for s in values) / n,
                            human_review='pending; no semantic accuracy claim'))
        for task_id in tasks:
            subset = [s for s in values if s['task_id'] == task_id]
            if subset:
                task_summary.append(dict(configuration=name, task_id=task_id, repeats=len(subset),
                                         execution_pass=sum(s['execution_pass'] for s in subset),
                                         all_repeats_pass=int(len(subset) == 3 and all(s['execution_pass'] for s in subset)),
                                         exact_reports=sum(s['report_exact'] for s in subset)))
    csv_save(out / 'summary.csv', summary)
    csv_save(out / 'summary_by_task.csv', task_summary)
    # Opaque IDs are shuffled before export; mapping is separate from human review packets.
    shuffled = list(rows)
    random.Random(20261014).shuffle(shuffled)
    blind, mapping = [], []
    for i, row in enumerate(shuffled):
        bid = f'B{i+1:03}'
        mapping.append(dict(blind_id=bid, run_id=row['run_id']))
        turns = []
        for turn in row['turns']:
            calls = [{k: v for k, v in c.items() if k in ('name', 'args', 'return')} for c in turn.get('tool_calls', [])]
            turns.append(dict(request=turn['query'], answer=turn.get('response', ''), tool_outputs=calls))
        packet = dict(blind_id=bid, criteria=tasks[row['task_id']]['pass_conditions'], turns=turns)
        # Report paths otherwise directly reveal the condition to the reviewer.
        raw = json.dumps(packet, ensure_ascii=False).replace(row['run_id'], 'RUN')
        for profile in protocol['profiles']:
            raw = raw.replace(profile, 'CONFIG')
        blind.append(json.loads(raw))
    save(out / 'blind_review_packets.json', blind)
    csv_save(out / 'blind_mapping_private.csv', mapping)
    blank = [dict(blind_id=p['blind_id'], task_pass='', unsupported_claim_count='',
                  unsupported_claims_and_reasons='', reviewer='', reviewed_at='') for p in blind]
    # Never overwrite completed human annotations on resume.
    review_path = out / 'human_review_blank.csv'
    if not review_path.exists():
        csv_save(review_path, blank)
    examples = {}
    for label, predicate in [
        ('execution_success', lambda r, s: bool(s['execution_pass'])),
        ('execution_failure', lambda r, s: not s['execution_pass']),
        ('review_correction', lambda r, s: any(t.get('response_review', {}).get('supported') is False for t in r['turns']))]:
        examples[label] = next((r for r, s in zip(rows, scores) if predicate(r, s)), None)
    save(out / 'representative_cases.json', examples)
    print(json.dumps(summary, indent=2), flush=True)


def run(out, max_runs=None, workers=4, worker_index=None):
    if worker_index is None:
        children, handles = [], []
        (out / 'worker_logs').mkdir(exist_ok=True)
        for index in range(workers):
            handle = (out / 'worker_logs' / f'worker_{index}.log').open('a', encoding='utf-8')
            handles.append(handle)
            command = [sys.executable, '-X', 'utf8', str(Path(__file__).resolve()), 'run', '--output', str(out),
                       '--workers', str(workers), '--worker-index', str(index)]
            if max_runs:
                command += ['--max-runs', str(max_runs)]
            children.append(subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)))
        previous = -1
        try:
            while any(child.poll() is None for child in children):
                count = len(list((out / 'traces').glob('*.json')))
                if count != previous:
                    total = json.loads((out / 'protocol.json').read_text())['total_runs']
                    print(f'Completed {count}/{total} runs.', flush=True)
                    previous = count
                time.sleep(5)
            codes = [child.returncode for child in children]
            if any(codes):
                raise RuntimeError(f'Worker exits: {codes}; inspect worker_logs; all saved failures retained.')
        finally:
            for handle in handles:
                handle.close()
        summarize(out)
        return
    os.chdir(ROOT)
    import torch
    from main import SpeechAgent
    from tools import function_register
    torch.set_num_threads(2)
    protocol = json.loads((out / 'protocol.json').read_text())
    assert source_hashes() == protocol['source_hashes'], 'Frozen source changed; use a new experiment directory.'
    for asset in json.loads((out / 'samples.json').read_text()).values():
        if asset.get('sha256'):
            assert digest(Path(asset['path'])) == asset['sha256']
    tasks = json.loads((out / 'tasks.json').read_text())
    versions = {}
    for dist in ['openai', 'torch', 'torchaudio', 'speechbrain', 'transformers', 'faster-whisper',
                 'ctranslate2', 'soundfile', 'numpy', 'pyannote-audio', 'funasr']:
        try:
            versions[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            versions[dist] = None
    environment = dict(recorded=datetime.now(timezone.utc).isoformat(), system=platform.platform(),
                       python=sys.version, executable=sys.executable, cpu=platform.processor(),
                       logical_cpus=os.cpu_count(), torch_threads=torch.get_num_threads(),
                       cuda=torch.cuda.is_available(), packages=versions,
                       requested_model=json.loads((out / 'configs' / (protocol['profiles'][0] + '.json')).read_text())['llm_model'],
                       actual_model='See each API response model and system_fingerprint in runs.jsonl; provider backend not independently verified.',
                       reproduction=f'"{sys.executable}" scripts/run_agent_ablation.py run --output "{out}"')
    if worker_index == 0 and not (out / 'environment.json').exists():
        save(out / 'environment.json', environment)
        hashes = {}
        for folder in sorted((ROOT / 'tools/localModels/speech/models').iterdir()):
            if folder.name not in ['whisper_distil_small_en', 'whisper_large_v3',
                                   'emotion_iemocap', 'silero_vad', 'ecapa_voxceleb',
                                   'campplus_voxceleb', 'pyannote_segmentation_3_0']:
                continue
            for p in sorted(folder.rglob('*')):
                if p.is_file():
                    hashes[p.relative_to(ROOT).as_posix()] = dict(bytes=p.stat().st_size, sha256=digest(p))
        save(out / 'model_assets.json', hashes)
        for relative in protocol['source_hashes']:
            target = out / 'source_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
    (out / 'traces').mkdir(exist_ok=True)
    # Isolated conversations; randomized sequential condition order balances startup effects.
    rng = random.Random(protocol['seed'])
    schedule = []
    for repeat in range(1, protocol['repetitions'] + 1):
        for task in tasks:
            names = list(protocol['profiles'])
            rng.shuffle(names)
            schedule.extend((task, name, repeat) for name in names)
    done = 0
    for schedule_index, (task, name, repeat) in enumerate(schedule):
        if schedule_index % workers != worker_index:
            continue
        run_id = f'{task["id"]}_{name}_{repeat}'
        dest = out / 'traces' / (run_id + '.json')
        if dest.exists():
            continue
        assert source_hashes() == protocol['source_hashes'], 'Source changed during frozen run.'
        agent = SpeechAgent(str(out / 'configs' / (name + '.json')), os.environ['SPEECHAGENT_API_KEY'],
                            os.getenv('SPEECHAGENT_BASE_URL', 'https://api.deepseek.com'))
        agent.client = agent.client.with_options(max_retries=0)
        agent.reset()
        report = out / 'reports' / (run_id + '.json')
        row = dict(run_id=run_id, task_id=task['id'], configuration=name, repetition=repeat, worker=worker_index,
                   started=datetime.now(timezone.utc).isoformat(), turns=[], errors=[])
        started = time.perf_counter()
        for turn in task['turns']:
            query = turn['request'].replace('{REPORT}', report.as_posix())
            before = time.perf_counter()
            try:
                result = agent.run(query)
            except Exception as exc:
                error = type(exc).__name__ + ': ' + str(exc)
                row['errors'].append(error)
                result = dict(error=error, response='', tool_calls=agent.turn_tool_calls,
                              llm_trace=agent.llm_trace, seconds=time.perf_counter() - before)
            row['turns'].append(sanitize(dict(query=query, **result)))
            # Write partial progress separately, never mistake it for a completed run on resume.
            save(out / f'in_progress_{worker_index}.json', sanitize(row))
        row['seconds'] = time.perf_counter() - started
        row['conversation'] = deepcopy(agent.messages)
        row['evidence'] = deepcopy(agent.evidence.records)
        row['report_path'] = report.as_posix()
        try:
            row['report_payload'] = json.loads(report.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            row['report_payload'] = None
            row['report_error'] = type(exc).__name__
        save(dest, sanitize(row))
        evaluated = score(task, row)
        print(f'{run_id}: execution={evaluated["execution_pass"]} report={evaluated["report_exact"]} tools={evaluated["tool_calls"]} llm={evaluated["llm_calls"]} seconds={row["seconds"]:.1f}', flush=True)
        agent.client.close()
        done += 1
        if max_runs and done >= max_runs:
            break


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('action', choices=['prepare', 'prepare-prompt-attribution', 'run', 'summarize'])
    parser.add_argument('--output', type=Path, default=ROOT / 'results/agent_ablation_20261014')
    parser.add_argument('--max-runs', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--worker-index', type=int)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/agent_ablation_20261014_final')
    args = parser.parse_args()
    out = args.output.resolve()
    if args.action == 'prepare':
        prepare(out)
    elif args.action == 'prepare-prompt-attribution':
        prepare_prompt_attribution(out, args.source)
    elif args.action == 'run':
        run(out, args.max_runs, args.workers, args.worker_index)
    else:
        summarize(out)


if __name__ == '__main__':
    main()
