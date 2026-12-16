"""Frozen field-level report scoring for the exploratory document-QA baseline."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from audit_prompt_report_aliases import equivalent_report
from package_blind_ai_review import dictionaries, evidence_args, scope, norm_path, core_errors
from summarize_ablation_table import has_signature, canonical_node, operations_pass
from run_agent_ablation import core_fields, match, save, csv_save, digest

PROFILES = ['full', 'transcript_qa', 'batch_acoustic_qa']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inspect_report(task, payload, evidence):
    required = list(task['report_fields'].values())
    speaker = any(s['name'] == 'compareSpeakers' for s in required)
    issues = []
    try:
        body = equivalent_report(payload, speaker)
    except ValueError as exc:
        body = None
        issues.append(str(exc))
    nodes = list(dictionaries({k: v for k, v in body.items() if k != 'evidence_sources'})) if isinstance(body, dict) else []
    results = []
    for spec in required:
        tool = spec['name']
        candidates = [c for c in evidence if match(spec, c)]
        matches = [node for _, node in nodes if has_signature(node, tool)]
        result = dict(tool=tool, evidence_available=int(bool(candidates)), present=int(len(matches) == 1), core_match=0, traceable=0, reasons=[])
        results.append(result)
        if not candidates:
            result['reasons'].append('required_evidence_unavailable')
        if len(matches) != 1:
            result['reasons'].append('missing_or_ambiguous_analysis')
            continue
        node = canonical_node(tool, matches[0])
        result['core_match'] = int(any(core_fields(tool, node, canonical_node(tool, c['return'])) and not core_errors(tool, node, c['return']) for c in candidates))
        if not result['core_match']:
            result['reasons'].append('values_missing_changed_or_unsupported')
        sources = [node, body] + evidence_args(body, tool)
        source_ok = True
        for field in ['reference_audio', 'candidate_audio'] if tool == 'compareSpeakers' else ['audio_path']:
            values = [s[field] for s in sources if s.get(field) is not None]
            if not values or any(norm_path(v) != norm_path(spec['args'][field]) for v in values):
                source_ok = False
                result['reasons'].append('missing_or_wrong_' + field)
        expected_scope = scope(spec['args'])
        if expected_scope:
            intervals = [scope(s) for s in sources if scope(s) is not None]
            if not intervals or any(any(abs(a - b) > 1e-6 for a, b in zip(interval, expected_scope)) for interval in intervals):
                source_ok = False
                result['reasons'].append('missing_or_wrong_interval')
        result['traceable'] = int(source_ok)
    for tool in ['transcribeAudio', 'recognizeSpeechEmotion', 'inspectAudio', 'compareSpeakers']:
        if tool not in {s['name'] for s in required} and any(has_signature(n, tool) for _, n in nodes):
            issues.append('unrequested_analysis:' + tool)
    return results, issues


def evaluate(task, row, documents):
    calls = [c for t in row['turns'] for c in t.get('tool_calls', [])]
    llm = [c for t in row['turns'] for c in t.get('llm_trace', [])]
    is_agent = row['configuration'] == 'full'
    evidence = calls if is_agent else documents[row['configuration']]['records']
    fields, issues = inspect_report(task, row.get('report_payload'), evidence)
    path = Path(row['report_path'])
    exported = path.is_file() and read(path) == row.get('report_payload') and isinstance(row.get('report_payload'), dict)
    if is_agent:
        exports = [c for c in calls if c['name'] == 'generateSpeechReport' and c['return'].get('status') == 'ok']
        exported = exported and bool(exports) and json.loads(exports[-1]['return']['content']) == row['report_payload']
    else:
        exported = exported and row['turns'][-1].get('proposed_report') == row['report_payload']
        assert not calls, 'Document QA cannot execute tools online'
    valid = len(row['turns']) == 3 and all(t.get('response', '').strip() and not t.get('error') for t in row['turns'])
    assert all(len(t.get('llm_trace', [])) <= 6 for t in row['turns'])
    result = dict(run_id=row['run_id'], task_id=row['task_id'], configuration=row['configuration'], repetition=row['repetition'],
        valid_turns=int(valid), report_exported=int(exported), required_fields=len(fields),
        available_fields=sum(f['evidence_available'] for f in fields),
        report_core_match=int(exported and all(f['core_match'] for f in fields) and not issues),
        report_traceable=int(exported and all(f['traceable'] for f in fields) and not issues),
        required_field_values_matched=sum(f['core_match'] for f in fields),
        required_field_sources_matched=sum(f['traceable'] for f in fields),
        complete_report=int(valid and exported and all(f['core_match'] and f['traceable'] for f in fields) and not issues and not row['errors']),
        agent_operations_pass=int(not operations_pass(task, row)) if is_agent else '',
        online_tool_executions=sum(not c.get('cache_hit') for c in calls),
        online_acoustic_executions=sum(not c.get('cache_hit') and c['name'] != 'generateSpeechReport' for c in calls),
        application_exports=sum(bool(t.get('application_export')) for t in row['turns']),
        llm_calls=len(llm), review_calls=sum(c['purpose'] == 'review' for c in llm),
        api_errors=sum(bool(c.get('error')) for c in llm),
        prompt_tokens=sum((c.get('response', {}).get('usage') or {}).get('prompt_tokens', 0) or 0 for c in llm),
        completion_tokens=sum((c.get('response', {}).get('usage') or {}).get('completion_tokens', 0) or 0 for c in llm),
        seconds=row['seconds'],
        reasons='; '.join(issues + [f['tool'] + ':' + reason for f in fields for reason in f['reasons']] + row['errors']))
    return result, fields


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    protocol = read(out / 'protocol.json')
    root = Path(__file__).resolve().parents[1]
    for relative, sha in protocol['source_hashes'].items():
        assert digest(root / relative) == sha
    tasks = {t['id']: t for t in read(out / 'tasks.json')}
    docs = {p: read(out / 'documents' / (p + '.json')) for p in PROFILES[1:]}
    raw = [read(p) for folder in [out / 'traces', out / 'full_agent/traces'] for p in sorted(folder.glob('*.json'))]
    expected = {f'{t}_{p}_{r}' for t in tasks for p in PROFILES for r in range(1, 4)}
    assert len(raw) == len(expected) == 108 and {r['run_id'] for r in raw} == expected
    scores, fields = [], []
    for row in raw:
        result, detail = evaluate(tasks[row['task_id']], row, docs)
        scores.append(result)
        fields.extend(dict(run_id=row['run_id'], **d) for d in detail)
    by_task = []
    for profile in PROFILES:
        for tid in tasks:
            group = [r for r in scores if r['configuration'] == profile and r['task_id'] == tid]
            assert sorted(r['repetition'] for r in group) == [1, 2, 3]
            by_task.append(dict(configuration=profile, task_id=tid, runs=3,
                 complete_reports=sum(r['complete_report'] for r in group),
                 traceable_reports=sum(r['report_traceable'] for r in group),
                 core_match_reports=sum(r['report_core_match'] for r in group),
                 median_seconds=median(r['seconds'] for r in group)))
    prep = read(out / 'preprocessing_summary.json')
    summary = []
    for profile in PROFILES:
        group = [r for r in scores if r['configuration'] == profile]
        pre = prep['profiles'].get(profile, {'tool_calls': 0, 'tool_seconds': 0})
        summary.append(dict(configuration=profile, tasks=12, runs=36,
            complete_reports=sum(r['complete_report'] for r in group), traceable_reports=sum(r['report_traceable'] for r in group),
            core_match_reports=sum(r['report_core_match'] for r in group),
            required_fields=sum(r['required_fields'] for r in group), available_fields=sum(r['available_fields'] for r in group),
            matched_field_values=sum(r['required_field_values_matched'] for r in group),
            mean_online_tools=mean(r['online_tool_executions'] for r in group),
            mean_online_llm_calls=mean(r['llm_calls'] for r in group),
            mean_prompt_tokens=mean(r['prompt_tokens'] for r in group), mean_completion_tokens=mean(r['completion_tokens'] for r in group),
            median_task_seconds=median(r['median_seconds'] for r in by_task if r['configuration'] == profile),
            mean_online_seconds=mean(r['seconds'] for r in group),
            one_time_corpus_preprocessing_calls=pre['tool_calls'], one_time_corpus_preprocessing_seconds=pre['tool_seconds'],
            amortized_mean_seconds_at_36_runs=mean(r['seconds'] for r in group) + pre['tool_seconds'] / 36,
            api_errors=sum(r['api_errors'] for r in group)))
    audit = out / 'audit'
    audit.mkdir(exist_ok=True)
    csv_save(audit / 'per_run.csv', scores)
    csv_save(audit / 'per_task.csv', by_task)
    csv_save(audit / 'summary.csv', summary)
    save(audit / 'summary.json', summary)
    save(audit / 'per_field.json', fields)
    save(audit / 'verification.json', dict(expected_runs=108, saved_runs=len(raw),
         frozen_sources_unchanged=True, returned_models=dict(Counter(c.get('response', {}).get('model')
         for r in raw for t in r['turns'] for c in t.get('llm_trace', []) if c.get('response'))),
         errors=[dict(run_id=r['run_id'], errors=r['errors']) for r in raw if r['errors']],
         semantic_answer_quality='not scored; automatic report checks only',
         pricing='Token usage and calls reported; provider dollar price not assumed.'))
    with (out / 'runs.jsonl').open('w', encoding='utf-8') as stream:
        for row in raw:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
