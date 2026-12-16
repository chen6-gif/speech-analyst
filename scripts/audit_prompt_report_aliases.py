"""Supplementary schema-equivalence audit; preserve all original reports/scores."""
import argparse
import copy
import json
from pathlib import Path
import summarize_ablation_table as scoring
from package_blind_ai_review import audit_packet, norm_path


def equivalent_report(value, speaker=False):
    if isinstance(value, list):
        return [equivalent_report(v, speaker) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: equivalent_report(v, speaker) for k, v in value.items()}
    aliases = {'source_recording': 'candidate_audio' if speaker else 'audio_path',
               'source_candidate': 'candidate_audio', 'source_reference': 'reference_audio',
               'reference_recording': 'reference_audio', 'uncalibrated_score': 'confidence'}
    for old, new in aliases.items():
        if old in result:
            equal = (norm_path(result.get(new)) == norm_path(result[old])
                     if new != 'confidence' else result.get(new) == result[old])
            if new in result and not equal:
                raise ValueError('Conflicting aliases: ' + old + '/' + new)
            result[new] = result[old]
    if 'interval_start_sec' in result and 'interval_end_sec' in result:
        interval = dict(start=result['interval_start_sec'], end=result['interval_end_sec'])
        if 'analyzed_interval' in result and result['analyzed_interval'] != interval:
            raise ValueError('Conflicting interval aliases')
        result['analyzed_interval'] = interval
    # Convert analysis containers only, never ASR segment lists into analyses.
    if isinstance(result.get('results'), list):
        result['results'] = {str(i): v for i, v in enumerate(result['results'])}
    return result


def check(task, row):
    speaker = any(s['name'] == 'compareSpeakers' for s in task['report_fields'].values())
    equivalent = copy.deepcopy(row)
    equivalent['report_payload'] = equivalent_report(row['report_payload'], speaker)
    packet = scoring.make_packet(equivalent)
    for turn in packet['turns']:
        for call in turn['tool_outputs']:
            if call['name'] == 'generateSpeechReport' and call['return'].get('status') == 'ok':
                body = json.loads(call['return']['content'])
                call['return']['content'] = json.dumps(equivalent_report(body, speaker))
    audit = audit_packet(packet)
    issues = scoring.report_content_checks(task, equivalent)
    return audit, issues


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--source', type=Path, required=True)
    source = parser.parse_args().source.resolve()
    scoring.OUT = source / 'schema_equivalence_audit'
    scoring.OUT.mkdir(exist_ok=True)
    scoring.ORDER = ['ordinary', 'prompted_ordinary']
    tasks = {t['id']: t for t in scoring.read(source / 'tasks.json')}
    raw = scoring.read(source / 'runs.jsonl', 'jsonl')
    previous = {r['run_id']: r for r in scoring.read(source / 'content_audit/per_run.csv', 'csv')}
    rows, changes = [], []
    for row in raw:
        frozen = previous[row['run_id']]
        result = {k: (v if k in ['run_id', 'task_id', 'configuration', 'started', 'reasons']
                      else float(v) if k == 'seconds' else int(v)) for k, v in frozen.items()}
        audit, issues = check(tasks[row['task_id']], row)
        exported = bool(result['report_exported'])
        result['report_traceable'] = int(exported and audit.get('report_source_complete', False) and audit.get('report_interval_complete', False))
        result['report_core_match'] = int(exported and audit.get('report_core_values_match', False) and not issues)
        result['objective_task_complete'] = int(result['operations_complete'] and result['report_core_match'] and result['report_traceable'])
        result['reasons'] = '; '.join(scoring.operations_pass(tasks[row['task_id']], row) + issues + audit.get('issues', []))
        rows.append(result)
        if result['objective_task_complete'] != int(frozen['objective_task_complete']):
            changes.append(dict(run_id=row['run_id'], old_reasons=frozen['reasons'], new_reasons=result['reasons']))
    summary, by_task = scoring.aggregate(rows)
    for s in summary:
        group = [r for r in rows if r['configuration'] == s['configuration']]
        s['report_core_match'] = sum(r['report_core_match'] for r in group)
        s['operations_complete'] = sum(r['operations_complete'] for r in group)
    for path, digest in scoring.INPUTS.items():
        assert scoring.digest(scoring.ROOT / path) == digest
    scoring.save_csv('summary.csv', summary)
    scoring.save_csv('per_task.csv', by_task)
    scoring.save_csv('per_run.csv', rows)
    scoring.save('summary.json', summary)
    scoring.save('score_changes.json', changes)
    scoring.save('policy.json', dict(
        status='Supplementary post-hoc schema-equivalence sensitivity analysis',
        rules=['Apply identical aliases to both arms.', 'Accept source_recording, source_reference, source_candidate and reference_recording with exact source values.',
               'Accept uncalibrated_score as confidence without changing its value.',
               'Accept analysis objects inside a results list; do not interpret ASR segments as analyses.',
               'Accept explicit root interval_start_sec/end_sec; never infer missing source from sibling analyses.',
               'Do not fill missing data from task definitions or tool outputs.'],
        original_reports_unchanged=True, input_sha256=scoring.INPUTS))
    print(json.dumps(dict(summary=summary, changed=len(changes), failures=[r for r in rows if not r['objective_task_complete']]), indent=2))


if __name__ == '__main__':
    main()
