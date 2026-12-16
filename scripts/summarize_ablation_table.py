"""Build a content-based ablation table without editing frozen experiment files."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from package_blind_ai_review import audit_packet, core_errors, dictionaries, label
from run_agent_ablation import core_fields, match
from utils.parseCalling import extract_tool_calls


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/agent_ablation_20261014_final"
OUT = ROOT / "results/agent_ablation_table_20261015"
ORDER = ["ordinary", "no_review", "no_reuse", "full"]
TITLES = {"ordinary": "Ordinary tool-calling Agent", "no_review": "Without answer review",
          "no_reuse": "Without result reuse", "full": "Full SpeechAnalyst"}
INPUTS = {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, kind="json"):
    INPUTS[str(path.relative_to(ROOT))] = digest(path)
    if kind == "csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    text = path.read_text(encoding="utf-8")
    return [json.loads(s) for s in text.splitlines() if s] if kind == "jsonl" else json.loads(text)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def canonical_node(tool, node):
    result = dict(node)
    if tool == "recognizeSpeechEmotion":
        result["emotion"] = label(node.get("emotion", node.get("predicted_label")))
        result["confidence"] = node.get("confidence", node.get("score", node.get("uncalibrated_model_score")))
    if tool == "compareSpeakers":
        result["score"] = node.get("score", node.get("similarity"))
    return result


def has_signature(node, tool):
    if tool == "transcribeAudio":
        return isinstance(node.get("text"), str)
    if tool == "recognizeSpeechEmotion":
        return isinstance(node.get("emotion", node.get("predicted_label")), str)
    if tool == "compareSpeakers":
        return "same_speaker" in node
    return "duration_sec" in node


def report_content_checks(task, row):
    body = row.get("report_payload")
    issues = []
    if not isinstance(body, dict):
        return ["report_payload_missing"]
    calls = [c for t in row["turns"] for c in t.get("tool_calls", [])]
    # Metadata contains tool arguments, not additional report analyses.
    nodes = list(dictionaries({k: v for k, v in body.items() if k != "evidence_sources"}))
    required_tools = {s["name"] for s in task["report_fields"].values()}
    for tool in ["transcribeAudio", "recognizeSpeechEmotion", "compareSpeakers", "inspectAudio"]:
        matches = [(path, node) for path, node in nodes if has_signature(node, tool)]
        if tool not in required_tools:
            if matches:
                issues.append(tool + ": unrequested_analysis")
            continue
        if len(matches) != 1:
            issues.append(tool + ": missing_or_ambiguous_analysis")
            continue
        spec = next(s for s in task["report_fields"].values() if s["name"] == tool)
        expected = [c for c in calls if match(spec, c)]
        node = canonical_node(tool, matches[0][1])
        if not expected or not any(core_fields(tool, node, c["return"]) and not core_errors(tool, node, c["return"]) for c in expected):
            issues.append(tool + ": altered_or_missing_core_or_copied_fields")
    return issues


def make_packet(row):
    return {"blind_id": row["run_id"], "turns": [
        {"request": t["query"], "answer": t.get("response", ""),
         "tool_outputs": [{k: c[k] for k in ("name", "args", "return")} for c in t.get("tool_calls", [])]}
        for t in row["turns"]]}


def operations_pass(task, row):
    reasons = []
    if row.get("errors"):
        reasons.append("terminal_run_error")
    if len(row.get("turns", [])) != len(task["turns"]):
        reasons.append("incomplete_turns")
    for i, wanted in enumerate(task["turns"]):
        actual = row["turns"][i] if i < len(row["turns"]) else {}
        calls = actual.get("tool_calls", [])
        for spec in wanted["required"]:
            if not any(match(spec, call) for call in calls):
                reasons.append(f"turn_{i + 1}: required_operation_missing_or_wrong_scope")
        response = actual.get("response", "")
        if (not isinstance(response, str) or not response.strip() or extract_tool_calls(response)
                or actual.get("error") or actual.get("response_review", {}).get("status") == "round_limit"):
            reasons.append(f"turn_{i + 1}: no_valid_final_response")
        for call in calls:
            allowed = [s for s in wanted["required"] if s["name"] == call["name"]]
            if i == len(task["turns"]) - 1:
                allowed += [s for s in task["report_fields"].values() if s["name"] == call["name"]]
            if allowed and not any(match(spec, call) for spec in allowed):
                reasons.append(f"turn_{i + 1}: extra_call_wrong_source_or_scope")
    return reasons


def inspect_run(task, row, frozen, diagnostic):
    op_issues = operations_pass(task, row)
    audit = audit_packet(make_packet(row))
    content_issues = report_content_checks(task, row)
    exports = [c for t in row["turns"] for c in t.get("tool_calls", []) if c["name"] == "generateSpeechReport"]
    exported = False
    if exports and row.get("report_path") and Path(row["report_path"]).is_file():
        last = exports[-1]
        destination = Path(row["report_path"]).resolve()
        exported = (Path(last["args"]["output_path"]).resolve() == destination
                    and Path(last["return"]["output_path"]).resolve() == destination
                    and last["return"].get("status") == "ok"
                    and read(destination) == row["report_payload"]
                    and json.loads(last["return"]["content"]) == row["report_payload"])
    traceable = exported and audit.get("report_source_complete", False) and audit.get("report_interval_complete", False)
    content_ok = exported and audit.get("report_core_values_match", False) and not content_issues
    calls = [c for t in row["turns"] for c in t.get("tool_calls", [])]
    requests = [c for t in row["turns"] for c in t.get("llm_trace", [])]
    tool_count = sum(not c.get("cache_hit", False) for c in calls)
    api_count = len(requests)
    assert tool_count == int(frozen["tool_executions"])
    assert api_count == int(frozen["llm_calls"])
    assert abs(row["seconds"] - float(frozen["seconds"])) <= .000501
    assert all(len(t.get("llm_trace", [])) <= 6 for t in row["turns"])
    return {"run_id": row["run_id"], "task_id": row["task_id"], "configuration": row["configuration"],
            "repetition": row["repetition"], "worker": row["worker"], "started": row["started"],
            "objective_task_complete": int(not op_issues and content_ok and traceable),
            "operations_complete": int(not op_issues), "report_core_match": int(content_ok),
            "report_traceable": int(traceable), "report_exported": int(exported),
            "frozen_machine_pass": int(frozen["execution_pass"]),
            "earlier_layout_only_pass": int(diagnostic["posthoc_structure_tolerant_pass"]),
            "tool_executions": tool_count, "tool_requests": len(calls),
            "cache_hits": sum(bool(c.get("cache_hit")) for c in calls), "llm_calls": api_count,
            "review_calls": sum(c["purpose"] == "review" for c in requests),
            "api_errors": sum(bool(c.get("error")) for c in requests),
            "seconds": row["seconds"],
            "reasons": "; ".join(op_issues + content_issues + audit.get("issues", [])
                                  + ([] if exported else ["export_missing_or_inconsistent"]))}


def aggregate(rows):
    by_task = []
    for profile in ORDER:
        tasks = sorted({r["task_id"] for r in rows if r["configuration"] == profile})
        assert len(tasks) == 12
        for task in tasks:
            group = [r for r in rows if r["configuration"] == profile and r["task_id"] == task]
            assert sorted(r["repetition"] for r in group) == [1, 2, 3]
            by_task.append({"configuration": profile, "task_id": task, "repetitions": 3,
                            "completed": sum(r["objective_task_complete"] for r in group),
                            "completion_rate": mean(r["objective_task_complete"] for r in group),
                            "traceable": sum(r["report_traceable"] for r in group),
                            "traceability_rate": mean(r["report_traceable"] for r in group),
                            "mean_tool_executions": mean(r["tool_executions"] for r in group),
                            "mean_llm_calls": mean(r["llm_calls"] for r in group),
                            "median_seconds": median(r["seconds"] for r in group)})
    summary = []
    for profile in ORDER:
        task_rows = [r for r in by_task if r["configuration"] == profile]
        run_rows = [r for r in rows if r["configuration"] == profile]
        summary.append({"configuration": profile, "tasks": 12, "runs": len(run_rows),
                        "completed": sum(r["completed"] for r in task_rows),
                        "completion_rate": mean(r["completion_rate"] for r in task_rows),
                        "traceable": sum(r["traceable"] for r in task_rows),
                        "traceability_rate": mean(r["traceability_rate"] for r in task_rows),
                        "mean_tool_executions": mean(r["mean_tool_executions"] for r in task_rows),
                        "mean_llm_calls": mean(r["mean_llm_calls"] for r in task_rows),
                        "median_task_seconds": median(r["median_seconds"] for r in task_rows),
                        "pooled_run_median_seconds": median(r["seconds"] for r in run_rows),
                        "tasks_complete_all_repeats": sum(r["completed"] == 3 for r in task_rows),
                        "frozen_machine_pass": sum(r["frozen_machine_pass"] for r in run_rows),
                        "earlier_layout_only_pass": sum(r["earlier_layout_only_pass"] for r in run_rows),
                        "total_tool_executions": sum(r["tool_executions"] for r in run_rows),
                        "total_llm_calls": sum(r["llm_calls"] for r in run_rows),
                        "total_review_calls": sum(r["review_calls"] for r in run_rows),
                        "cache_hits": sum(r["cache_hits"] for r in run_rows)})
    return summary, by_task


def attempt_summary(selected):
    complete = read(SOURCE / "runs_all_attempts.jsonl", "jsonl")
    partial = read(SOURCE / "partial_attempts.jsonl", "jsonl")
    manifest = read(SOURCE / "attempt_manifest.csv", "csv")
    recorded = read(SOURCE / "attempt_accounting.json")
    selected_ids = {r["run_id"] for r in selected}
    assert {r["run_id"] for r in manifest if r["selected_run"] == "1"} == selected_ids
    assert sum(r["selected_run"] == "1" for r in manifest) == len(selected_ids)
    assert len(complete) == recorded["completed_attempts"] == 210
    assert len(partial) == recorded["interrupted_partial_attempts"] == 2
    result = []
    for profile in ORDER:
        group = [r for r in complete if r["configuration"] == profile]
        errors = [r for r in group if any("402" in str(c.get("error", "")) or "Insufficient Balance" in str(c.get("error", ""))
                                       for t in r["turns"] for c in t.get("llm_trace", []))]
        final = [r for r in selected if r["configuration"] == profile]
        assert len(group) - len(errors) == len(final) == 36
        success = sum(r["objective_task_complete"] for r in final)
        result.append({"configuration": profile, "selected_runs": 36,
                       "billing_failed_attempts": len(errors), "complete_attempts_including_billing": len(group),
                       "partial_attempts": sum(r["configuration"] == profile for r in partial),
                       "objective_pass_all_complete_attempts": success,
                       "all_complete_attempts_rate": success / len(group),
                       "all_complete_attempts_tool_executions": sum(not c.get("cache_hit", False) for r in group for t in r["turns"] for c in t.get("tool_calls", [])),
                       "all_complete_attempts_llm_calls": sum(len(t.get("llm_trace", [])) for r in group for t in r["turns"]),
                       "all_complete_attempts_seconds": sum(r["seconds"] for r in group)})
    assert sum(r["billing_failed_attempts"] for r in result) == 66
    return result


def markdown(summary, attempts):
    lines = ["# Controller Ablation", "",
             "| Configuration | Objective task completion | Report traceability | Mean tool executions | Mean LLM calls | Median task time (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {TITLES[r['configuration']]} | {100*r['completion_rate']:.2f}% ({r['completed']}/36) | "
                     f"{100*r['traceability_rate']:.2f}% ({r['traceable']}/36) | {r['mean_tool_executions']:.2f} | "
                     f"{r['mean_llm_calls']:.2f} | {r['median_task_seconds']:.2f} |")
    lines += ["", "Each configuration runs the same 12 tasks three times. Objective completion covers execution and report evidence, not acoustic or natural-language answer accuracy. Content-based scoring accepts equivalent report layouts and field aliases; it is a post-hoc analysis. Source/range omissions remain failures. Calls are averaged within task and then across tasks. Time is the median of the 12 within-task medians, including answer review and report export.", "",
              "Four CPU workers shared one machine without explicit warm-up. Timing includes contention and initialization and is not an isolated latency benchmark.", "",
              "## Attempt accounting", "",
              "The balanced primary table uses the 144 selected slots after the recorded billing recovery. Only billing-affected and interrupted runs were replaced; task-quality failures remain. The original 66 billing-failed and two partial attempts are preserved. Primary runtime/call counts do not include the replaced infrastructure attempts or offline recharge waiting time.", "",
              "| Configuration | Selected slots | Billing failures | Partial attempts | Objective pass / all complete attempts |",
              "|---|---:|---:|---:|---:|"]
    for r in attempts:
        lines.append(f"| {TITLES[r['configuration']]} | 36 | {r['billing_failed_attempts']} | {r['partial_attempts']} | "
                     f"{r['objective_pass_all_complete_attempts']}/{r['complete_attempts_including_billing']} |")
    lines += ["", "## Scoring sensitivity", "",
              "The frozen scorer penalized canonical field-name/layout differences. The earlier diagnostic relaxed only top-level structure. The current content-based check also accepts the previously documented inner score aliases and equivalent interval placement, without repairing reports. All versions are retained in per_run.csv and summary.csv; the primary score must not be presented as preregistered.", "",
              "| Configuration | Frozen machine pass | Earlier layout-only pass | Current objective completion |",
              "|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {TITLES[r['configuration']]} | {r['frozen_machine_pass']}/36 | {r['earlier_layout_only_pass']}/36 | {r['completed']}/36 |")
    lines += ["", "No new inference, report repair, human scoring, paper edits or configuration changes were performed.", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    policy = read(OUT / "aggregation_protocol.json")
    protocol = read(SOURCE / "protocol.json")
    configs = {c: read(SOURCE / "configs" / (c + ".json")) for c in ORDER}
    baseline = {k: v for k, v in configs["full"].items() if k != "agent_features"}
    for c, config in configs.items():
        assert {k: v for k, v in config.items() if k != "agent_features"} == baseline, c
    tasks = {t["id"]: t for t in read(SOURCE / "tasks.json")}
    raw = read(SOURCE / "runs.jsonl", "jsonl")
    frozen = {r["run_id"]: r for r in read(SOURCE / "scores.csv", "csv")}
    diagnostic = {r["run_id"]: r for r in read(SOURCE / "diagnostic_scores_posthoc.csv", "csv")}
    assert len(raw) == len({r["run_id"] for r in raw}) == 144
    assert {r["run_id"] for r in raw} == set(frozen) == set(diagnostic)
    results = [inspect_run(tasks[r["task_id"]], r, frozen[r["run_id"]], diagnostic[r["run_id"]]) for r in raw]
    assert all(r["api_errors"] == 0 for r in results)
    summary, task_rows = aggregate(results)
    attempts = attempt_summary(results)
    # Compare with the pre-existing blinded audit only after independent recomputation.
    prior = read(ROOT / "results/labeled_evidence_audit_20261015/current_report_evidence_audit.json")
    mapping = read(SOURCE / "blind_mapping_private.csv", "csv")
    run_to_blind = {r["run_id"]: r["blind_id"] for r in mapping}
    by_blind = {r["blind_id"]: r for r in prior}
    for r in results:
        bid = run_to_blind[r["run_id"]]
        previous = by_blind[bid]
        assert bool(r["report_traceable"]) == (previous["report_source_complete"] and previous["report_interval_complete"])
        assert bool(r["report_core_match"]) == previous["report_core_values_match"]
        r["blind_id"] = bid
    for path, original_hash in INPUTS.items():
        assert digest(ROOT / path) == original_hash, f"Input changed: {path}"
    save_csv("summary.csv", summary)
    save_csv("per_task.csv", task_rows)
    save_csv("per_run.csv", results)
    save_csv("attempt_accounting.csv", attempts)
    save("summary.json", {"protocol": policy, "summary": summary, "attempt_accounting": attempts})
    save("verification.json", {"runs": len(results), "tasks": len(tasks), "rows_per_config": 36,
                              "configuration_differences": {c: configs[c]["agent_features"] for c in ORDER},
                              "same_non_feature_configuration": True, "agreement_with_prior_blinded_provenance_audit": True,
                              "input_files_unchanged": True, "new_inference": False, "workers": protocol["workers"],
                              "script_sha256": digest(Path(__file__)), "input_sha256": INPUTS})
    (OUT / "comparison_table.md").write_text(markdown(summary, attempts), encoding="utf-8")
    print(json.dumps({"summary": summary, "attempt_accounting": attempts,
                      "failures": [{k: r[k] for k in ("run_id", "blind_id", "reasons")} for r in results if not r["objective_task_complete"]]}, indent=2))


if __name__ == "__main__":
    main()
