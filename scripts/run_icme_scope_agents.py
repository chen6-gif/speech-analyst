"""Run Prompted ReAct and SpeechAnalyst (conditional review) on the 12 Scope-Change scenarios."""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from main import SpeechAgent
from scripts.run_agent_ablation import csv_save, sanitize, save
from scripts.summarize_document_qa import inspect_report

DEFAULT_TASKS = ROOT / "results" / "scope_change_eval_20261019" / "tasks.json"
DEFAULT_BASE_CONFIG = ROOT / "config" / "icme_strong_gpu.json"
DEFAULT_OUT = ROOT / "results" / "icme_scope_agents_v1"

OVERRIDES = {
    "prompted_ordinary": {
        "structured_evidence": False,
        "result_reuse": False,
        "answer_review": False,
        "common_report_schema": True,
        "provenance_prompt": True,
    },
    "speech_analyst_conditional": {
        "structured_evidence": True,
        "result_reuse": True,
        "answer_review": "conditional",
        "multi_item_report": True,
        "common_report_schema": True,
        "provenance_prompt": False,
    },
}


def run_scope(tasks_path: Path, base_cfg_path: Path, out: Path, profiles: list[str], api_key: str, base_url: str):
    out.mkdir(parents=True, exist_ok=True)
    reports_dir = out / "reports"
    reports_dir.mkdir(exist_ok=True)
    configs_dir = out / "configs"
    configs_dir.mkdir(exist_ok=True)

    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))

    runs_path = out / "runs.jsonl"
    if runs_path.exists():
        runs_path.unlink()

    rows = []
    for profile in profiles:
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("agent_features", {}).update(OVERRIDES[profile])
        cfg_path = configs_dir / f"{profile}.json"
        save(cfg_path, cfg)

        for task in tasks:
            agent = SpeechAgent(str(cfg_path), api_key=api_key, base_url=base_url)
            report_path = (reports_dir / f"{profile}__{task['id']}.json").resolve()
            if report_path.exists():
                report_path.unlink()

            all_calls = []
            all_llm = []
            plan_s = tool_s = rev_s = tot_s = 0.0
            err = None
            rev_turns = 0
            for t_idx, turn in enumerate(task["turns"], start=1):
                req = turn["request"].replace("{REPORT}", report_path.as_posix())
                try:
                    res = agent.run(req)
                except Exception as exc:
                    err = f"turn_{t_idx}:{type(exc).__name__}:{exc}"
                    break
                bd = res.get("latency_breakdown", {})
                plan_s += bd.get("llm_planning_s", 0.0)
                tool_s += bd.get("tool_execution_s", 0.0)
                rev_s += bd.get("answer_review_s", 0.0)
                tot_s += bd.get("total_s", 0.0)
                if (res.get("response_review") or {}).get("status") == "reviewed":
                    rev_turns += 1
                all_calls.extend(res.get("tool_calls", []))
                all_llm.extend(res.get("llm_trace", []))

            payload = None
            if report_path.exists():
                try:
                    payload = json.loads(report_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    payload = None
            if isinstance(payload, dict):
                field_results, rep_issues = inspect_report(task, payload, all_calls)
                val_ok = bool(field_results) and all(f.get("core_match") for f in field_results) and not rep_issues
                tr_ok = bool(field_results) and all(f.get("traceable") for f in field_results) and not rep_issues
                issues = list(rep_issues) + [f"{f['tool']}:{r}" for f in field_results for r in f.get("reasons", [])]
            else:
                val_ok = tr_ok = False
                issues = ["missing_or_invalid_report"]

            rec = {
                "profile": profile,
                "task_id": task["id"],
                "group": task["group"],
                "error": err,
                "value_match": val_ok,
                "traceable": tr_ok,
                "completed": bool(val_ok and tr_ok and not err),
                "issues": "; ".join(issues),
                "tool_executions": sum(1 for c in all_calls if not c.get("cache_hit")),
                "cache_hits": sum(1 for c in all_calls if c.get("cache_hit")),
                "llm_calls": len(all_llm),
                "review_triggered_turns": rev_turns,
                "llm_planning_s": round(plan_s, 3),
                "tool_execution_s": round(tool_s, 3),
                "answer_review_s": round(rev_s, 3),
                "total_s": round(tot_s, 3),
            }
            with runs_path.open("a", encoding="utf-8") as s:
                s.write(json.dumps(sanitize(rec), ensure_ascii=False) + "\n")
            rows.append(rec)
            print(
                f"[{profile}] {task['id']}: comp={rec['completed']} val={val_ok} trace={tr_ok} "
                f"tools={rec['tool_executions']} llm={rec['llm_calls']} time={tot_s:.1f}s",
                flush=True,
            )

    csv_save(out / "scores.csv", rows)
    summary = []
    for profile in profiles:
        p_rows = [r for r in rows if r["profile"] == profile]
        for grp in ("fixed", "interval", "reference", "recording", "ALL"):
            items = p_rows if grp == "ALL" else [r for r in p_rows if r["group"] == grp]
            n = len(items)
            if not n:
                continue
            summary.append({
                "profile": profile,
                "group": grp,
                "runs": n,
                "completed": f"{sum(x['completed'] for x in items)}/{n}",
                "value_match": f"{sum(x['value_match'] for x in items)}/{n}",
                "traceable": f"{sum(x['traceable'] for x in items)}/{n}",
                "mean_tools": round(mean(x["tool_executions"] for x in items), 2),
                "mean_llm": round(mean(x["llm_calls"] for x in items), 2),
                "mean_plan_s": round(mean(x["llm_planning_s"] for x in items), 2),
                "mean_tool_s": round(mean(x["tool_execution_s"] for x in items), 2),
                "mean_review_s": round(mean(x["answer_review_s"] for x in items), 2),
                "median_total_s": round(median(x["total_s"] for x in items), 2),
            })
    save(out / "summary.json", summary)
    csv_save(out / "summary.csv", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--profiles", nargs="+", default=["prompted_ordinary", "speech_analyst_conditional"])
    args = parser.parse_args()
    api_key = os.getenv("SPEECHAGENT_API_KEY")
    base_url = os.getenv("SPEECHAGENT_BASE_URL", "https://api.deepseek.com")
    if not api_key:
        raise ValueError("Set SPEECHAGENT_API_KEY first.")
    run_scope(args.tasks, args.base_config, args.out, args.profiles, api_key, base_url)


if __name__ == "__main__":
    main()
