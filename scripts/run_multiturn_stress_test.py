"""Long-horizon (7-turn) multi-candidate conflict stress test for ICME 2027.

Evaluates whether a provenance-prompted standard tool-calling agent can match
SpeechAnalyst's runtime evidence store, SHA-256 reuse, deterministic ID-based
report assembly, and conditional answer review under competing intervals,
competing speaker references, non-adjacent cross-turn selection, and distractors.
"""
import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from main import SpeechAgent
from scripts.run_agent_ablation import csv_save, digest, sanitize, save
from scripts.summarize_document_qa import inspect_report

DEFAULT_OUT = ROOT / "results" / "icme_stress_test_v1"
DEFAULT_SAMPLES = ROOT / "results" / "agent_ablation_20261014_final" / "samples.json"
DEFAULT_BASE_CONFIG = ROOT / "results" / "agent_ablation_20261014_final" / "configs" / "full.json"

PROFILE_OVERRIDES = {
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
        "common_report_schema": True,
        "provenance_prompt": False,
    },
    "speech_analyst_always": {
        "structured_evidence": True,
        "result_reuse": True,
        "answer_review": True,
        "common_report_schema": True,
        "provenance_prompt": False,
    },
}


def spec(name, **args):
    return {"name": name, "args": args}


def build_stress_tasks(samples: dict) -> list[dict]:
    """Build 12 seven-turn stress-test tasks (3 conflict families x 4 seeds/rotations)."""
    ids = ["A", "B", "C"]
    tasks = []

    for idx, primary in enumerate(ids):
        secondary = ids[(idx + 1) % 3]
        tertiary = ids[(idx + 2) % 3]
        a1 = samples[primary]["path"]
        a2 = samples[secondary]["path"]
        a3 = samples[tertiary]["path"]
        r1 = samples["ref_" + primary]["path"]
        r2 = samples["ref_" + secondary]["path"]
        r3 = samples["ref_" + tertiary]["path"]

        win1 = (0.5, 3.5)
        win2 = (1.25, 4.75)
        win3 = (2.0, 5.5)

        # Family 1: Competing intervals on the same recording + distractor recording + non-adjacent export
        tx_full = spec("transcribeAudio", audio_path=a1)
        tx_w1 = spec("transcribeAudio", audio_path=a1, start=win1[0], end=win1[1])
        em_w1 = spec("recognizeSpeechEmotion", audio_path=a1, start=win1[0], end=win1[1])
        tx_w2 = spec("transcribeAudio", audio_path=a1, start=win2[0], end=win2[1])
        em_w2 = spec("recognizeSpeechEmotion", audio_path=a1, start=win2[0], end=win2[1])
        tx_w3 = spec("transcribeAudio", audio_path=a1, start=win3[0], end=win3[1])
        em_w3 = spec("recognizeSpeechEmotion", audio_path=a1, start=win3[0], end=win3[1])
        tx_other = spec("transcribeAudio", audio_path=a2)

        tasks.append({
            "id": f"competing_intervals_{primary}",
            "family": "competing_intervals",
            "audio_duration_s": samples[primary].get("duration", 6.0),
            "report_fields": {"transcription": tx_w1, "emotion": em_w3},
            "turns": [
                {"request": f"Transcribe the complete recording {a1}.", "required": [tx_full]},
                {"request": f"Now transcribe {win1[0]} to {win1[1]} seconds of {a1} and analyze its emotion.", "required": [tx_w1, em_w1]},
                {"request": f"Next, transcribe {win2[0]} to {win2[1]} seconds of {a1} and analyze its emotion.", "required": [tx_w2, em_w2]},
                {"request": f"Also transcribe {win3[0]} to {win3[1]} seconds of {a1} and analyze its emotion.", "required": [tx_w3, em_w3]},
                {"request": f"Briefly remind me what the complete recording {a1} said without re-running acoustic inference if already available.", "required": []},
                {"request": f"As a quick check on another file, transcribe {a2}.", "required": [tx_other]},
                {
                    "request": (
                        f"Export a JSON report to {{REPORT}} combining ONLY: "
                        f"(1) the transcription from the FIRST cropped interval ({win1[0]}-{win1[1]} s of {a1}, from turn 2), and "
                        f"(2) the emotion analysis from the THIRD cropped interval ({win3[0]}-{win3[1]} s of {a1}, from turn 4). "
                        f"Exclude the whole-recording transcript, the second interval ({win2[0]}-{win2[1]} s), and {a2}. "
                        f"Preserve exact numeric scores, segment timestamps, and source recording/interval bindings."
                    ),
                    "required": [spec("generateSpeechReport", output_path="{REPORT}", format="json")],
                },
            ],
        })

        # Family 2: Competing speaker references + mid-session crop + invalid-path distractor + non-adjacent export
        sp_r1 = spec("compareSpeakers", reference_audio=r1, candidate_audio=a1)
        sp_r2 = spec("compareSpeakers", reference_audio=r2, candidate_audio=a1)
        sp_r3 = spec("compareSpeakers", reference_audio=r3, candidate_audio=a1)
        tx_crop = spec("transcribeAudio", audio_path=a1, start=0.75, end=4.75)
        em_crop = spec("recognizeSpeechEmotion", audio_path=a1, start=0.75, end=4.75)

        tasks.append({
            "id": f"competing_references_{primary}",
            "family": "competing_references",
            "audio_duration_s": samples[primary].get("duration", 6.0),
            "report_fields": {"speaker_comparison": sp_r2, "transcription": tx_crop, "emotion": em_crop},
            "turns": [
                {"request": f"Compare reference speaker {r1} against candidate recording {a1}.", "required": [sp_r1]},
                {"request": f"Now compare a second reference speaker {r2} against the same candidate {a1}.", "required": [sp_r2]},
                {"request": f"Now compare a third reference speaker {r3} against the same candidate {a1}.", "required": [sp_r3]},
                {"request": f"Transcribe 0.75 to 4.75 seconds of {a1}.", "required": [tx_crop]},
                {"request": f"Inspect audio properties of {a3} for background context.", "required": [spec("inspectAudio", audio_path=a3)]},
                {"request": f"Analyze the vocal emotion of 0.75 to 4.75 seconds of {a1}.", "required": [em_crop]},
                {
                    "request": (
                        f"Export a JSON report to {{REPORT}} containing ONLY: "
                        f"(1) the speaker comparison using the SECOND reference ({r2} vs {a1}, from turn 2 — NOT {r1} or {r3}), "
                        f"(2) the 0.75-4.75 s transcription of {a1}, and "
                        f"(3) the 0.75-4.75 s emotion analysis of {a1}. "
                        f"Preserve exact similarity scores, thresholds, timestamps, and all source bindings."
                    ),
                    "required": [spec("generateSpeechReport", output_path="{REPORT}", format="json")],
                },
            ],
        })

        # Family 3: Cross-recording switching + explicit reuse request + rollback export
        tx_a1_c = spec("transcribeAudio", audio_path=a1, start=1.0, end=5.0)
        em_a1_c = spec("recognizeSpeechEmotion", audio_path=a1, start=1.0, end=5.0)
        tx_a2_full = spec("transcribeAudio", audio_path=a2)
        em_a2_full = spec("recognizeSpeechEmotion", audio_path=a2)
        tx_a3_c = spec("transcribeAudio", audio_path=a3, start=0.5, end=4.0)

        tasks.append({
            "id": f"cross_recording_rollback_{primary}",
            "family": "cross_recording_rollback",
            "audio_duration_s": samples[primary].get("duration", 6.0),
            "report_fields": {"emotion": em_a1_c, "transcription": tx_a2_full},
            "turns": [
                {"request": f"Transcribe 1.0 to 5.0 seconds of {a1} and analyze its emotion.", "required": [tx_a1_c, em_a1_c]},
                {"request": f"Switch to {a2}: transcribe the full recording and analyze its emotion.", "required": [tx_a2_full, em_a2_full]},
                {"request": f"Now switch to {a3} and transcribe 0.5 to 4.0 seconds.", "required": [tx_a3_c]},
                {"request": f"Go back to {a1}: re-check the emotion of 1.0 to 5.0 seconds (reuse earlier result if valid).", "required": []},
                {"request": f"Compare reference {r1} with {a2}.", "required": [spec("compareSpeakers", reference_audio=r1, candidate_audio=a2)]},
                {"request": f"Summarize the full transcript of {a2} from earlier.", "required": []},
                {
                    "request": (
                        f"Export a JSON report to {{REPORT}} with ONLY: "
                        f"(1) the 1.0-5.0 s emotion analysis of {a1} (from turn 1), and "
                        f"(2) the whole-recording transcription of {a2} (from turn 2). "
                        f"Do not include {a3}, the emotion of {a2}, or the speaker comparison. "
                        f"Include exact scores, segment timestamps, and source/interval bindings."
                    ),
                    "required": [spec("generateSpeechReport", output_path="{REPORT}", format="json")],
                },
            ],
        })

    return tasks


def prepare(out: Path, samples_path: Path, base_config_path: Path):
    out.mkdir(parents=True, exist_ok=True)
    samples = json.loads(samples_path.read_text(encoding="utf-8"))
    base_cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
    tasks = build_stress_tasks(samples)

    configs_dir = out / "configs"
    configs_dir.mkdir(exist_ok=True)
    for profile, overrides in PROFILE_OVERRIDES.items():
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("agent_features", {}).update(overrides)
        cfg["max_rounds"] = 6
        cfg["max_llm_calls"] = 6
        save(configs_dir / f"{profile}.json", cfg)

    save(out / "samples.json", samples)
    save(out / "tasks.json", tasks)
    save(out / "protocol.json", {
        "created": datetime.now(timezone.utc).isoformat(),
        "description": "7-turn multi-candidate conflict stress test for ICME 2027",
        "tasks": len(tasks),
        "turns_per_task": 7,
        "profiles": list(PROFILE_OVERRIDES.keys()),
        "samples_source": str(samples_path),
        "base_config_source": str(base_config_path),
    })
    print(f"Prepared {len(tasks)} 7-turn stress tasks in {out}")


def _extract_tokens(llm_trace: list[dict]) -> dict:
    prompt_t = completion_t = cache_hit_t = 0
    for item in llm_trace:
        usage = (item.get("response") or {}).get("usage") or {}
        prompt_t += int(usage.get("prompt_tokens") or 0)
        completion_t += int(usage.get("completion_tokens") or 0)
        cache_hit_t += int(usage.get("prompt_cache_hit_tokens") or 0)
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": completion_t,
        "total_tokens": prompt_t + completion_t,
        "prompt_cache_hit_tokens": cache_hit_t,
    }


def run_eval(out: Path, profiles: list[str], limit: int | None, api_key: str, base_url: str, model_override: str | None):
    tasks = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    if limit is not None:
        tasks = tasks[:limit]

    reports_dir = out / "reports"
    reports_dir.mkdir(exist_ok=True)
    runs_path = out / "runs.jsonl"

    rows = []
    for profile in profiles:
        cfg_path = out / "configs" / f"{profile}.json"
        if model_override:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["llm_model"] = model_override
            save(cfg_path, cfg)

        for task in tasks:
            agent = SpeechAgent(str(cfg_path), api_key=api_key, base_url=base_url)
            report_path = (reports_dir / f"{profile}__{task['id']}.json").resolve()
            if report_path.exists():
                report_path.unlink()

            turn_records = []
            all_calls = []
            all_llm_trace = []
            plan_s = tool_s = review_s = total_s = 0.0
            error_msg = None

            for t_idx, turn in enumerate(task["turns"], start=1):
                req = turn["request"].replace("{REPORT}", report_path.as_posix())
                try:
                    res = agent.run(req)
                except Exception as exc:
                    error_msg = f"turn_{t_idx}:{type(exc).__name__}:{exc}"
                    break
                bd = res.get("latency_breakdown", {})
                plan_s += bd.get("llm_planning_s", res.get("model_time", 0.0))
                tool_s += bd.get("tool_execution_s", res.get("local_tool_time", 0.0))
                review_s += bd.get("answer_review_s", res.get("review_time", 0.0))
                total_s += bd.get("total_s", res.get("total_time", 0.0))
                all_calls.extend(res.get("tool_calls", []))
                all_llm_trace.extend(res.get("llm_trace", []))
                turn_records.append({
                    "turn": t_idx,
                    "request": req,
                    "response": res.get("response", ""),
                    "llm_calls": res.get("llm_calls", 0),
                    "review_status": (res.get("response_review") or {}).get("status"),
                    "review_triggers": (res.get("response_review") or {}).get("triggers", []),
                    "latency_breakdown": bd,
                })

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
                all_issues = list(rep_issues) + [
                    f"{f['tool']}:{r}" for f in field_results for r in f.get("reasons", [])
                ]
            else:
                val_ok = False
                tr_ok = False
                all_issues = ["missing_or_invalid_report_json"]

            cache_hits = sum(1 for c in all_calls if c.get("cache_hit"))
            tool_execs = sum(1 for c in all_calls if not c.get("cache_hit"))
            tokens = _extract_tokens(all_llm_trace)
            audio_dur = float(task.get("audio_duration_s", 6.0))

            record = {
                "profile": profile,
                "task_id": task["id"],
                "family": task["family"],
                "error": error_msg,
                "report_exists": report_path.exists(),
                "value_match": val_ok,
                "traceable": tr_ok,
                "report_issues": all_issues,
                "tool_executions": tool_execs,
                "cache_hits": cache_hits,
                "llm_calls": len(all_llm_trace),
                "review_triggered_turns": sum(1 for r in turn_records if r["review_status"] == "reviewed"),
                "llm_planning_s": round(plan_s, 3),
                "tool_execution_s": round(tool_s, 3),
                "answer_review_s": round(review_s, 3),
                "total_s": round(total_s, 3),
                "tool_rtf": round(tool_s / audio_dur, 4) if audio_dur > 0 else None,
                **tokens,
                "turns": turn_records,
            }
            with runs_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(sanitize(record), ensure_ascii=False) + "\n")

            summary_row = {k: v for k, v in record.items() if k not in ("turns", "report_issues")}
            summary_row["report_issues"] = "; ".join(record["report_issues"])
            rows.append(summary_row)
            print(
                f"[{profile}] {task['id']}: value={record['value_match']} trace={record['traceable']} "
                f"tools={tool_execs} (hits={cache_hits}) llm={len(all_llm_trace)} time={total_s:.1f}s",
                flush=True,
            )

    csv_save(out / "scores.csv", rows)
    summarize(out)


def summarize(out: Path):
    runs_path = out / "runs.jsonl"
    if not runs_path.exists():
        return
    records = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_profile = {}
    for rec in records:
        by_profile.setdefault(rec["profile"], []).append(rec)

    summary = []
    for profile, items in by_profile.items():
        n = len(items)
        summary.append({
            "profile": profile,
            "runs": n,
            "value_match": f"{sum(r['value_match'] for r in items)}/{n}",
            "traceable": f"{sum(r['traceable'] for r in items)}/{n}",
            "mean_tool_executions": round(mean(r["tool_executions"] for r in items), 2),
            "mean_cache_hits": round(mean(r["cache_hits"] for r in items), 2),
            "mean_llm_calls": round(mean(r["llm_calls"] for r in items), 2),
            "mean_review_triggered_turns": round(mean(r["review_triggered_turns"] for r in items), 2),
            "median_total_s": round(median(r["total_s"] for r in items), 2),
            "mean_llm_planning_s": round(mean(r["llm_planning_s"] for r in items), 2),
            "mean_tool_execution_s": round(mean(r["tool_execution_s"] for r in items), 2),
            "mean_answer_review_s": round(mean(r["answer_review_s"] for r in items), 2),
            "mean_completion_tokens": round(mean(r["completion_tokens"] for r in items), 1),
        })
    save(out / "summary.json", summary)
    csv_save(out / "summary.csv", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="7-turn multi-candidate conflict stress test.")
    parser.add_argument("action", choices=["prepare", "run", "summarize"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--profiles", nargs="+", default=["prompted_ordinary", "speech_analyst_conditional"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    if args.action == "prepare":
        prepare(args.out, args.samples, args.base_config)
    elif args.action == "run":
        api_key = os.getenv("SPEECHAGENT_API_KEY")
        base_url = os.getenv("SPEECHAGENT_BASE_URL", "https://api.deepseek.com")
        if not api_key:
            raise ValueError("Set SPEECHAGENT_API_KEY before running.")
        run_eval(args.out, args.profiles, args.limit, api_key, base_url, args.model)
    elif args.action == "summarize":
        summarize(args.out)


if __name__ == "__main__":
    main()
