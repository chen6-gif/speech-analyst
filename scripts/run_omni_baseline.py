"""End-to-end Audio/Omni LLM baseline evaluator (e.g., Qwen3-Omni / Qwen2.5-Omni via DashScope).

Evaluates an end-to-end Omni model on the exact same scope-change or multi-turn
tasks using OpenAI-compatible multimodal audio inputs (`input_audio`), measuring
workflow completion, JSON schema fidelity, source/interval traceability, latency,
and token usage against SpeechAnalyst.
"""
import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean, median

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_agent_ablation import csv_save, save

DEFAULT_TASKS = ROOT / "results" / "scope_change_eval_20261019" / "tasks.json"
DEFAULT_OUT = ROOT / "results" / "icme_omni_baseline_v1"

SYSTEM_PROMPT = (
    "You are an interactive speech analysis assistant. You receive audio clips "
    "and multi-turn natural-language analysis requests (transcription, emotion "
    "recognition, speaker comparison, and JSON report export). "
    "When asked to export a JSON report, return a valid JSON object containing "
    "the requested analysis fields (transcription, emotion, speaker_comparison) "
    "and an `evidence_sources` object listing exact source file paths, reference "
    "paths, and numeric [start, end] intervals analyzed. Do not invent unavailable "
    "recordings or unprovided speaker references."
)

_AUDIO_PATH_RE = re.compile(r"(?:[A-Za-z]:)?[^\s\"',;)]+\.wav", re.IGNORECASE)


def encode_wav_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def extract_referenced_wavs(text: str) -> list[Path]:
    found = []
    seen = set()
    for match in _AUDIO_PATH_RE.finditer(text):
        p = Path(match.group(0))
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            found.append(p)
    return found


def extract_json_object(text: str) -> dict | None:
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(candidate[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def check_omni_report(report: dict | None, expected_fields: dict) -> dict:
    """Check whether the Omni JSON output covers required fields and explicit source bindings."""
    if not isinstance(report, dict):
        return {"valid_json": False, "fields_present": False, "traceable": False, "issues": ["invalid_or_missing_json"]}

    issues = []
    raw_lower = json.dumps(report, ensure_ascii=False).lower()
    sources = report.get("evidence_sources") or report.get("sources") or {}
    sources_str = json.dumps(sources, ensure_ascii=False).lower()

    fields_ok = True
    trace_ok = True
    for field_name, spec in expected_fields.items():
        if field_name not in report or report[field_name] in (None, "", {}, []):
            fields_ok = False
            issues.append(f"missing_field:{field_name}")
        args = spec.get("args", {})
        for path_key in ("audio_path", "reference_audio", "candidate_audio"):
            if path_key in args:
                basename = Path(args[path_key]).name.lower()
                if basename not in sources_str and basename not in raw_lower:
                    trace_ok = False
                    issues.append(f"missing_source:{field_name}:{basename}")
        if "start" in args and "end" in args:
            s_val, e_val = str(args["start"]), str(args["end"])
            if s_val not in raw_lower or e_val not in raw_lower:
                trace_ok = False
                issues.append(f"missing_interval:{field_name}:{s_val}-{e_val}")

    return {
        "valid_json": True,
        "fields_present": fields_ok,
        "traceable": bool(fields_ok and trace_ok),
        "issues": issues,
    }


def run_omni(
    tasks_path: Path,
    out: Path,
    model: str,
    api_key: str,
    base_url: str,
    limit: int | None = None,
):
    out.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    if limit is not None:
        tasks = tasks[:limit]

    client = OpenAI(api_key=api_key, base_url=base_url)
    runs_path = out / "runs.jsonl"
    reports_dir = out / "reports"
    reports_dir.mkdir(exist_ok=True)

    rows = []
    for task in tasks:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        attached_paths = set()
        total_s = 0.0
        prompt_t = completion_t = 0
        turns_log = []
        last_reply = ""
        error_msg = None

        for t_idx, turn in enumerate(task["turns"], start=1):
            req = turn["request"].replace("{REPORT}", f"{task['id']}_report.json")
            content = [{"type": "text", "text": req}]
            for wav_path in extract_referenced_wavs(req):
                key = str(wav_path.resolve())
                if key not in attached_paths:
                    attached_paths.add(key)
                    content.append({
                        "type": "input_audio",
                        "input_audio": {
                            "data": f"data:audio/wav;base64,{encode_wav_base64(wav_path)}",
                            "format": "wav",
                        },
                    })
            messages.append({"role": "user", "content": content})

            started = time.perf_counter()
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                    timeout=90,
                )
                elapsed = time.perf_counter() - started
                reply = resp.choices[0].message.content or ""
                usage = resp.usage
                if usage:
                    prompt_t += int(getattr(usage, "prompt_tokens", 0) or 0)
                    completion_t += int(getattr(usage, "completion_tokens", 0) or 0)
            except Exception as exc:
                elapsed = time.perf_counter() - started
                error_msg = f"turn_{t_idx}:{type(exc).__name__}:{exc}"
                reply = ""
                total_s += elapsed
                turns_log.append({"turn": t_idx, "error": error_msg, "seconds": round(elapsed, 3)})
                break

            total_s += elapsed
            last_reply = reply
            messages.append({"role": "assistant", "content": reply})
            turns_log.append({"turn": t_idx, "seconds": round(elapsed, 3), "reply_preview": reply[:240]})

        parsed = extract_json_object(last_reply)
        if parsed is not None:
            save(reports_dir / f"{task['id']}.json", parsed)
        ev = check_omni_report(parsed, task.get("report_fields", {}))

        rec = {
            "model": model,
            "task_id": task["id"],
            "group": task.get("group") or task.get("family", "unknown"),
            "error": error_msg,
            "valid_json": ev["valid_json"],
            "fields_present": ev["fields_present"],
            "traceable": ev["traceable"],
            "issues": ev["issues"],
            "llm_calls": len(turns_log),
            "total_s": round(total_s, 3),
            "prompt_tokens": prompt_t,
            "completion_tokens": completion_t,
            "turns": turns_log,
        }
        with runs_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
        row = {k: v for k, v in rec.items() if k not in ("turns", "issues")}
        row["issues"] = "; ".join(rec["issues"])
        rows.append(row)
        print(
            f"[{model}] {task['id']}: json={ev['valid_json']} fields={ev['fields_present']} "
            f"trace={ev['traceable']} time={total_s:.1f}s",
            flush=True,
        )

    csv_save(out / "scores.csv", rows)
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    summary = []
    for grp, items in by_group.items():
        n = len(items)
        summary.append({
            "model": model,
            "group": grp,
            "runs": n,
            "valid_json": f"{sum(x['valid_json'] for x in items)}/{n}",
            "fields_present": f"{sum(x['fields_present'] for x in items)}/{n}",
            "traceable": f"{sum(x['traceable'] for x in items)}/{n}",
            "mean_llm_calls": round(mean(x["llm_calls"] for x in items), 2),
            "median_total_s": round(median(x["total_s"] for x in items), 2),
            "mean_completion_tokens": round(mean(x["completion_tokens"] for x in items), 1),
        })
    save(out / "summary.json", summary)
    csv_save(out / "summary.csv", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end Omni LLM baseline on audio tasks.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=str, default=os.getenv("OMNI_MODEL", "qwen-omni-turbo"))
    parser.add_argument("--base-url", type=str, default=os.getenv("OMNI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    api_key = os.getenv("OMNI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise ValueError("Set OMNI_API_KEY or DASHSCOPE_API_KEY before running.")
    run_omni(args.tasks, args.out, args.model, api_key, args.base_url, args.limit)


if __name__ == "__main__":
    main()
