"""Summarize all verified Nov 2026 experiment assets and latency breakdowns for ICME 2027."""
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def load_json(rel: str):
    path = ROOT / rel
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def extract_ablation_latency_breakdown():
    runs_path = ROOT / "results" / "agent_ablation_20261014_final" / "runs.jsonl"
    if not runs_path.exists():
        return None
    by_profile = {}
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        profile = rec.get("configuration") or rec.get("profile")
        if not profile:
            continue
        turns = rec.get("turns") or []
        plan_s = sum(float(t.get("model_time") or 0.0) for t in turns)
        tool_s = sum(float(t.get("local_tool_time") or 0.0) for t in turns)
        review_s = sum(float(t.get("review_time") or 0.0) for t in turns)
        total_s = sum(float(t.get("total_time") or 0.0) for t in turns)
        by_profile.setdefault(profile, []).append({
            "plan_s": plan_s,
            "tool_s": tool_s,
            "review_s": review_s,
            "total_s": total_s,
        })
    summary = {}
    for profile, items in by_profile.items():
        m_plan = mean(x["plan_s"] for x in items)
        m_tool = mean(x["tool_s"] for x in items)
        m_rev = mean(x["review_s"] for x in items)
        m_tot = mean(x["total_s"] for x in items)
        summary[profile] = {
            "runs": len(items),
            "mean_llm_planning_s": round(m_plan, 2),
            "mean_tool_execution_s": round(m_tool, 2),
            "mean_answer_review_s": round(m_rev, 2),
            "mean_total_s": round(m_tot, 2),
            "median_total_s": round(median(x["total_s"] for x in items), 2),
            "pct_llm_planning": round(100.0 * m_plan / m_tot, 1) if m_tot else 0.0,
            "pct_tool_execution": round(100.0 * m_tool / m_tot, 1) if m_tot else 0.0,
            "pct_answer_review": round(100.0 * m_rev / m_tot, 1) if m_tot else 0.0,
        }
    return summary


def main():
    full120 = load_json("results/full_workflow_batches_20261112/paper_numbers.json")
    asr_turbo = load_json("results/asr_model_comparison_20261022/large-v3-turbo_summary.json")
    asr_distil = load_json("results/asr_model_comparison_20261022/distil-small.en_summary.json")
    speaker = load_json("results/speaker_backbone_chime_dev_20261108_v1/summary.json")
    answer_ev = load_json("results/answer_evidence_eval_20261019_v2/summary.json")
    latency = extract_ablation_latency_breakdown()

    speaker_compact = {}
    if speaker and "metrics" in speaker:
        for backbone, m in speaker["metrics"].items():
            conf = m.get("primary_confirmation") or {}
            all_conf = m.get("exploratory_all_speaker_confirmation") or {}
            speaker_compact[backbone] = {
                "threshold": round(float(m.get("threshold", 0.0)), 4),
                "non_overlap_s09_auc": round(float(conf.get("roc_auc", 0.0)), 4),
                "non_overlap_s09_eer": round(float(conf.get("eer", 0.0)), 4),
                "non_overlap_s09_recall": round(float(conf.get("target_recall", 0.0)), 4),
                "all_s09_auc": round(float(all_conf.get("roc_auc", 0.0)), 4),
                "all_s09_eer": round(float(all_conf.get("eer", 0.0)), 4),
            }

    inventory = {
        "full_120_tasks": full120,
        "asr_comparison": {
            "distil_small_en": (asr_distil or {}).get("metrics"),
            "large_v3_turbo": (asr_turbo or {}).get("metrics"),
        },
        "speaker_calibrated_s09": speaker_compact,
        "ablation_latency_breakdown": latency,
        "answer_evidence_eval_available": bool(answer_ev),
    }

    out_path = ROOT / "results" / "icme_inventory_summary.json"
    out_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(inventory, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
