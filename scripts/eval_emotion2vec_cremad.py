"""Evaluate local emotion2vec_plus_large on the 364-utterance 4-class CREMA-D benchmark."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.localModels.speech.emotion import SpeechEmotionModel

FOUR_CLASS = {"angry": "ang", "happy": "hap", "neutral": "neu", "sad": "sad"}


def main():
    base = ROOT / "datasets" / "crema_d_four_class_pilot"
    manifest = json.loads((base / "verified_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]

    model = SpeechEmotionModel(
        backend="emotion2vec_plus_large",
        model_id="iic/emotion2vec_plus_large",
        model_path=str(ROOT / "tools" / "localModels" / "speech" / "models" / "emotion2vec_plus_large"),
        device="cuda",
        allow_lightweight_mode=False,
    )

    started = time.perf_counter()
    correct_4class = 0
    correct_raw = 0
    tp = Counter()
    fp = Counter()
    fn = Counter()
    rows = []

    for rec in records:
        wav = base / rec["local_path"]
        out = model.classify_file(str(wav))
        probs = out.get("probabilities") or {}
        raw_pred = FOUR_CLASS.get((out.get("emotion") or "").lower(), "other")
        # Restrict argmax to the 4 target classes for fair 4-class comparison with IEMOCAP.
        four_scores = {short: float(probs.get(full, 0.0)) for full, short in FOUR_CLASS.items()}
        pred_4 = max(four_scores, key=four_scores.get)
        gold = rec["label"]
        if pred_4 == gold:
            correct_4class += 1
            tp[gold] += 1
        else:
            fp[pred_4] += 1
            fn[gold] += 1
        if raw_pred == gold:
            correct_raw += 1
        rows.append({"id": rec["id"], "gold": gold, "pred_4": pred_4, "raw_pred": raw_pred})

    elapsed = time.perf_counter() - started
    n = len(records)
    f1s = []
    recalls = []
    for cls in ("ang", "hap", "neu", "sad"):
        p = tp[cls] / max(tp[cls] + fp[cls], 1)
        r = tp[cls] / max(tp[cls] + fn[cls], 1)
        f1s.append(2 * p * r / max(p + r, 1e-12))
        recalls.append(r)

    summary = {
        "backend": "emotion2vec_plus_large",
        "device": "cuda",
        "n": n,
        "accuracy_4class": round(100.0 * correct_4class / n, 2),
        "accuracy_raw_9class": round(100.0 * correct_raw / n, 2),
        "macro_f1_4class": round(100.0 * sum(f1s) / 4.0, 2),
        "uar_4class": round(100.0 * sum(recalls) / 4.0, 2),
        "elapsed_s": round(elapsed, 2),
    }
    out_dir = ROOT / "results" / "icme_emotion2vec_cremad_v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "predictions.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
