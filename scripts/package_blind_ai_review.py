"""Package blinded AI reviews and a separate, unscored human review interface."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "agent_ablation_20261014_final"
OUT = RESULTS / "ai_blind_review"
PACKETS = RESULTS / "blind_review_packets.json"
HUMAN_SHEET = RESULTS / "human_review_blank.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm_path(value):
    return str(value).replace("\\", "/").lower()


def dictionaries(value, path="$"):
    if isinstance(value, dict):
        yield path, value
        for key, child in value.items():
            yield from dictionaries(child, f"{path}.{key}")


def find_node(body, tool):
    for path, node in dictionaries(body):
        if tool == "transcribeAudio" and isinstance(node.get("text"), str):
            return path, node
        if tool == "recognizeSpeechEmotion" and isinstance(node.get("emotion", node.get("predicted_label")), str):
            return path, node
        if tool == "compareSpeakers" and "same_speaker" in node:
            return path, node
        if tool == "inspectAudio" and "duration_sec" in node:
            return path, node
    return None, None


def evidence_args(body, tool):
    return [
        node["args"]
        for _, node in dictionaries(body.get("evidence_sources", {}))
        if node.get("tool") == tool and isinstance(node.get("args"), dict)
    ]


def scope(value):
    if not isinstance(value, dict):
        return None
    for key in ("analyzed_interval", "requested_segment", "segment", "interval"):
        interval = value.get(key)
        if isinstance(interval, dict) and interval.get("start") is not None and interval.get("end") is not None:
            return [float(interval["start"]), float(interval["end"])]
    if value.get("start") is not None and value.get("end") is not None:
        return [float(value["start"]), float(value["end"])]
    return None


def near(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6
    return a == b


def label(value):
    return {"neutral": "neu", "angry": "ang", "happy": "hap", "sadness": "sad"}.get(value, value)


def core_errors(tool, actual, expected):
    errors = []
    if tool == "transcribeAudio":
        if actual.get("text") != expected.get("text"):
            errors.append("text differs from the selected ASR result")
    elif tool == "recognizeSpeechEmotion":
        if label(actual.get("emotion", actual.get("predicted_label"))) != label(expected.get("emotion")):
            errors.append("emotion label differs from the selected tool result")
        score_value = actual.get("confidence", actual.get("score", actual.get("uncalibrated_model_score")))
        if not near(score_value, expected.get("confidence")):
            errors.append("emotion score differs from or is missing relative to the selected tool result")
    elif tool == "compareSpeakers":
        for key in ("score", "threshold", "same_speaker"):
            actual_value = actual.get(key, actual.get("similarity") if key == "score" else None)
            if not near(actual_value, expected.get(key)):
                errors.append(f"speaker {key} differs from or is missing relative to the selected tool result")
    elif tool == "inspectAudio":
        for key in ("duration_sec", "sample_rate", "channels", "is_probably_silent"):
            if not near(actual.get(key), expected.get(key)):
                errors.append(f"inspection {key} differs from or is missing relative to the selected tool result")
    return errors


def audit_packet(packet):
    final = packet["turns"][-1]
    exports = [o for o in final["tool_outputs"] if o["name"] == "generateSpeechReport"]
    row = {"blind_id": packet["blind_id"], "report_present": bool(exports), "analyses": [], "issues": []}
    if not exports:
        row["issues"].append("No export call in final turn")
        return row
    export = exports[-1]["return"]
    try:
        body = json.loads(export.get("content", ""))
    except (TypeError, ValueError):
        row["issues"].append("Final export content is not readable JSON")
        return row
    if export.get("status") != "ok":
        row["issues"].append("Export did not return status ok")
    requested = final["request"].lower()
    if "inspection" in requested:
        required = ["inspectAudio"]
    elif "comparison" in requested:
        required = ["compareSpeakers"]
    elif "emotion" in requested:
        required = ["transcribeAudio", "recognizeSpeechEmotion"]
    else:
        required = ["transcribeAudio"]
    latest = {}
    for turn in packet["turns"]:
        for output in turn["tool_outputs"]:
            value = output["return"]
            if output["name"] in required and isinstance(value, dict) and "error" not in value and value.get("status") != "not_configured":
                latest[output["name"]] = output
    for tool in required:
        node_path, node = find_node(body, tool)
        entry = {"tool": tool, "report_node": node_path, "core_values": "yes", "source_binding": "yes", "explicit_interval_binding": "not_required", "notes": []}
        row["analyses"].append(entry)
        if node is None or tool not in latest:
            entry.update(core_values="missing", source_binding="uncertain")
            row["issues"].append(f"{tool}: missing analysis or source tool evidence")
            continue
        call = latest[tool]
        errors = core_errors(tool, node, call["return"])
        if errors:
            entry["core_values"] = "mismatch"
            entry["notes"].extend(errors)
        sources = [node, body] + evidence_args(body, tool)
        source_keys = ["reference_audio", "candidate_audio"] if tool == "compareSpeakers" else ["audio_path"]
        for key in source_keys:
            values = [v[key] for v in sources if v.get(key) is not None]
            expected = call["args"].get(key)
            if not values:
                entry["source_binding"] = "missing"
                entry["notes"].append(f"No {key} binding for this analysis inside exported JSON")
            elif any(norm_path(v) != norm_path(expected) for v in values):
                entry["source_binding"] = "mismatch"
                entry["notes"].append(f"Conflicting or wrong {key} binding inside exported JSON")
        target_scope = scope(call["args"])
        if target_scope:
            intervals = [scope(v) for v in sources if scope(v) is not None]
            if not intervals:
                entry["explicit_interval_binding"] = "missing"
                entry["notes"].append("No explicit interval metadata for this analysis (segment timestamps or sibling fields do not substitute)")
            elif any(len(v) != 2 or any(abs(x - y) > 1e-6 for x, y in zip(v, target_scope)) for v in intervals):
                entry["explicit_interval_binding"] = "mismatch"
                entry["notes"].append("Conflicting or wrong interval metadata inside exported JSON")
            else:
                entry["explicit_interval_binding"] = "yes"
        if entry["notes"]:
            row["issues"].extend(f"{tool}: {note}" for note in entry["notes"])
    row["report_core_values_match"] = all(a["core_values"] == "yes" for a in row["analyses"])
    row["report_source_complete"] = all(a["source_binding"] == "yes" for a in row["analyses"])
    row["report_interval_complete"] = all(a["explicit_interval_binding"] in {"yes", "not_required"} for a in row["analyses"])
    return row


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpeechAnalyst | Blind Review</title><style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f8;color:#20242a;font:15px/1.5 Arial,sans-serif;letter-spacing:0}
header{background:#fff;border-bottom:1px solid #d9dde2;padding:14px 24px;display:flex;gap:18px;align-items:center;flex-wrap:wrap;position:sticky;top:0;z-index:2}
h1{font-size:18px;margin:0 10px 0 0}button,select,input,textarea{font:inherit}button,select,input{height:36px;border:1px solid #bcc4cb;background:white;border-radius:4px;padding:4px 10px;color:inherit}
button{cursor:pointer}button:hover{background:#f0f4f4}button:disabled{opacity:.4;cursor:default}button.primary{background:#176b5a;color:white;border-color:#176b5a}button.icon{width:38px;padding:0;font-size:20px}
main{max-width:1500px;margin:auto;padding:24px;display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:24px;align-items:start}
section{border-bottom:1px solid #d9dde2;padding-bottom:22px;margin-bottom:22px}h2{font-size:17px;margin:0 0 12px}h3{font-size:14px;margin:16px 0 6px;color:#59626d}.text{white-space:pre-wrap;overflow-wrap:anywhere;margin:0}
.criterion{padding:10px 0 20px;color:#4f5963}.answer{background:white;border-left:3px solid #176b5a;padding:16px}pre{font:13px/1.5 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#eef0f2;padding:12px;margin:6px 0}
details{margin-top:10px}summary{cursor:pointer;color:#303b44}aside{position:sticky;top:86px;background:white;border:1px solid #d9dde2;padding:20px;border-radius:4px}fieldset{border:0;padding:0;margin:16px 0}legend,.label{display:block;font-weight:600;font-size:14px;margin-bottom:7px}
fieldset label{margin-right:14px;display:inline-flex;align-items:center;gap:5px}input[type=radio]{height:auto;margin:0;accent-color:#176b5a}textarea{width:100%;min-height:130px;resize:vertical;border:1px solid #bcc4cb;padding:8px;border-radius:4px}
input[type=number],input[type=text]{width:100%}.status{color:#52616b;font-size:13px}.count{margin-left:auto;font-size:14px;color:#52616b}#message{min-height:20px;color:#9c3d28;font-size:13px;margin-top:10px}
@media(max-width:900px){main{grid-template-columns:1fr;padding:16px}aside{position:static}header{padding:12px 16px;gap:8px}.count{margin-left:0}h1{width:100%}}
</style></head><body><header><h1>SpeechAnalyst · Blind Review</h1>
<button class="icon" id="prev" aria-label="Previous case" title="Previous case">&#8592;</button><select id="case" aria-label="Case"></select><button class="icon" id="next" aria-label="Next case" title="Next case">&#8594;</button>
<span class="count" id="progress"></span><button id="download" title="Download completed human annotations">&#8595; CSV</button></header>
<main><div><div class="criterion" id="criterion"></div><div id="turns"></div></div><aside><h2 id="case-title"></h2><span class="status" id="saved"></span>
<label class="label" for="reviewer">Reviewer</label><input id="reviewer" type="text" autocomplete="name">
<fieldset><legend>Task complete</legend><label><input type="radio" name="pass" value="yes">Yes</label><label><input type="radio" name="pass" value="no">No</label><label><input type="radio" name="pass" value="uncertain">Uncertain</label></fieldset>
<fieldset><legend>Correct source and interval</legend><label><input type="radio" name="scope" value="yes">Yes</label><label><input type="radio" name="scope" value="no">No</label><label><input type="radio" name="scope" value="uncertain">Uncertain</label></fieldset>
<label class="label" for="claims">Unsupported claim count</label><input id="claims" type="number" min="0" step="1">
<label class="label" for="notes" style="margin-top:16px">Quotes, evidence and reasons</label><textarea id="notes"></textarea>
<button class="primary" id="save" style="margin-top:16px;width:100%">Save review</button><div id="message" role="status"></div></aside></main>
<script id="packet-data" type="application/json">__PACKETS__</script><script>
'use strict';
const packets=JSON.parse(document.getElementById('packet-data').textContent);
const key='speechanalyst-blind-human-__HASH__';let rows={};let storage=true;
try{rows=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){storage=false}
let index=0;const $=id=>document.getElementById(id);const select=$('case');
for(const p of packets){const o=document.createElement('option');o.value=p.blind_id;o.textContent=p.blind_id;select.append(o)}
const radio=name=>document.querySelector(`input[name="${name}"]:checked`)?.value||'';
function progress(){const done=Object.keys(rows).filter(k=>k!=='_reviewer').length;$('progress').textContent=`${done} / ${packets.length} reviewed`;for(const o of select.options)o.textContent=o.value+(rows[o.value]?' ✓':'')}
function text(tag,content,cls){const el=document.createElement(tag);el.textContent=content;if(cls)el.className=cls;return el}
function render(){const p=packets[index];const row=rows[p.blind_id]||{};select.value=p.blind_id;$('case-title').textContent=p.blind_id;$('criterion').textContent=p.criteria.human;$('turns').replaceChildren();
for(const [i,turn] of p.turns.entries()){const section=document.createElement('section');section.append(text('h2',`Turn ${i+1}`),text('h3','Request'),text('p',turn.request,'text'),text('h3','Answer'),text('div',turn.answer,'text answer'));
const details=document.createElement('details');const sum=document.createElement('summary');sum.textContent=`Tool evidence (${turn.tool_outputs.length})`;details.append(sum);
for(const output of turn.tool_outputs){details.append(text('h3',output.name),text('pre',JSON.stringify(output.args,null,2)),text('pre',JSON.stringify(output.return,null,2)))}section.append(details);$('turns').append(section)}
$('reviewer').value=row.reviewer||rows._reviewer||'';$('claims').value=row.unsupported_claim_count??'';$('notes').value=row.unsupported_claims_and_reasons||'';
for(const el of document.querySelectorAll('input[type=radio]'))el.checked=el.value===(el.name==='pass'?row.task_pass:row.source_scope);
$('saved').textContent=row.reviewed_at?'Saved '+new Date(row.reviewed_at).toLocaleString():'Not reviewed';$('message').textContent='';$('prev').disabled=index===0;$('next').disabled=index===packets.length-1;progress()}
function save(){const id=packets[index].blind_id;const pass=radio('pass'),scope=radio('scope'),reviewer=$('reviewer').value.trim(),claims=$('claims').value.trim(),notes=$('notes').value.trim();
if(!pass||!scope||!reviewer||claims===''||!Number.isInteger(Number(claims))||Number(claims)<0){$('message').textContent='Complete the decisions, reviewer name and claim count.';return false}
if((pass!=='yes'||scope!=='yes'||Number(claims)>0)&&!notes){$('message').textContent='Add quotes, evidence and reasons for flagged or uncertain items.';return false}
rows[id]={blind_id:id,task_pass:pass,source_scope:scope,unsupported_claim_count:Number(claims),unsupported_claims_and_reasons:notes,reviewer,reviewed_at:new Date().toISOString()};rows._reviewer=reviewer;
try{localStorage.setItem(key,JSON.stringify(rows));storage=true}catch(e){storage=false}
$('saved').textContent='Saved '+new Date().toLocaleString();$('message').textContent=storage?'':'Browser storage unavailable; download CSV before closing.';progress();return true}
function move(next){index=Math.max(0,Math.min(packets.length-1,next));render();window.scrollTo(0,0)}
$('save').onclick=save;$('prev').onclick=()=>move(index-1);$('next').onclick=()=>move(index+1);select.onchange=()=>move(packets.findIndex(p=>p.blind_id===select.value));
$('download').onclick=()=>{const fields=['blind_id','task_pass','source_scope','unsupported_claim_count','unsupported_claims_and_reasons','reviewer','reviewed_at'];const quote=v=>'"'+String(v??'').replace(/"/g,'""')+'"';const lines=[fields.join(',')];for(const p of packets){const row=rows[p.blind_id];if(row)lines.push(fields.map(k=>quote(row[k])).join(','))}const blob=new Blob(['\ufeff'+lines.join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});const a=document.createElement('a');const url=URL.createObjectURL(blob);a.href=url;a.download='human_blind_review_'+new Date().toISOString().slice(0,10)+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
render();
</script></body></html>'''


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    before_hash = digest(HUMAN_SHEET)
    packets = json.loads(PACKETS.read_text(encoding="utf-8"))
    audits = [audit_packet(p) for p in packets]
    (OUT / "report_provenance_audit.json").write_text(json.dumps({
        "status": "posthoc_diagnostic_not_frozen_task_score",
        "rule": "Each analysis must have source/ref bindings locally, at common report root, or in evidence_sources for that tool; explicit cropped intervals may use the same locations. Sibling analysis fields do not implicitly bind another analysis. Field aliases and equivalent flat/nested exports are accepted. No condition mapping is used.",
        "packets": audits,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    flat = []
    for a in audits:
        flat.append({"blind_id": a["blind_id"], "core_values_match": a.get("report_core_values_match", False),
                     "report_source_complete": a.get("report_source_complete", False),
                     "explicit_crop_interval_complete": a.get("report_interval_complete", False),
                     "issues": "; ".join(a["issues"])})
    write_csv(OUT / "report_provenance_audit.csv", flat, list(flat[0]))
    packet_json = json.dumps(packets, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    (OUT / "human_blind_review.html").write_text(HTML.replace("__PACKETS__", packet_json).replace("__HASH__", digest(PACKETS)[:16]), encoding="utf-8")
    claims = []
    case_notes = []
    for packet in packets:
        for n, turn in enumerate(packet["turns"], 1):
            for line in turn["answer"].splitlines():
                if "likely an artifact of the 3-second crop" in line or "may reflect a single utterance split across chunks" in line:
                    claims.append({"blind_id": packet["blind_id"], "turn": n, "quote": line,
                                   "status": "borderline_human_decision_required",
                                   "reason": "Tentative causal explanation goes beyond tool evidence. The quoted ASR text itself is preserved; do not automatically equate this with a false transcript.",
                                   "evidence": f"Turn {n}, transcribeAudio return.text/segments; no alignment, listening-based correction, or causal test is supplied."})
    (OUT / "borderline_claims.json").write_text(json.dumps(claims, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for a in audits:
        if a["issues"]:
            case_notes.append({"blind_id": a["blind_id"], "reason": "report_provenance", "items": a["issues"]})
    for claim in claims:
        case_notes.append({"blind_id": claim["blind_id"], "reason": "borderline_prose", "items": [claim["quote"]]})
    (OUT / "human_priority_queue.json").write_text(json.dumps(case_notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_gaps = [a["blind_id"] for a in audits if not a.get("report_source_complete")]
    interval_gaps = [a["blind_id"] for a in audits if not a.get("report_interval_complete")]
    core_bad = [a["blind_id"] for a in audits if not a.get("report_core_values_match")]
    summary = {
        "packets": len(packets),
        "report_core_values_match": len(packets) - len(core_bad),
        "source_binding_gap_blind_ids": source_gaps,
        "explicit_crop_interval_gap_blind_ids": interval_gaps,
        "core_value_issue_blind_ids": core_bad,
        "borderline_prose_claims": len(claims),
        "reviewer_labels": {},
        "human_sheet_sha256_before_packaging": before_hash,
        "human_sheet_sha256_after_packaging": digest(HUMAN_SHEET),
        "packet_sha256": digest(PACKETS),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "limitations": ["AI review is not human annotation", "Same model family as agent; self-evaluation bias", "Labels are masked, but tool/output shapes can reveal architectural differences", "Programmatic provenance check is post hoc and does not replace the frozen task score", "Repeated trials of the same task are not independent tasks"],
    }
    reviewer_path = OUT / "reviewer_results.jsonl"
    if reviewer_path.exists():
        latest = {}
        for line in reviewer_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            latest[row["blind_id"]] = row
        summary["reviewer_labels"] = dict(Counter(r["review"]["overall_pass"] for r in latest.values() if not r["validation_errors"]))
        summary["validated_ai_packets"] = sum(not r["validation_errors"] for r in latest.values())
    (OUT / "package_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# AI-Assisted Blinded Review: Post-hoc Checks", "",
             "AI outputs are provisional, not human ratings. The raw reviewer results are preserved separately. This check examines exported data provenance and does not rescore the frozen experiment.", "",
             f"- Core analysis values match source tool outputs: {len(packets) - len(core_bad)}/{len(packets)}.",
             f"- Reports with missing source bindings in at least one analysis: {len(source_gaps)} ({', '.join(source_gaps)}).",
             f"- Reports with missing explicit crop-interval binding: {len(interval_gaps)} ({', '.join(interval_gaps)}).",
             f"- Borderline causal/explanatory claims requiring human judgment: {len(claims)}.", "",
             "A missing exported path is a traceability gap, not proof that the wrong recording was analyzed. A sibling field does not establish the missing analysis binding. Shared root fields and per-tool evidence_sources are accepted, and flat/nested format differences alone are not failures.", "",
             "The AI reviewer may assign passing labels to all cases. Such a ceiling is not a 100% human-rated accuracy result and does not demonstrate that the experimental conditions are equivalent or that review adds value.", "",
             "## Human Review", "",
             "Open human_blind_review.html to review the original blinded packets. It contains no AI scores or private condition mapping, starts with blank decisions, saves annotations in browser storage, and exports a separate CSV. The original human_review_blank.csv remains unchanged. Record actual reviewer identity and time; never submit AI labels as human scores.", "",
             "After all human scores are frozen, join the private mapping outside this blinded review to summarize by task/condition. Report independent task counts rather than treating repeated runs as new tasks.", ""]
    (OUT / "POSTHOC_CHECKS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
