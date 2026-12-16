import json

def messageMerge(function_return, messages, structured=True, reuse=True):
    tool_response_text = "\n\n"
    for item in function_return:
        args = {
            key: value
            for key, value in item['args'].items()
            if key != "config"
        }
        tool_response_text += f"<FUNCTION>\n{item['name']}\n"
        if item.get('evidence_id'):
            tool_response_text += f"<EVIDENCE_ID> {item['evidence_id']}\n"
        if item.get('cache_hit'):
            tool_response_text += "<REUSED> Same cached result, not another independent inference.\n"
        tool_response_text += f"<ARGS>\n{json.dumps(args, ensure_ascii=False, indent=2)}\n"
        tool_response_text += f"<RETURN>\n{json.dumps(item['return'], ensure_ascii=False, indent=2)}\n"
        tool_response_text += "<RESULT>"
    # Keep authoritative runtime returns out of the model-authored assistant text.
    messages.append({
        "role": "user",
        "content": (
            tool_response_text + "\nContinue the original request using these runtime tool results. " +
            ("For report export pass evidence_ids from the results, never rewrite analysis_result. " if structured else
             "For report export copy the actual tool outputs from conversation history into analysis_result. ") +
            "If a requested operation remains unfinished, call the remaining tool "
            "using the required tool-call format. " +
            ("" if not structured else ("Reuse successful evidence already returned for the same file and interval; do not repeat analysis merely to export it. " if reuse else
             "Result reuse is disabled. Execute fresh analysis for every newly requested analysis or export. ")) +
            "Only when the request is complete, answer in clear natural "
            "language without raw JSON or tool-call tags. "
            "Do not over-explain implementation details such as "
            "model-loading details unless I ask. Summarize the "
            "key result first, then mention important evidence such as transcript "
            "text, emotion label, speaker score, timestamps, output path, or "
            "uncertainty when available. For emotion recognition, use a concise "
            "style: predicted label and uncalibrated model score, not a probability "
            "that the emotion is correct. A near-one score does not establish certainty. "
            "Use plain ASCII timestamp formatting such as 0.0-4.0 s. "
            "If the tool output includes public_summary or summary, use that as "
            "the main source and avoid exposing internal policy fields."
        ),
    })
