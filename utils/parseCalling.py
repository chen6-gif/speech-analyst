import inspect
import json
import regex as re


def _extract_json_object(text: str, start: int):
    depth = 0
    in_string = False
    escape = False

    for index in range(start, len(text)):
        char = text[index]

        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1], index + 1

    return None, start


def extract_tool_calls(response):
    pattern = re.compile(r"<FUNCTION>\s*(\w+)\s*(?:</FUNCTION>\s*)?<ARGS>\s*", re.DOTALL | re.IGNORECASE)
    tool_calls = []
    cursor = 0
    while match := pattern.search(response, cursor):
        tool_name = match.group(1)
        json_start = match.end()
        cursor = json_start
        # Arguments must immediately follow their own tag, not a later call.
        if json_start >= len(response) or response[json_start] != '{':
            continue

        args_str, json_end = _extract_json_object(response, json_start)
        if not args_str:
            break
        # Do not treat tag-like text inside a JSON string as another tool call.
        cursor = json_end

        try:
            args = json.loads(args_str)
            tool_calls.append({
                "name": tool_name,
                "args": args,
            })
        except Exception as exc:
            print(f"Parameter parsing failed for {tool_name}: {exc}")

    if tool_calls:
        return tool_calls

    # Fallback: parse DeepSeek native DSML tool-call blocks if emitted instead of <FUNCTION>/<ARGS>.
    invoke_re = re.compile(r'<[｜|]{0,2}DSML[｜|]{0,2}\s*invoke\s+name="(\w+)"\s*>(.*?)</[｜|]{0,2}DSML[｜|]{0,2}\s*invoke>', re.DOTALL)
    param_re = re.compile(r'<[｜|]{0,2}DSML[｜|]{0,2}\s*parameter\s+name="(\w+)"(?:\s+string="(true|false)")?\s*>(.*?)</[｜|]{0,2}DSML[｜|]{0,2}\s*parameter>', re.DOTALL)
    for inv in invoke_re.finditer(response):
        tool_name = inv.group(1)
        body = inv.group(2)
        params = {}
        for pm in param_re.finditer(body):
            pname, is_str, raw_val = pm.group(1), pm.group(2), pm.group(3).strip()
            if is_str == "false":
                try:
                    val = json.loads(raw_val)
                except Exception:
                    val = raw_val
            else:
                val = raw_val
            if pname == "args" and isinstance(val, dict):
                params.update(val)
            else:
                params[pname] = val
        if params or not body.strip():
            tool_calls.append({"name": tool_name, "args": params})

    return tool_calls


def has_config_parameter(func):
    return "config" in inspect.signature(func).parameters
