import json
import re
from typing import Any


def clean_generated_json(raw_text: str) -> str:
    text = raw_text.strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start:end + 1]

    while ",," in text:
        text = text.replace(",,", ",")

    text = re.sub(r",\s*}", "}", text)
    text = re.sub(r",\s*]", "]", text)

    result = []
    in_string = False
    escaped = False

    for ch in text:
        if ch == '"' and not escaped:
            in_string = not in_string
            result.append(ch)
            escaped = False
            continue

        if ch == "\\" and in_string and not escaped:
            result.append("\\\\")
            escaped = False
            continue

        result.append(ch)

        if ch == "\\" and not escaped:
            escaped = True
        else:
            escaped = False

    text = "".join(result)

    return text


def safe_load_generated_json(raw_text: str) -> Any:
    cleaned = clean_generated_json(raw_text)
    return json.loads(cleaned)
