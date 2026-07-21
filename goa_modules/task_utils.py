import json
import re

from utils import last_boxed_only_string, remove_boxed


def _math_token_counter(text):
    tokens = re.findall(
        r"\\boxed|\\frac|sqrt|sin|cos|tan|log|ln|[a-zA-Z]+|-?\d+(?:\.\d+)?|[+\-*/^=<>()[\]{}]",
        str(text or "").lower(),
    )
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _strip_math_delimiters(text):
    text = str(text or "").strip()
    text = re.sub(r"^\\\(|\\\)$", "", text).strip()
    text = re.sub(r"^\\\[|\\\]$", "", text).strip()
    text = text.strip("$").strip()
    return text


def _extract_balanced_boxed(text):
    text = str(text or "")
    last_start = -1
    for marker in ("\\boxed", "\\fbox"):
        idx = text.rfind(marker)
        if idx > last_start:
            last_start = idx
    if last_start < 0:
        return None

    brace_start = text.find("{", last_start)
    if brace_start < 0:
        return None

    depth = 0
    for pos in range(brace_start, len(text)):
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1:pos].strip()
    return None


def normalize_math_answer(answer):
    answer = _strip_math_delimiters(answer)
    if not answer or answer.upper() == "N/A":
        return None

    boxed = _extract_balanced_boxed(answer)
    if boxed:
        answer = boxed

    answer = _strip_math_delimiters(answer)
    answer = re.sub(r"^(the\s+)?(final\s+)?answer\s*(is|=|:)\s*", "", answer, flags=re.IGNORECASE).strip()
    answer = re.sub(r"^therefore[,:\s]*", "", answer, flags=re.IGNORECASE).strip()
    answer = re.sub(r"^so[,:\s]*", "", answer, flags=re.IGNORECASE).strip()
    answer = answer.strip().rstrip(".。,;，")
    answer = _strip_math_delimiters(answer)
    if not answer or answer.upper() == "N/A":
        return None
    if not re.search(r"[0-9A-Za-z]", answer):
        return None
    if len(answer) > 160:
        return None
    return answer


def extract_math_final_answer(text):
    text = str(text or "")
    boxed = _extract_balanced_boxed(text)
    if boxed:
        normalized = normalize_math_answer(boxed)
        if normalized:
            return normalized

    json_answer_matches = re.findall(
        r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"',
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    for raw in reversed(json_answer_matches):
        try:
            raw = json.loads('"' + raw + '"')
        except Exception:
            pass
        normalized = normalize_math_answer(raw)
        if normalized:
            return normalized

    marker_patterns = [
        r"(?:the\s+)?(?:final\s+)?answer\s*(?:is|=|:)\s*([^\n]+)",
        r"(?:therefore|thus|so)\s*,?\s*(?:the\s+)?answer\s*(?:is|=|:)?\s*([^\n]+)",
    ]
    for pattern in marker_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        for raw in reversed(matches):
            raw = re.split(r"(?<!\\)[.。]\s+", raw.strip())[0]
            normalized = normalize_math_answer(raw)
            if normalized:
                return normalized

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines[-5:]):
        if len(line) > 120:
            continue
        normalized = normalize_math_answer(line)
        if normalized and not re.search(r"[a-zA-Z]{4,}", normalized):
            return normalized

    numeric_matches = re.findall(r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?", text)
    if numeric_matches:
        return numeric_matches[-1].replace(" ", "")
    return None


def ensure_math_boxed_final(response, fallback_answer=None):
    response = str(response or "").strip()
    answer = extract_math_final_answer(response)
    if answer is None:
        answer = normalize_math_answer(fallback_answer)
    if answer is None:
        return response, None

    boxed_line = f"The answer is \\boxed{{{answer}}}"
    if _extract_balanced_boxed(response):
        return response, answer
    if response:
        return response.rstrip() + "\n" + boxed_line, answer
    return boxed_line, answer
