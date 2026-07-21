import re
import numpy as np
from copy import deepcopy

CONFIDENCE_THRESHOLD = 0.1
LAST_GRAPH_DIAGNOSTICS = {}
TRACE_ROLE_BIAS = {
    "anchor": 0.40,
    "support": 0.30,
    "challenger": 0.30,
}

def get_last_graph_diagnostics():
    return deepcopy(LAST_GRAPH_DIAGNOSTICS)


def _safe_confidence(confidence, default=0.5):
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        return default
    if confidence < 0.0 or confidence > 1.0:
        return default
    return confidence


def _normalize_score_dict(score_dict, keys=None):
    if keys is None:
        keys = list(score_dict.keys())
    total = sum(max(float(score_dict.get(k, 0.0)), 0.0) for k in keys)
    if total <= 0:
        if not keys:
            return {}
        return {k: 1.0 / len(keys) for k in keys}
    return {k: max(float(score_dict.get(k, 0.0)), 0.0) / total for k in keys}


def _answers_disagree(answer_i, answer_j):
    if answer_i is None or answer_j is None:
        return 0.0
    answer_i = str(answer_i).strip().upper()
    answer_j = str(answer_j).strip().upper()
    if not answer_i or not answer_j:
        return 0.0
    return 1.0 if answer_i != answer_j else 0.0


def _parse_choice_answer(text, num_choice=4):
    if text is None or num_choice <= 0:
        return None
    labels = "".join(_choice_labels(num_choice))
    text = str(text)
    case_insensitive_patterns = [
        rf'"answer"\s*:\s*"([{labels.lower()}{labels}])"',
        rf"\banswer\s+is\s*\(?([{labels.lower()}{labels}])\)?",
        rf"\bfinal\s+answer\s*[:：]?\s*\(?([{labels.lower()}{labels}])\)?",
    ]
    for pattern in case_insensitive_patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return str(matches[-1]).upper()
    # Keep the broad standalone fallback case-sensitive to avoid matching
    # ordinary lowercase English articles such as "a".
    case_sensitive_patterns = [
        rf"\(([{labels}])\)",
        rf"\b([{labels}])\b",
    ]
    for pattern in case_sensitive_patterns:
        matches = re.findall(pattern, text)
        if matches:
            return str(matches[-1]).upper()
    return None


def _token_counter(text):
    tokens = re.findall(r"[a-zA-Z0-9_]+", str(text or "").lower())
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _code_token_counter(text):
    tokens = re.findall(
        r"def|return|for|while|if|elif|else|try|except|with|lambda|import|from|class|"
        r"[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|//|\*\*|[+\-*/%=<>()[\]{}:,.]",
        str(text or "").lower(),
    )
    counts = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _cosine_counter(counter_a, counter_b):
    if not counter_a or not counter_b:
        return 0.0
    common = set(counter_a) & set(counter_b)
    dot = sum(counter_a[token] * counter_b[token] for token in common)
    norm_a = float(np.sqrt(sum(value * value for value in counter_a.values())))
    norm_b = float(np.sqrt(sum(value * value for value in counter_b.values())))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _pairwise_text_consistency(responses):
    if len(responses) <= 1:
        return 0.5
    counters = [_token_counter(response) for response in responses]
    sims = []
    for i in range(len(counters)):
        for j in range(i + 1, len(counters)):
            sims.append(_cosine_counter(counters[i], counters[j]))
    return float(np.mean(sims)) if sims else 0.5


def _graph_centrality_scores(nodes, source_edges=None, target_edges=None, score_dict=None):
    source_edges = source_edges or {}
    target_edges = target_edges or {}
    score_dict = score_dict or {}
    raw_scores = {}
    for node in nodes:
        in_score = sum(float(score_dict.get(src, 0.0)) for src in target_edges.get(node, []))
        out_score = sum(float(score_dict.get(tgt, 0.0)) for tgt in source_edges.get(node, []))
        self_score = float(score_dict.get(node, 0.0))
        raw_scores[node] = 0.55 * in_score + 0.25 * out_score + 0.20 * self_score
    return _normalize_score_dict(raw_scores, keys=nodes)


def _rank_diversity_score(node, weights=None, confidences=None, answers=None, node_reliability=None):
    weights = weights or {}
    confidences = confidences or {}
    answers = answers or {}
    node_reliability = node_reliability or {}
    weight = float(weights.get(node, 0.0))
    conf = _safe_confidence(confidences.get(node, 0.5), default=0.5)
    reliability = float(node_reliability.get(node, weight * conf))
    answer = str(answers.get(node, "")).strip().upper()
    diversity = 0.0 if answer in {"", "N/A"} else 1.0
    return 0.45 * reliability + 0.35 * weight + 0.20 * conf + 0.10 * diversity


def _choice_labels(num_choice=4):
    return [chr(65 + idx) for idx in range(max(1, int(num_choice)))]
