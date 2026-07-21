import ast
import json
import re
import subprocess
import sys

from utils import generate_vllm, extract_human_eval_completion
from .common import (
    LAST_GRAPH_DIAGNOSTICS,
    _normalize_score_dict,
    _parse_choice_answer,
    _safe_confidence,
)
from .task_utils import extract_math_final_answer, normalize_math_answer


def graph_pooling(
    model,
    endpoint,
    refined_response,
    messages,
    weights=None,
    temperature=0.7,
    max_tokens=512,
    final_prompt='',
    seed=0,
    confidences=None,
):
    """
    Build a reference anchor by synthesizing post-communication responses.
    """
    try:
        response_parts = []
        if weights:
            for node, response in refined_response.items():
                weight = weights[node]
                if weight > 0.7:
                    header = f"Model {node} (high relevance):"
                elif weight > 0.4:
                    header = f"Model {node} (moderate relevance):"
                else:
                    header = f"Model {node} (low relevance):"
                response_parts.append(f"{header}\n{response}")
            debug_txt = "[Anchor Synthesis - Weighted] "
        else:
            for node, response in refined_response.items():
                response_parts.append(f"Model {node}:\n{response}")
            debug_txt = "[Anchor Synthesis] "

        input_responses = "\n\n".join(response_parts)
        question_text = str(messages[0]).replace("Question: ", "", 1).strip()
        prompt_content = (
            "Synthesize these model responses into one reference anchor answer.\n\n"
            f"Question: {question_text}\n\n"
            f"Model responses:\n{input_responses}\n\n"
            "Produce an accurate, coherent answer integrating the best insights. "
            "Be critical: some information may be incorrect.\n"
            f"{final_prompt}"
        )

        final_response, _, _, input_token_count, output_token_count = generate_vllm(
            model=model,
            endpoint=endpoint,
            messages=[{"role": "user", "content": prompt_content}],
            max_tokens=max_tokens,
            temperature=temperature,
            debug_txt=debug_txt,
            seed=seed,
        )
        return final_response, input_token_count, output_token_count
    except Exception as exc:
        print(f"Error in graph_pooling: {exc}")
        return None, 0, 0


def _lookup_by_node(mapping, node, default=None):
    if not mapping:
        return default
    if node in mapping:
        return mapping[node]
    node_str = str(node)
    if node_str in mapping:
        return mapping[node_str]
    try:
        node_int = int(node)
        if node_int in mapping:
            return mapping[node_int]
    except (TypeError, ValueError):
        pass
    return default


def _node_model_name(node, node_models=None):
    if node_models is None:
        return str(node)
    if isinstance(node_models, dict):
        return str(_lookup_by_node(node_models, node, node))
    try:
        return str(node_models[int(node)])
    except (TypeError, ValueError, IndexError):
        return str(node)


def _aggregation_task_family(task_type, num_choice=0):
    task_name = str(task_type or "").lower()
    if task_name == "human_eval":
        return "code"
    if task_name in {"math", "math_sampled", "aime24", "finqa"}:
        return "math"
    if num_choice and int(num_choice) > 0:
        return "choice"
    return "synthesis"


def _choice_model_prior(model_name, task_type=None):
    model_name = str(model_name or "").lower()
    task_type = str(task_type or "").lower()
    prior = 0.50
    if "gpqa" in task_type:
        if "mathstral" in model_name:
            prior = 0.62
        elif "biomedical" in model_name:
            prior = 0.58
        elif "qwen" in model_name and "coder" not in model_name:
            prior = 0.50
        elif "coder" in model_name:
            prior = 0.45
        elif "finance" in model_name or "saul" in model_name:
            prior = 0.43
    elif "medmcqa" in task_type:
        if "biomedical" in model_name:
            prior = 0.64
        elif "mathstral" in model_name:
            prior = 0.54
        elif "qwen" in model_name and "coder" not in model_name:
            prior = 0.48
        elif "finance" in model_name or "saul" in model_name or "coder" in model_name:
            prior = 0.43
    elif "mmlu" in task_type:
        if "mathstral" in model_name or ("qwen" in model_name and "coder" not in model_name):
            prior = 0.54
        elif "biomedical" in model_name or "saul" in model_name:
            prior = 0.51
        elif "coder" in model_name or "finance" in model_name:
            prior = 0.47
    return prior


def _truncate_for_prompt(text, limit=1800):
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def _load_json_object(text):
    text = str(text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def _parse_candidate_answer_by_family(text, task_family, num_choice=4):
    if task_family == "choice":
        parsed = _parse_choice_answer(text, num_choice=num_choice)
        return None if parsed is None else str(parsed)
    if task_family == "math":
        parsed = extract_math_final_answer(text)
        if parsed is None:
            parsed = normalize_math_answer(text)
        return None if parsed is None else str(parsed)
    return None


def _extract_human_eval_signature(question_text):
    match = re.search(
        r"^\s*def\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*(?:->\s*[^:]+)?\s*:",
        str(question_text or ""),
        flags=re.MULTILINE,
    )
    if not match:
        return None, None
    return match.group(1), match.group(0).strip()


def _balanced_literal_text(lines, start_index):
    text = lines[start_index].strip()
    opens = text.count("[") + text.count("(") + text.count("{")
    closes = text.count("]") + text.count(")") + text.count("}")
    index = start_index
    while opens > closes and index + 1 < len(lines):
        index += 1
        next_line = lines[index].strip()
        if next_line.startswith(">>>"):
            index -= 1
            break
        text += " " + next_line
        opens = text.count("[") + text.count("(") + text.count("{")
        closes = text.count("]") + text.count(")") + text.count("}")
    return text, index


def _parse_visible_expected_value(text):
    text = str(text or "").strip()
    if not text:
        return None, False
    try:
        return ast.literal_eval(text), True
    except Exception:
        pass
    if text in {"True", "False", "None"}:
        return {"True": True, "False": False, "None": None}[text], True
    try:
        return json.loads(text), True
    except Exception:
        return None, False


def _extract_human_eval_visible_tests(question_text, max_tests=8):
    function_name, _ = _extract_human_eval_signature(question_text)
    if not function_name:
        return []
    lines = str(question_text or "").splitlines()
    tests = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith(">>>"):
            expression = stripped[3:].strip()
            if re.match(rf"^{re.escape(function_name)}\s*\(", expression):
                next_index = index + 1
                while next_index < len(lines) and not lines[next_index].strip():
                    next_index += 1
                if next_index < len(lines) and not lines[next_index].strip().startswith(">>>"):
                    expected_text, end_index = _balanced_literal_text(lines, next_index)
                    expected_value, ok = _parse_visible_expected_value(expected_text)
                    if ok:
                        tests.append({"expr": expression, "expected": expected_value})
                    index = end_index
        else:
            match = re.search(
                rf"({re.escape(function_name)}\s*\([^#\n]*?\))\s*(?:==|=>|=)\s*(.+)$",
                stripped,
            )
            if match:
                expected_value, ok = _parse_visible_expected_value(match.group(2))
                if ok:
                    tests.append({"expr": match.group(1), "expected": expected_value})
        if len(tests) >= max_tests:
            break
        index += 1
    return tests


def _run_human_eval_visible_tests(code, question_text, timeout=2.0):
    tests = _extract_human_eval_visible_tests(question_text)
    result = {
        "visible_tests": len(tests),
        "visible_passed": 0,
        "visible_failed": 0,
        "visible_pass_rate": None,
        "visible_timeout": False,
        "visible_error": "",
    }
    if not tests or not str(code or "").strip():
        return result

    function_name, _ = _extract_human_eval_signature(question_text)
    payload = {
        "code": code,
        "question_text": str(question_text or ""),
        "function_name": function_name,
        "tests": tests,
    }
    runner = r'''
import json
import math
import sys

payload = json.loads(sys.stdin.read())
namespace = {}
exec(payload["question_text"] + "\n\n" + payload["code"], namespace, namespace)
candidate = namespace.get(payload["function_name"])
if not callable(candidate):
    raise RuntimeError("entry point is not callable")
passed = 0
failed = 0
for test in payload["tests"]:
    actual = eval(test["expr"], namespace, namespace)
    expected = test["expected"]
    if isinstance(actual, float) and isinstance(expected, (int, float)):
        ok = abs(actual - expected) < 1e-6
    else:
        ok = actual == expected
    if ok:
        passed += 1
    else:
        failed += 1
print(json.dumps({"passed": passed, "failed": failed}))
'''
    try:
        completed = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        result["visible_timeout"] = True
        result["visible_failed"] = len(tests)
        result["visible_pass_rate"] = 0.0
        return result

    if completed.returncode != 0:
        result["visible_error"] = (completed.stderr or completed.stdout or "execution_error").strip()[:240]
        result["visible_failed"] = len(tests)
        result["visible_pass_rate"] = 0.0
        return result

    try:
        payload_result = json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception:
        result["visible_error"] = "invalid_visible_test_runner_output"
        result["visible_failed"] = len(tests)
        result["visible_pass_rate"] = 0.0
        return result

    result["visible_passed"] = int(payload_result.get("passed", 0))
    result["visible_failed"] = int(payload_result.get("failed", 0))
    result["visible_pass_rate"] = result["visible_passed"] / max(len(tests), 1)
    return result


def _human_eval_code_features(raw_response, question_text=""):
    code = extract_human_eval_completion(str(raw_response or ""))
    function_name, signature_line = _extract_human_eval_signature(question_text)
    text = str(raw_response or "")
    lowered = text.lower()
    features = {
        "code": code,
        "function_name": function_name,
        "signature_line": signature_line,
        "extractable": bool(code.strip()),
        "syntax_valid": False,
        "signature_present": False,
        "has_function_def": False,
        "has_action_statement": False,
        "has_markdown": "```" in text,
        "has_explanation_noise": False,
        "has_tests_or_prints": False,
        "undefined_modules": [],
        "needed_imports": [],
        "line_count": 0,
        "score_penalty": 0.0,
        "visible_tests": 0,
        "visible_passed": 0,
        "visible_failed": 0,
        "visible_pass_rate": None,
        "visible_timeout": False,
        "visible_error": "",
    }
    if not code.strip():
        return features

    features["line_count"] = len([line for line in code.splitlines() if line.strip()])
    features["has_explanation_noise"] = bool(
        re.search(r"\b(here is|explanation|the function|this code|we need|let's)\b", lowered)
    )
    features["has_tests_or_prints"] = bool(
        re.search(r"^\s*(print\s*\(|assert\s+|check\s*\(|if\s+__name__\s*==)", code, flags=re.MULTILINE)
    )
    features["has_action_statement"] = bool(
        re.search(r"^\s+(return|yield|raise|for|while|if|try|with)\b", code, flags=re.MULTILINE)
    )
    features["signature_present"] = (
        bool(function_name)
        and bool(re.search(rf"^\s*def\s+{re.escape(function_name)}\s*\(", code, flags=re.MULTILINE))
    )
    features["has_function_def"] = bool(re.search(r"^\s*def\s+[A-Za-z_]\w*\s*\(", code, flags=re.MULTILINE))

    for module in ("math", "re", "hashlib", "itertools", "collections", "functools", "heapq", "bisect"):
        if re.search(rf"\b{module}\.", code):
            features["needed_imports"].append(module)
            has_import = bool(
                re.search(rf"^\s*import\s+.*\b{module}\b", code, flags=re.MULTILINE)
                or re.search(rf"^\s*from\s+{module}\s+import\s+", code, flags=re.MULTILINE)
            )
            if not has_import:
                features["undefined_modules"].append(module)

    try:
        ast.parse(code)
        features["syntax_valid"] = True
    except SyntaxError:
        features["syntax_valid"] = False

    if re.search(r"^\s*pass\s*(?:#.*)?$", code, flags=re.MULTILINE) or "TODO" in code:
        features["score_penalty"] += 0.30
    if re.search(r"\b(input|open|exec|eval)\s*\(", code):
        features["score_penalty"] += 0.25
    if "NotImplemented" in code:
        features["score_penalty"] += 0.35

    if features["syntax_valid"] and features["signature_present"]:
        features.update(_run_human_eval_visible_tests(code, question_text=question_text))
    return features


def _build_llm_evidence_cards(
    refined_response,
    task_family,
    weights=None,
    confidences=None,
    answers=None,
    initial_responses=None,
    node_models=None,
    task_type=None,
    question_text="",
    num_choice=4,
    max_cards=6,
):
    nodes = list((refined_response or {}).keys())
    weights = _normalize_score_dict(weights or {}, keys=nodes)
    confidences = confidences or {}
    initial_responses = initial_responses or {}
    answers = answers or {}

    ranked_nodes = sorted(
        nodes,
        key=lambda node: (
            weights.get(node, 0.0),
            _safe_confidence(_lookup_by_node(confidences, node, 0.5), default=0.5),
        ),
        reverse=True,
    )[:max_cards]

    cards = []
    for node in ranked_nodes:
        raw_response = refined_response.get(node, "")
        model_name = _node_model_name(node, node_models=node_models)
        initial_text = _lookup_by_node(initial_responses, node, "")
        initial_answer = _parse_candidate_answer_by_family(initial_text, task_family, num_choice=num_choice)
        post_answer = _parse_candidate_answer_by_family(raw_response, task_family, num_choice=num_choice)
        if post_answer is None:
            post_answer = _parse_candidate_answer_by_family(
                _lookup_by_node(answers, node, ""),
                task_family,
                num_choice=num_choice,
            )

        card = {
            "candidate_id": str(node),
            "model": model_name,
            "graph_weight": float(weights.get(node, 0.0)),
            "confidence": float(_safe_confidence(_lookup_by_node(confidences, node, 0.5), default=0.5)),
            "initial_answer": initial_answer,
            "post_message_answer": post_answer,
            "stable_answer": bool(initial_answer is not None and initial_answer == post_answer),
            "parseable": bool(post_answer is not None),
        }
        if task_family == "code":
            code_features = _human_eval_code_features(raw_response, question_text=question_text)
            card["code_features"] = {key: value for key, value in code_features.items() if key != "code"}
            card["candidate_code"] = _truncate_for_prompt(code_features.get("code", raw_response), limit=2600)
        else:
            card["reasoning_trace"] = _truncate_for_prompt(raw_response, limit=1800)
        cards.append(card)
    return cards


def _candidate_answers_from_cards(cards):
    answers_by_value = {}
    for card in cards:
        answer = card.get("post_message_answer")
        if answer is not None:
            answers_by_value.setdefault(str(answer), []).append(card["candidate_id"])
    return answers_by_value


def _choice_candidate_summary(cards):
    summary = {}
    for card in cards:
        answer = card.get("post_message_answer")
        if answer is None:
            continue
        answer = str(answer)
        item = summary.setdefault(
            answer,
            {
                "support_count": 0,
                "stable_count": 0,
                "weight_sum": 0.0,
                "avg_confidence": 0.0,
                "models": [],
                "candidate_ids": [],
            },
        )
        item["support_count"] += 1
        item["stable_count"] += 1 if card.get("stable_answer") else 0
        item["weight_sum"] += float(card.get("graph_weight", 0.0) or 0.0)
        item["avg_confidence"] += float(card.get("confidence", 0.0) or 0.0)
        item["models"].append(str(card.get("model", "")))
        item["candidate_ids"].append(str(card.get("candidate_id", "")))

    for item in summary.values():
        item["weight_sum"] = round(item["weight_sum"], 4)
        item["avg_confidence"] = round(item["avg_confidence"] / max(item["support_count"], 1), 4)
    return summary


def _choice_plurality_answer(summary):
    if not summary:
        return None, None
    answer, stats = max(
        summary.items(),
        key=lambda item: (
            item[1].get("support_count", 0),
            item[1].get("stable_count", 0),
            item[1].get("weight_sum", 0.0),
            str(item[0]),
        ),
    )
    return answer, stats


def _reason_claims_majority(reason):
    reason = str(reason or "").lower()
    patterns = (
        "most models",
        "majority",
        "plurality",
        "models agree",
        "most agents",
        "majority of",
        "多数学",
        "多数",
        "大多数",
    )
    return any(pattern in reason for pattern in patterns)


def _reason_points_to_specific_missed_condition(reason):
    reason = str(reason or "").lower()
    patterns = (
        "miss",
        "missed",
        "ignore",
        "ignored",
        "overlook",
        "constraint",
        "condition",
        "requirement",
        "because",
        "whereas",
        "while the other",
        "fails to",
        "does not account",
        "question asks",
        "asked for",
        "exact requirement",
    )
    return any(pattern in reason for pattern in patterns)


def _canonicalize_math_surface(answer):
    answer = str(answer or "").strip()
    if not answer:
        return None
    answer = answer.replace("\\%", "%")
    answer = re.sub(r"\s+", "", answer)
    answer = answer.replace("{", "").replace("}", "")
    answer = re.sub(r"^[A-Za-z]\s*=", "", answer)
    if answer.endswith("%"):
        core = answer[:-1]
        try:
            value = float(core)
            if abs(value) <= 1:
                return f"{value * 100:g}%"
            return f"{value:g}%"
        except ValueError:
            return answer
    try:
        value = float(answer)
        return f"{value:g}"
    except ValueError:
        return answer


def _normalize_math_answer_with_equivalents(answer):
    normalized = extract_math_final_answer(answer) or normalize_math_answer(answer)
    if normalized is None:
        return None, []
    equivalents = []
    canonical = _canonicalize_math_surface(normalized)
    if canonical and canonical != normalized:
        equivalents.append(canonical)
    if normalized.endswith("%"):
        core = normalized[:-1]
        try:
            value = float(core) / 100.0
            alt = f"{value:g}"
            if alt != normalized and alt not in equivalents:
                equivalents.append(alt)
        except ValueError:
            pass
    else:
        try:
            value = float(normalized)
            pct = f"{value * 100:g}%"
            if pct != normalized and pct not in equivalents:
                equivalents.append(pct)
        except ValueError:
            pass
    return normalized, equivalents


def _build_evidence_verifier_prompt(task_family, question_text, anchor_response, anchor_answer, cards, final_prompt):
    cards_json = json.dumps(cards, ensure_ascii=False, indent=2)
    if task_family == "choice":
        candidate_answers = sorted(_candidate_answers_from_cards(cards).keys())
        candidate_answers_text = ", ".join(str(answer) for answer in candidate_answers)
        return (
            "You are a strict verifier for a multiple-choice reasoning task.\n"
            "The anchor answer is a baseline answer and can be wrong. Choose the best answer using only the candidate "
            "answers that appear below. Do not introduce a new option and do not default to the anchor when a candidate "
            "trajectory gives stronger reasoning.\n\n"
            f"Question:\n{question_text}\n\n"
            f"Anchor answer: {anchor_answer}\n"
            f"Anchor response:\n{_truncate_for_prompt(anchor_response, limit=2200)}\n\n"
            f"Candidate answers available from trajectories: {candidate_answers_text}\n\n"
            f"Trajectory evidence cards:\n{cards_json}\n\n"
            "Compare the reasoning, not just the vote count. A single-agent candidate may be correct if it shows a "
            "concrete calculation, domain fact, or correction that the others miss. Penalize trajectories with answer "
            "flips, hedging, malformed final answers, or reasoning that ignores the question conditions.\n\n"
            "Return JSON only:\n"
            '{"selected_answer": "A/B/C/D", "use_anchor": true, "reason": "one concise sentence"}\n'
            f"{final_prompt}"
        )

    if task_family == "math":
        candidate_answers = sorted(_candidate_answers_from_cards(cards).keys())
        return (
            "You are an evidence verifier for a math or finance reasoning problem.\n"
            "Compare the anchor response and trajectory evidence cards. Check algebra, definitions, requested quantity, "
            "unit/format consistency, and final-answer stability yourself.\n"
            "Choose an answer already supported by the anchor or candidate trajectories whenever possible.\n\n"
            f"Problem:\n{question_text}\n\n"
            f"Anchor answer: {anchor_answer}\n"
            f"Anchor response:\n{_truncate_for_prompt(anchor_response, limit=2400)}\n\n"
            f"Candidate final answers extracted from trajectories: {candidate_answers}\n\n"
            f"Trajectory evidence cards:\n{cards_json}\n\n"
            "Return JSON only:\n"
            '{"selected_answer": "final expression only", "use_anchor": true, "reason": "one concise sentence"}\n'
            f"{final_prompt}"
        )

    if task_family == "code":
        candidate_ids = [card["candidate_id"] for card in cards]
        return (
            "You are an evidence verifier for a programming task.\n"
            "Select exactly one existing candidate implementation. Do not write new code.\n"
            "Judge signature correctness, syntax validity, visible test evidence, implementation logic, and confidence yourself.\n\n"
            f"Problem:\n{question_text}\n\n"
            f"Candidate ids: {candidate_ids}\n\n"
            f"Trajectory evidence cards:\n{cards_json}\n\n"
            "Return JSON only:\n"
            '{"selected_candidate_id": "candidate id", "reason": "one concise sentence"}\n'
            f"{final_prompt}"
        )

    return (
        "You are an evidence verifier. Select or synthesize the best final answer from the anchor and evidence cards.\n\n"
        f"Question:\n{question_text}\n\n"
        f"Anchor response:\n{_truncate_for_prompt(anchor_response, limit=2400)}\n\n"
        f"Trajectory evidence cards:\n{cards_json}\n\n"
        "Return JSON only:\n"
        '{"selected_answer": "final answer", "use_anchor": true, "reason": "one concise sentence"}\n'
        f"{final_prompt}"
    )


def _fallback_from_cards(task_family, anchor_response, anchor_answer, cards, refined_response, num_choice=4):
    if task_family == "choice":
        selected = anchor_answer
        if selected is None:
            counts = {}
            for answer, node_ids in _candidate_answers_from_cards(cards).items():
                counts[answer] = len(node_ids)
            if counts:
                selected = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
        if selected is None:
            return None
        return json.dumps({"answer": str(selected), "selected_cluster": str(selected), "reason": "hard_fallback"}, ensure_ascii=False)

    if task_family == "math":
        selected = anchor_answer
        if selected is None:
            for card in cards:
                if card.get("post_message_answer") is not None:
                    selected = card["post_message_answer"]
                    break
        if selected is None:
            return None
        return f"The answer is \\boxed{{{selected}}}"

    if task_family == "code":
        ranked = sorted(
            cards,
            key=lambda card: (
                bool(card.get("code_features", {}).get("syntax_valid")),
                bool(card.get("code_features", {}).get("signature_present")),
                bool(card.get("code_features", {}).get("has_action_statement")),
                float(card.get("code_features", {}).get("visible_pass_rate") or 0.0),
                float(card.get("graph_weight", 0.0)),
            ),
            reverse=True,
        )
        for card in ranked:
            raw_response = _lookup_by_node(refined_response, card["candidate_id"])
            completion = extract_human_eval_completion(raw_response)
            if completion:
                return completion
        return None

    return anchor_response


def _finalize_llm_verified_answer(
    task_family,
    verifier_result,
    anchor_response,
    anchor_answer,
    cards,
    refined_response,
    num_choice=4,
):
    if task_family == "choice":
        candidate_answers = _candidate_answers_from_cards(cards)
        if verifier_result.get("use_anchor") is True and anchor_answer is not None:
            selected = str(anchor_answer)
        else:
            selected = _parse_choice_answer(verifier_result.get("selected_answer"), num_choice=num_choice)
        if selected is None or str(selected) not in candidate_answers:
            if anchor_answer is not None:
                selected = anchor_answer
            else:
                return None
        return json.dumps(
            {
                "answer": str(selected),
                "selected_cluster": str(selected),
                "reason": verifier_result.get("reason", "llm_evidence_verification"),
            },
            ensure_ascii=False,
        )

    if task_family == "math":
        selected = verifier_result.get("selected_answer")
        selected = extract_math_final_answer(selected) or normalize_math_answer(selected)
        if selected is None:
            selected = anchor_answer
        if selected is None:
            return None
        selected, equivalents = _normalize_math_answer_with_equivalents(selected)
        if selected is None:
            return None
        canonical = _canonicalize_math_surface(selected)
        if canonical and canonical not in {selected, *equivalents}:
            equivalents.append(canonical)
        answer_text = selected
        if equivalents:
            answer_text = equivalents[0]
        return f"The answer is \\boxed{{{answer_text}}}"

    if task_family == "code":
        selected_id = str(verifier_result.get("selected_candidate_id", "")).strip()
        valid_ids = {str(card["candidate_id"]) for card in cards}
        if selected_id not in valid_ids:
            return None
        raw_code_response = _lookup_by_node(refined_response, selected_id)
        completion = extract_human_eval_completion(raw_code_response)
        return completion or None

    selected = verifier_result.get("selected_answer")
    return str(selected) if selected else anchor_response


def anchor_guided_trajectory_pooling(
    refined_response,
    model,
    endpoint,
    messages=None,
    weights=None,
    confidences=None,
    answers=None,
    num_choice=4,
    temperature=0.7,
    max_tokens=512,
    final_prompt='',
    seed=0,
    node_models=None,
    task_type=None,
    initial_responses=None,
    max_traces=6,
):
    """
    Unified anchor-guided trajectory evidence verification.

    Code handles hard constraints: answer extraction, candidate validity,
    formatting, and fallback. The meta LLM reads task-adaptive evidence cards
    and performs the soft evidence judgment used to keep or correct the anchor.
    """
    global LAST_GRAPH_DIAGNOSTICS

    task_family = _aggregation_task_family(task_type, num_choice=num_choice)
    if not refined_response:
        return None, 0, 0

    question_text = str(messages[0]).replace("Question: ", "", 1).strip() if messages else ""
    anchor_response = ""
    anchor_i_t_c = 0
    anchor_o_t_c = 0
    anchor_answer = None

    if task_family != "code":
        anchor_response, anchor_i_t_c, anchor_o_t_c = graph_pooling(
            model=model,
            endpoint=endpoint,
            refined_response=refined_response,
            messages=messages,
            weights=weights,
            temperature=temperature,
            max_tokens=max_tokens,
            final_prompt=final_prompt,
            seed=seed,
            confidences=confidences,
        )
        anchor_answer = _parse_candidate_answer_by_family(anchor_response, task_family, num_choice=num_choice)

    cards = _build_llm_evidence_cards(
        refined_response=refined_response,
        task_family=task_family,
        weights=weights,
        confidences=confidences,
        answers=answers,
        initial_responses=initial_responses,
        node_models=node_models,
        task_type=task_type,
        question_text=question_text,
        num_choice=num_choice,
        max_cards=max_traces,
    )
    if not cards:
        return None, anchor_i_t_c, anchor_o_t_c

    prompt_content = _build_evidence_verifier_prompt(
        task_family=task_family,
        question_text=question_text,
        anchor_response=anchor_response,
        anchor_answer=anchor_answer,
        cards=cards,
        final_prompt=final_prompt,
    )
    verifier_response, _, _, verify_i_t_c, verify_o_t_c = generate_vllm(
        model=model,
        endpoint=endpoint,
        messages=[{"role": "user", "content": prompt_content}],
        max_tokens=max_tokens,
        temperature=0.0,
        debug_txt="[LLM Evidence Verification] ",
        seed=seed,
    )
    verifier_result = _load_json_object(verifier_response)
    if isinstance(verifier_result, dict):
        final_response = _finalize_llm_verified_answer(
            task_family=task_family,
            verifier_result=verifier_result,
            anchor_response=anchor_response,
            anchor_answer=anchor_answer,
            cards=cards,
            refined_response=refined_response,
            num_choice=num_choice,
        )
    else:
        if task_family == "choice" and anchor_answer is not None:
            final_response = json.dumps(
                {
                    "answer": str(anchor_answer),
                    "selected_cluster": str(anchor_answer),
                    "reason": "verifier_parse_failed_fallback_to_anchor",
                },
                ensure_ascii=False,
            )
        else:
            final_response = None

    decision = "llm_verified"
    if final_response is None:
        final_response = _fallback_from_cards(
            task_family=task_family,
            anchor_response=anchor_response,
            anchor_answer=anchor_answer,
            cards=cards,
            refined_response=refined_response,
            num_choice=num_choice,
        )
        decision = "hard_fallback"

    diagnostics = {
        "method": "anchor_guided_llm_evidence_verification",
        "task_family": task_family,
        "task_type": str(task_type),
        "decision": decision,
        "anchor_answer": anchor_answer,
        "verifier_result": verifier_result,
        "verifier_response": verifier_response,
        "evidence_cards": [
            {key: value for key, value in card.items() if key not in {"reasoning_trace", "candidate_code"}}
            for card in cards
        ],
    }
    if task_family == "choice":
        diagnostics["candidate_summary"] = _choice_candidate_summary(cards)
    if task_family == "choice":
        selected = _parse_choice_answer(final_response, num_choice=num_choice)
        if selected is not None:
            diagnostics["selected_answer"] = str(selected)
    elif task_family == "math":
        selected = extract_math_final_answer(final_response)
        if selected is not None:
            diagnostics["selected_answer"] = str(selected)
    elif task_family == "code" and isinstance(verifier_result, dict):
        diagnostics["selected_candidate_id"] = verifier_result.get("selected_candidate_id")

    LAST_GRAPH_DIAGNOSTICS["trace_verify"] = diagnostics
    LAST_GRAPH_DIAGNOSTICS["trace_synthesis"] = diagnostics
    print("[Anchor Guided Evidence Verification] " + json.dumps(diagnostics, ensure_ascii=False))

    input_tokens = anchor_i_t_c + verify_i_t_c
    output_tokens = anchor_o_t_c + verify_o_t_c
    return final_response, input_tokens, output_tokens
