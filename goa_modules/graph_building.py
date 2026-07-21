import json
import re
import numpy as np
from utils import generate_vllm, extract_numbers_as_ints
from . import common
from .common import (
    _answers_disagree, _choice_labels, _code_token_counter, _cosine_counter,
    _normalize_score_dict, _safe_confidence, _token_counter,
)
from .task_utils import _math_token_counter

def _extract_choice_texts(question_text, num_choice=4):
    labels = _choice_labels(num_choice)
    text = str(question_text or "")
    choices = {}
    for idx, label in enumerate(labels):
        next_labels = "|".join(re.escape(next_label) for next_label in labels[idx + 1:])
        if next_labels:
            pattern = rf"\({label}\)\s*(.*?)(?=\s*\((?:{next_labels})\)|$)"
        else:
            pattern = rf"\({label}\)\s*(.*)$"
        match = re.search(pattern, text, flags=re.DOTALL)
        if match:
            choice_text = " ".join(match.group(1).strip().split())
            if choice_text:
                choices[label] = choice_text
    return choices if len(choices) == len(labels) else {}


def _build_feature_vocabulary(counters, max_features=32):
    totals = {}
    for counter in counters:
        for token, value in counter.items():
            totals[token] = totals.get(token, 0) + value
    vocab = [
        token
        for token, _ in sorted(totals.items(), key=lambda item: (-item[1], item[0]))[:max_features]
    ]
    if not vocab:
        vocab = ["<empty>"]
    return vocab


def _counter_to_distribution(counter, vocab, confidence=0.5, smoothing=1e-3):
    values = np.array([float(counter.get(token, 0.0)) for token in vocab], dtype=float)
    conf = _safe_confidence(confidence, default=0.5)
    values = values * max(conf, 0.05) + smoothing
    total = float(values.sum())
    if total <= 0:
        return np.full(len(vocab), 1.0 / len(vocab), dtype=float)
    return values / total


def _feature_ground_cost(vocab, eps=1e-8):
    n = len(vocab)
    cost = np.ones((n, n), dtype=float)
    np.fill_diagonal(cost, 0.0)
    for i, token_i in enumerate(vocab):
        chars_i = set(str(token_i))
        for j, token_j in enumerate(vocab):
            if i == j:
                continue
            chars_j = set(str(token_j))
            union = chars_i | chars_j
            sim = len(chars_i & chars_j) / len(union) if union else 0.0
            cost[i, j] = max(0.0, 1.0 - sim)
    max_cost = float(cost.max())
    if max_cost > eps:
        cost = cost / max_cost
    return cost


def _infer_ot_space(task_type=None, num_choice=4):
    task = str(task_type or "").lower()
    if task in {"human_eval", "humaneval"}:
        return "code"
    if task in {"math", "math_sampled", "aime24"}:
        return "math"
    if int(num_choice or 0) > 1:
        return "choice"
    return "text"


def _build_task_adaptive_ot_space(
    models,
    responses=None,
    answers=None,
    confidences=None,
    num_choice=4,
    question_text=None,
    task_type=None,
):
    responses = responses or {}
    answers = answers or {}
    confidences = confidences or {}
    ot_space = _infer_ot_space(task_type=task_type, num_choice=num_choice)

    if ot_space == "choice":
        distributions = _build_answer_distributions(
            models=models,
            answers=answers,
            confidences=confidences,
            num_choice=num_choice,
        )
        ground_cost = _semantic_ground_cost(question_text=question_text, num_choice=num_choice)
        return distributions, ground_cost, {"ot_space": ot_space, "vocab": _choice_labels(num_choice)}

    if ot_space == "code":
        counters = [_code_token_counter(responses.get(model, "")) for model in models]
    elif ot_space == "math":
        counters = [_math_token_counter(str(responses.get(model, "")) + " " + str(answers.get(model, ""))) for model in models]
    else:
        counters = [_token_counter(responses.get(model, "")) for model in models]

    vocab = _build_feature_vocabulary(counters, max_features=32)
    distributions = {
        model: _counter_to_distribution(
            counters[idx],
            vocab,
            confidence=confidences.get(model, 0.5),
        )
        for idx, model in enumerate(models)
    }
    ground_cost = _feature_ground_cost(vocab)
    return distributions, ground_cost, {"ot_space": ot_space, "vocab": vocab}


def _semantic_ground_cost(question_text=None, num_choice=4, eps=1e-8):
    """
    Build a task-specific ground-cost matrix over answer choices.

    This upgrades the previous 0-1 label cost to a semantic discrete OT cost:
    C_ab = 1 - cosine(bow(option_a), bow(option_b)). If option texts cannot be
    parsed, fall back to the 0-1 cost, which is a valid but degenerate OT case.
    """
    labels = _choice_labels(num_choice)
    n = len(labels)
    cost = np.ones((n, n), dtype=float)
    np.fill_diagonal(cost, 0.0)

    choices = _extract_choice_texts(question_text, num_choice=num_choice)
    if not choices:
        return cost

    counters = [_token_counter(choices.get(label, "")) for label in labels]
    for i in range(n):
        for j in range(n):
            if i == j:
                cost[i, j] = 0.0
            else:
                sim = _cosine_counter(counters[i], counters[j])
                cost[i, j] = max(0.0, 1.0 - sim)

    max_cost = float(cost.max())
    if max_cost > eps:
        cost = cost / max_cost
    return cost


def _sinkhorn_transport_cost(source, target, ground_cost=None, reg=0.05, max_iter=80, tol=1e-7):
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    n = len(source)
    if ground_cost is None:
        return _ot_alignment_cost(source, target)
    cost = np.asarray(ground_cost, dtype=float)
    if cost.shape != (n, n):
        return _ot_alignment_cost(source, target)

    source = np.maximum(source, 1e-12)
    target = np.maximum(target, 1e-12)
    source = source / source.sum()
    target = target / target.sum()

    kernel = np.exp(-cost / max(float(reg), 1e-6))
    kernel = np.maximum(kernel, 1e-300)
    u = np.ones(n, dtype=float) / n
    v = np.ones(n, dtype=float) / n
    for _ in range(max_iter):
        prev_u = u.copy()
        u = source / np.maximum(kernel @ v, 1e-300)
        v = target / np.maximum(kernel.T @ u, 1e-300)
        if np.max(np.abs(u - prev_u)) < tol:
            break

    plan = (u[:, None] * kernel) * v[None, :]
    return float(np.sum(plan * cost))


def _answer_to_distribution(answer, confidence=0.5, num_choice=4):
    """
    Approximate an agent's answer distribution without extra model calls.

    For multiple-choice tasks we use a confidence-smoothed one-hot vector:
    the parsed answer receives `confidence`, while the remaining mass is spread
    over other choices. This is a lightweight proxy for the output distribution
    used by OT-regularized orchestration. If the answer is unavailable, return a
    uniform distribution.
    """
    labels = _choice_labels(num_choice)
    n = len(labels)
    confidence = _safe_confidence(confidence, default=1.0 / n)

    distribution = np.full(n, (1.0 - confidence) / max(n - 1, 1), dtype=float)
    answer_label = str(answer or "").strip().upper()[:1]
    if answer_label in labels:
        distribution[labels.index(answer_label)] = confidence
    else:
        distribution = np.full(n, 1.0 / n, dtype=float)

    total = float(distribution.sum())
    if total <= 0:
        return np.full(n, 1.0 / n, dtype=float)
    return distribution / total


def _build_answer_distributions(models, answers=None, confidences=None, num_choice=4):
    answers = answers or {}
    confidences = confidences or {}
    return {
        model: _answer_to_distribution(
            answers.get(model),
            confidence=confidences.get(model, 0.5),
            num_choice=num_choice,
        )
        for model in models
    }


def _reference_distribution(models, distributions, base_scores):
    weights = np.array([max(float(base_scores.get(model, 0.0)), 0.0) for model in models], dtype=float)
    if weights.sum() <= 0:
        weights = np.full(len(models), 1.0 / max(len(models), 1), dtype=float)
    else:
        weights = weights / weights.sum()

    stacked = np.stack([distributions[model] for model in models], axis=0)
    reference = np.sum(stacked * weights[:, None], axis=0)
    total = float(reference.sum())
    if total <= 0:
        return np.full(stacked.shape[1], 1.0 / stacked.shape[1], dtype=float)
    return reference / total


def _ot_alignment_cost(distribution, reference_distribution, ground_cost=None):
    """
    Discrete Wasserstein/OT distance between answer distributions.

    If `ground_cost` is provided, compute an entropic Sinkhorn OT cost with a
    task-specific semantic cost matrix over answer choices. If not, use the
    0-1 label-space ground cost, where OT reduces to total variation distance:
    0.5 * L1(mu, nu).
    """
    distribution = np.asarray(distribution, dtype=float)
    reference_distribution = np.asarray(reference_distribution, dtype=float)
    if ground_cost is not None:
        return _sinkhorn_transport_cost(distribution, reference_distribution, ground_cost=ground_cost)
    return float(0.5 * np.abs(distribution - reference_distribution).sum())


def build_ot_causal_directed_graph(
    models,
    base_scores,
    initial_responses=None,
    answers=None,
    confidences=None,
    threshold=0.05,
    max_in_edges=2,
    num_choice=4,
    question_text=None,
    task_type=None,
    ot_lambda=1.0,
    top_pair_ratio=0.67,
    debate_weight=0.25,
    redundancy_weight=0.35,
    risk_weight=0.45,
    low_reliability_threshold=0.25,
):
    """
    Build an OT-guided communication graph with diversity protection.

    Each agent output is represented in a task-adaptive OT space. Multiple
    choice tasks use option distributions; code tasks use lightweight code
    token/structure distributions; math tasks use symbolic/math-token
    distributions. Sinkhorn OT then measures alignment with the current task
    consensus and preserves high-quality challengers.
    """
    
    answers = answers or {}
    confidences = confidences or {}
    base_scores = _normalize_score_dict(base_scores, keys=models)

    distributions, ground_cost, ot_space_info = _build_task_adaptive_ot_space(
        models=models,
        responses=initial_responses,
        answers=answers,
        confidences=confidences,
        num_choice=num_choice,
        question_text=question_text,
        task_type=task_type,
    )
    reference = _reference_distribution(models, distributions, base_scores)
    ot_costs = {
        model: _ot_alignment_cost(distributions[model], reference, ground_cost=ground_cost)
        for model in models
    }
    consensus_reliability = {
        model: base_scores.get(model, 0.0) * float(np.exp(-ot_lambda * ot_costs[model]))
        for model in models
    }
    diversity_bonus = {
        model: base_scores.get(model, 0.0)
        * _safe_confidence(confidences.get(model, 0.5), default=0.5)
        * (1.0 - float(np.exp(-ot_lambda * ot_costs[model])))
        for model in models
    }
    node_reliability = {
        model: consensus_reliability.get(model, 0.0) + 0.35 * diversity_bonus.get(model, 0.0)
        for model in models
    }

    edge_matrix = np.full((len(models), len(models)), np.nan)
    np.fill_diagonal(edge_matrix, -1)

    ranked_models = [
        model for model, score in sorted(base_scores.items(), key=lambda item: float(item[1]), reverse=True)
        if float(score) > threshold
    ]
    if len(ranked_models) <= 1:
        ranked_models = [model for model, _ in sorted(base_scores.items(), key=lambda item: float(item[1]), reverse=True)]

    source_edges = {}
    target_edges = {}
    selected_edges = []
    challenge_edges = []

    if len(ranked_models) > 1:
        consensus_edges = []
        for i, model_i in enumerate(ranked_models):
            for model_j in ranked_models[i + 1:]:
                rel_i = consensus_reliability.get(model_i, 0.0)
                rel_j = consensus_reliability.get(model_j, 0.0)
                dist_ij = _ot_alignment_cost(distributions[model_i], distributions[model_j], ground_cost=ground_cost)
                pair_score = float(np.sqrt(max(rel_i, 0.0) * max(rel_j, 0.0)) / (1.0 + dist_ij))
                consensus_edges.append((model_i, model_j, pair_score, dist_ij))

        for source, target, pair_score, dist_ij in sorted(consensus_edges, key=lambda item: item[2], reverse=True):
            source_edges.setdefault(source, []).append(target)
            target_edges.setdefault(target, []).append(source)
            edge_matrix[source, target] = pair_score
            edge_matrix[target, source] = pair_score
            selected_edges.append(
                {
                    "source": str(source),
                    "target": str(target),
                    "score": float(pair_score),
                    "ot_distance": float(dist_ij),
                    "type": "consensus",
                }
            )

        consensus_anchor = min(ranked_models, key=lambda model: ot_costs.get(model, 0.0))
        diversity_anchor = max(
            ranked_models,
            key=lambda model: (
                diversity_bonus.get(model, 0.0),
                ot_costs.get(model, 0.0),
                base_scores.get(model, 0.0),
            ),
        )
        challenger_candidates = [model for model in ranked_models if model != consensus_anchor]
        if challenger_candidates:
            challenger = max(
                challenger_candidates,
                key=lambda model: (
                    diversity_bonus.get(model, 0.0),
                    ot_costs.get(model, 0.0),
                    base_scores.get(model, 0.0),
                ),
            )
            if _answers_disagree(answers.get(challenger), answers.get(consensus_anchor)):
                challenge_score = float(
                    max(node_reliability.get(challenger, 0.0), 1e-6)
                    * (1.0 + ot_costs.get(challenger, 0.0))
                )
                source_edges.setdefault(challenger, [])
                target_edges.setdefault(consensus_anchor, [])
                if consensus_anchor not in source_edges[challenger]:
                    source_edges[challenger].append(consensus_anchor)
                if challenger not in target_edges[consensus_anchor]:
                    target_edges[consensus_anchor].append(challenger)
                edge_matrix[challenger, consensus_anchor] = challenge_score
                challenge_edges.append(
                    {
                        "source": str(challenger),
                        "target": str(consensus_anchor),
                        "score": challenge_score,
                        "ot_distance_to_reference": float(ot_costs.get(challenger, 0.0)),
                        "type": "challenge",
                    }
                )
        existing_diversity_challenge = any(
            edge.get("source") == str(diversity_anchor)
            and edge.get("target") == str(consensus_anchor)
            for edge in challenge_edges
        )
        if (
            diversity_anchor != consensus_anchor
            and not existing_diversity_challenge
            and _answers_disagree(answers.get(diversity_anchor), answers.get(consensus_anchor))
        ):
            diversity_score = float(
                max(node_reliability.get(diversity_anchor, 0.0), 1e-6)
                * (1.0 + 0.5 * ot_costs.get(diversity_anchor, 0.0))
            )
            source_edges.setdefault(diversity_anchor, [])
            target_edges.setdefault(consensus_anchor, [])
            if consensus_anchor not in source_edges[diversity_anchor]:
                source_edges[diversity_anchor].append(consensus_anchor)
            if diversity_anchor not in target_edges[consensus_anchor]:
                target_edges[consensus_anchor].append(diversity_anchor)
            edge_matrix[diversity_anchor, consensus_anchor] = diversity_score
            challenge_edges.append(
                {
                    "source": str(diversity_anchor),
                    "target": str(consensus_anchor),
                    "score": diversity_score,
                    "ot_distance_to_reference": float(ot_costs.get(diversity_anchor, 0.0)),
                    "type": "protected_challenge",
                }
            )

    ot_score_dict = _normalize_score_dict(node_reliability, keys=ranked_models or models)
    score_dict = _normalize_score_dict(
        {
            model: 0.70 * base_scores.get(model, 0.0) + 0.30 * ot_score_dict.get(model, 0.0)
            for model in (ranked_models or models)
        },
        keys=ranked_models or models,
    )
    common.LAST_GRAPH_DIAGNOSTICS.clear()
    common.LAST_GRAPH_DIAGNOSTICS.update({
        "graph_build_method": "ot_causal",
        "ot_space": ot_space_info.get("ot_space"),
        "ot_vocab": [str(token) for token in ot_space_info.get("vocab", [])[:32]],
        "answers": {str(k): (None if v is None else str(v)) for k, v in answers.items()},
        "confidences": {str(k): float(_safe_confidence(v, default=0.5)) for k, v in confidences.items()},
        "base_scores": {str(k): float(v) for k, v in base_scores.items()},
        "ot_costs": {str(k): float(v) for k, v in ot_costs.items()},
        "consensus_reliability": {str(k): float(v) for k, v in consensus_reliability.items()},
        "diversity_bonus": {str(k): float(v) for k, v in diversity_bonus.items()},
        "node_reliability": {str(k): float(v) for k, v in node_reliability.items()},
        "ot_score_dict": {str(k): float(v) for k, v in ot_score_dict.items()},
        "normalized_score_dict": {str(k): float(v) for k, v in score_dict.items()},
        "selected_edges": selected_edges,
        "challenge_edges": challenge_edges,
        "reference_distribution": np.round(reference, 6).tolist(),
        "ground_cost": np.round(ground_cost, 6).tolist(),
    })

    print(
        "[OT-GoA] OT costs: "
        + json.dumps({str(k): round(float(v), 4) for k, v in ot_costs.items()}, ensure_ascii=False)
    )
    print(
        f"[OT-GoA] OT space: {ot_space_info.get('ot_space')} | Ground cost: "
        + json.dumps(np.round(ground_cost, 4).tolist(), ensure_ascii=False)
    )
    print(
        "[OT-GoA] Selected edges: "
        + json.dumps(
            [
                {"pair": [edge["source"], edge["target"]], "score": round(float(edge["score"]), 4), "type": edge["type"]}
                for edge in selected_edges + challenge_edges
            ],
            ensure_ascii=False,
        )
    )
    print(f"[OT-GoA] Diversity-protected challenge edges: {json.dumps(challenge_edges, ensure_ascii=False)}")

    return source_edges, target_edges, score_dict, edge_matrix


def parse_ranked_scores(text):
    text = text.strip()[:2000]

    # Case 1: Try to extract from a list-style bracketed structure like [0.7, 0.3]
    try:
        match = re.search(r'\[([0-9.,\s]+)\]', text)
        if match:
            tokens = re.split(r'[,\s]+', match.group(1))
            return [float(t) for t in tokens if t]
    except Exception as e:
        print(f"[parse_ranked_scores] List-style parsing error: {e}")

    # Case 2: Dictionary-style parsing like '0': 0.7, '1': 0.3 or * 1: 0.7
    try:
        dict_match = re.findall(r"[\*\-]?\s*'?(\d+)'?\s*:\s*([0-9]*\.?[0-9]+)", text)
        if dict_match:
            sorted_items = sorted([(int(k), float(v)) for k, v in dict_match], key=lambda x: x[0])
            return [v for _, v in sorted_items]
    except Exception as e:
        print(f"[parse_ranked_scores] Dict-style parsing error: {e}")

    # Case 3: Fallback - extract loose floats
    try:
        return [float(t) for t in re.split(r'[,\s]+', text) if t]
    except Exception as e:
        print(f"[parse_ranked_scores] Fallback parsing error: {e}")
        return []


def edge_sampling(
    models_dict, model_name_idx, initial_responses, messages,
    temperature=0.7, max_tokens=512, max_retries=3, threshold=0.1,
    round=None, seed=0, confidences=None, answers=None,
    graph_build_method="original", max_in_edges=2,
    num_choice=4,
    task_type=None,
):
    """
    Generate edges (relationships) between sampled models and assign scores summing to 1.0.
    Each model scores all other models' responses; scores are aggregated and normalized.
    """

    try:
        models = list(initial_responses.keys())
        total_scores = {model: 0.0 for model in models}
        n_models = len(models)

        # Initialize score matrix (n_models x n_models) with -1 on diagonal
        score_matrix = np.full((n_models, n_models), np.nan)
        np.fill_diagonal(score_matrix, -1)

        # Track which models used fallback scores
        fallback_used = {model: False for model in models}
        judge_count = {model: 0 for model in models}

        for self_model in models:
            other_models = [m for m in models if m != self_model]
            other_responses = {m: initial_responses[m] for m in other_models}

            example_dict = {
                1: [1.0],
                2: [0.7, 0.3],
                3: [0.1, 0.1, 0.8],
                4: [0.3, 0.4, 0.1, 0.2],
                5: [0.2, 0.4, 0.1, 0.3, 0.0]
            }

            example_str = f"{example_dict[len(other_models)]}"
            invalid_attempts = []
            retry_count = 0
            model_name = model_name_idx[self_model]
            judge_max_retries = max_retries
            if model_name in {"finance_llama", "biomedical_llama"}:
                judge_max_retries = 1

            while retry_count < judge_max_retries:
                # --- SIMPLIFIED PROMPT: single user message, clear format ---
                prompt_content = (
                    f"Score the following {len(other_models)} model responses to this question.\n\n"
                    f"Question: {messages[0]}\n\n"
                    f"Responses (in order: {other_models}):\n{json.dumps(other_responses, default=str)}\n\n"
                    f"Assign a score to each response based on correctness, coherence, and relevance.\n"
                    f"Scores must sum to exactly 1.0. Output only a comma-separated list of {len(other_models)} scores.\n\n"
                    f"Example: {example_str}\n\n"
                    f"Answer:"
                )

                if invalid_attempts:
                    prompt_content += (
                        f"\n(Previous invalid responses: {invalid_attempts}. "
                        f"Must have exactly {len(other_models)} scores summing to 1.0.)"
                    )

                prompt = [{"role": "user", "content": prompt_content}]

                ranked_scores, _, _, input_token_count, output_token_count = generate_vllm(
                    model=models_dict[model_name]['model_id'],
                    endpoint=models_dict[model_name]['url'],
                    messages=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    debug_txt=f"[Edge Sampling - {model_name}]",
                    seed=seed
                    )

                try:
                    score_list = parse_ranked_scores(ranked_scores)

                    if len(score_list) == len(other_models) and (0.9 < sum(score_list) <= 1.0):
                        for key, value in zip(other_models, score_list):
                            total_scores[key] += value
                            judge_count[key] += 1

                        # Fill in score matrix
                        self_idx = self_model
                        for other_model, score in zip(other_models, score_list):
                            other_idx = other_model
                            score_matrix[self_idx, other_idx] = score

                        break
                    else:
                        print(f"[Edge Sampling - {model_name}] Invalid score list: {score_list}, Key should be: {other_models}")

                except Exception as e:
                    print(f"[Edge Sampling - {model_name}] Parse error: {e}, Key should be: {other_models}")

                invalid_attempts.append(ranked_scores)
                retry_count += 1
                print(f"[Edge Sampling - {model_name}] Invalid Answer: {ranked_scores}. Key should be: {other_models} Retrying ({retry_count}/{judge_max_retries})...")

            if retry_count == judge_max_retries:
                print(f"[Edge Sampling - {model_name}] Max retries reached. Dropping this model's scores (response kept).")
                fallback_used[self_model] = True

        # Average scores per model (handles dropped judges fairly)
        avg_scores = {k: (total_scores[k] / judge_count[k] if judge_count[k] > 0 else 0.0) for k in total_scores}

        # Normalize to sum to 1.0
        normalization_factor = 1 / sum(avg_scores.values()) if sum(avg_scores.values()) > 0 else 1.0
        final_scores = {k: v * normalization_factor for k, v in avg_scores.items()}

        # Check if any model used fallback scoring
        edge_sampling_fallback_global = any(fallback_used.values())

        if graph_build_method == "ot_causal":
            source_edges, target_edges, score_dict, ot_score_matrix = build_ot_causal_directed_graph(
                models=models,
                base_scores=final_scores,
                initial_responses=initial_responses,
                answers=answers,
                confidences=confidences,
                threshold=threshold,
                max_in_edges=max_in_edges,
                num_choice=num_choice,
                question_text=messages[0] if messages else None,
                task_type=task_type,
            )

            if len(score_dict) <= 1:
                if len(score_dict) == 1:
                    only_model = next(iter(score_dict))
                    return initial_responses[only_model]
                return -1

            pair_count = sum(len(v) for v in source_edges.values())
            edge_count = pair_count * 2
            total_num_edges = len(models) * (len(models) - 1)
            pruned = ((total_num_edges - edge_count) * 100 / total_num_edges) if total_num_edges else 0.0
            print(f'[OT-GoA Edge Sampling] # of Pairs: {pair_count}, Equivalent Directed Messages: {edge_count} / {total_num_edges}, \t Pruned: {pruned:.2f}%')
            return source_edges, target_edges, score_dict, ot_score_matrix, fallback_used, edge_sampling_fallback_global, input_token_count, output_token_count

        # Sort final ranking
        ranked_scores_dict = dict(sorted(final_scores.items(), key=lambda item: float(item[1]), reverse=True))
        models = list(ranked_scores_dict.keys())
        scores = list(ranked_scores_dict.values())

        edges = []
        total_num_edges = len(models) * (len(models)-1)

        filtered_idx = np.array(scores) > threshold
        models = np.array(models)[filtered_idx]
        scores = np.array(scores)[filtered_idx]
        score_dict = dict(zip(models, scores))

        if len(models) <= 1:
            if len(models) == 1:
                return initial_responses[models[0]]
            else:
                return -1

        # Build edges from ranked models
        for s_idx in range(len(models) - 1):
            source_node = models[s_idx]
            for target_node in models[s_idx+1:]:
                edges.append((source_node, target_node))

        print(f'# of Edges: {len(edges)*2} / {total_num_edges}, \t Pruned: {((total_num_edges - len(edges)*2) * 100 / total_num_edges):.2f}%')

        # Initialize edge dictionaries
        source_edges = {}
        target_edges = {}

        for (source, target) in edges:
            if target not in target_edges:
                target_edges[target] = []
            target_edges[target].append(source)

            if source not in source_edges:
                source_edges[source] = []
            source_edges[source].append(target)

        return source_edges, target_edges, score_dict, score_matrix, fallback_used, edge_sampling_fallback_global, input_token_count, output_token_count

    except Exception as e:
        print(f'Error: {e}')
