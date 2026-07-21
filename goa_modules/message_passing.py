import json
from copy import deepcopy
from utils import generate_vllm
from .common import LAST_GRAPH_DIAGNOSTICS

def _edge_type_lookup():
    lookup = {}
    for edge in LAST_GRAPH_DIAGNOSTICS.get("selected_edges", []):
        try:
            source = int(edge.get("source"))
            target = int(edge.get("target"))
        except (TypeError, ValueError):
            continue
        lookup[(source, target)] = edge.get("type", "support")
        lookup[(target, source)] = edge.get("type", "support")
    for edge in LAST_GRAPH_DIAGNOSTICS.get("challenge_edges", []):
        try:
            source = int(edge.get("source"))
            target = int(edge.get("target"))
        except (TypeError, ValueError):
            continue
        lookup[(source, target)] = edge.get("type", "challenge")
        lookup[(target, source)] = "challenged_by"
    return lookup


def _clip_text(text, max_chars=900):
    text = str(text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " ..."


def _build_task_evidence_graph_context(responses, confidences=None, max_cards=3):
    """
    Build a task-local evidence graph context from current agent traces.

    These cards are provisional evidence, not persistent memory. They expose
    reliable traces and answer conflicts so every task type can query the same
    graph-like context during communication.
    """
    if not responses:
        return ""
    confidences = confidences or {}
    diagnostics = LAST_GRAPH_DIAGNOSTICS or {}
    node_reliability = diagnostics.get("node_reliability") or diagnostics.get("normalized_score_dict") or {}
    answers = diagnostics.get("answers") or {}
    edge_rows = []
    for edge in diagnostics.get("selected_edges", []):
        edge_rows.append(
            f"{edge.get('source')} -> {edge.get('target')} ({edge.get('type', 'support')})"
        )
    for edge in diagnostics.get("challenge_edges", []):
        edge_rows.append(
            f"{edge.get('source')} -> {edge.get('target')} ({edge.get('type', 'challenge')})"
        )

    def rank_key(node):
        try:
            rel = float(node_reliability.get(str(node), node_reliability.get(node, 0.0)))
        except (TypeError, ValueError):
            rel = 0.0
        try:
            conf = float(confidences.get(node, confidences.get(str(node), 0.5)))
        except (TypeError, ValueError):
            conf = 0.5
        return rel, conf

    ranked_nodes = sorted(responses.keys(), key=rank_key, reverse=True)[:max_cards]
    cards = []
    for rank, node in enumerate(ranked_nodes, start=1):
        rel, conf = rank_key(node)
        answer = answers.get(str(node), answers.get(node, "unparsed"))
        cards.append(
            f"[Evidence Card {rank}] node={node} reliability={rel:.4f} confidence={conf:.4f} "
            f"candidate={answer}\n{_clip_text(responses.get(node, ''), max_chars=800)}"
        )
    if not cards:
        return ""
    edge_text = "\n".join(edge_rows[:8]) if edge_rows else "No explicit evidence edges."
    return (
        "Task-local evidence graph (provisional, queryable during revision):\n"
        + "\n\n".join(cards)
        + "\n\nEvidence relations:\n"
        + edge_text
    )


def _edge_relation_policy(edge_type):
    if edge_type in {"challenge", "protected_challenge"}:
        return (
            "challenge evidence",
            "Use this as counter-evidence. Locate the exact claim, step, or assumption it challenges; "
            "revise only if the challenge reveals a concrete error."
        )
    if edge_type == "challenged_by":
        return (
            "challenged answer",
            "Use this as the answer being challenged. Check whether it resolves the conflict; "
            "keep your own answer if your challenge still exposes a flaw."
        )
    if edge_type in {"consensus", "support"}:
        return (
            "support evidence",
            "Use this to reinforce shared reasoning. Absorb only the steps that are independently consistent "
            "with the question and your evidence graph."
        )
    return (
        "reference evidence",
        "Use this as auxiliary evidence. Compare it against your own reasoning before adopting it."
    )


def _communication_protocol():
    return (
        "Edge-type communication protocol:\n"
        "1. Support edges: extract shared correct premises, constraints, and reasoning steps; do not copy unsupported text.\n"
        "2. Challenge edges: identify the specific contradiction or missing assumption; repair your answer only when the challenge is justified.\n"
        "3. If support and challenge evidence conflict, prefer the trace with clearer task-grounded justification over vote count.\n"
        "4. State the final answer after resolving the strongest challenge."
    )


def _build_reference_descriptions(
    sources_or_targets,
    weights,
    initial_responses,
    confidences=None,
    perspective_node=None,
    edge_types=None,
):
    """
    Build reference descriptions for message passing.
    Annotates each response with a relevance label (high / moderate / low)
    derived from normalized edge scores.
    """
    descriptions = []
    for ref, weight in zip(sources_or_targets, weights):
        edge_type = None
        if edge_types is not None and perspective_node is not None:
            edge_type = edge_types.get((ref, perspective_node))
            if edge_type is None:
                edge_type = edge_types.get((perspective_node, ref))
        relation, policy = _edge_relation_policy(edge_type)
        if weight > 0.7:
            desc = f"Model {ref} ({relation}, high relevance):"
        elif weight > 0.4:
            desc = f"Model {ref} ({relation}, moderate relevance):"
        else:
            desc = f"Model {ref} ({relation}, low relevance):"
        descriptions.append(f"{desc}\nPolicy: {policy}\n{initial_responses[ref]}")
    return "\n\n".join(descriptions)


def _run_s_to_t(model_endpoint_dict, model_name_idx, initial_responses, target_edges, score_dict,
                final_response_dict, messages, temperature, max_tokens,
                round, final_prompt, seed, confidences=None, graph_build_method="original"):
    """Source -> Target: each target refines its response using source models' responses."""
    input_token_total = 0
    output_token_total = 0

    sorted_targets = sorted(target_edges.keys())
    edge_types = _edge_type_lookup() if graph_build_method == "ot_causal" else {}
    for target in sorted_targets:

        sources = target_edges[target]
        source_scores = [score_dict[source] for source in sources]
        total_score = sum(source_scores) or 1.0
        source_weights = [s / total_score for s in source_scores]

        descriptions = _build_reference_descriptions(
            sources,
            source_weights,
            initial_responses,
            confidences=confidences,
            perspective_node=target,
            edge_types=edge_types,
        )
        evidence_graph_context = _build_task_evidence_graph_context(
            initial_responses,
            confidences=confidences,
        )

        # --- SIMPLIFIED PROMPT: single user message ---
        question_text = str(messages[0]).replace("Question: ", "", 1).strip()
        prompt_content = (
            f"Refine your answer by considering other models' responses.\n\n"
            f"Question: {question_text}\n\n"
            f"Your initial response: {initial_responses[target]}\n\n"
            f"{evidence_graph_context}\n\n"
            f"Other models' responses (ranked by relevance):\n{descriptions}\n\n"
            f"Support evidence can reinforce shared reasoning, but verify every important step.\n"
            f"Challenge evidence is a stress test; revise only when it exposes a concrete flaw.\n\n"
            f"{_communication_protocol()}\n\n"
            f"Integrate useful insights from these responses to improve your answer. "
            f"Be critical — some information may be incorrect.\n"
        )

        prompt = [{"role": "user", "content": prompt_content}]

        target_model_name = model_name_idx[target]
        model = model_endpoint_dict[target_model_name]['model_id']
        endpoint = model_endpoint_dict[target_model_name]['url']

        refined_target_response, _, _, input_token_count, output_token_count = generate_vllm(
            model=model,
            endpoint=endpoint,
            messages=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            debug_txt=f"[Round {round}] [(S -> T): Refining Target] ",
            seed=seed
        )

        input_token_total += input_token_count
        output_token_total += output_token_count

        final_response_dict[target] = refined_target_response

    return final_response_dict, input_token_total, output_token_total


def _run_t_to_s(model_endpoint_dict, model_name_idx, initial_responses, source_edges, score_dict,
                final_response_dict, source_with_most_edges, messages, temperature, max_tokens,
                round, final_prompt, seed, confidences=None, graph_build_method="original"):
    """Target -> Source: each source refines its response using target models' refined responses."""
    input_token_total = 0
    output_token_total = 0
    final_user_prompt = final_prompt if source_with_most_edges else ''

    sorted_sources = sorted(source_edges.keys())
    edge_types = _edge_type_lookup() if graph_build_method == "ot_causal" else {}

    for source in sorted_sources:
        if source_with_most_edges and source != source_with_most_edges:
            continue

        targets = source_edges[source]
        target_scores = [score_dict[target] for target in targets]
        total_score = sum(target_scores) or 1.0
        target_weights = [t / total_score for t in target_scores]

        descriptions = _build_reference_descriptions(
            targets,
            target_weights,
            final_response_dict,
            confidences=confidences,
            perspective_node=source,
            edge_types=edge_types,
        )
        evidence_graph_context = _build_task_evidence_graph_context(
            final_response_dict,
            confidences=confidences,
        )

        # --- SIMPLIFIED PROMPT: single user message ---
        question_text = str(messages[0]).replace("Question: ", "", 1).strip()
        prompt_content = (
            f"Other models refined their answers after seeing yours. Use their improvements to finalize your response.\n\n"
            f"Question: {question_text}\n\n"
            f"Your initial response: {initial_responses[source]}\n\n"
            f"{evidence_graph_context}\n\n"
            f"Updated responses from other models:\n{descriptions}\n\n"
            f"Support evidence should consolidate correct shared steps.\n"
            f"Challenge evidence should help identify and repair concrete mistakes, not automatically replace your answer.\n\n"
            f"{_communication_protocol()}\n\n"
            f"Write your final response, incorporating valuable refinements. "
            f"Be critical — some information may be incorrect.\n"
            f"{final_user_prompt}"
        )

        prompt = [{"role": "user", "content": prompt_content}]

        source_model_name = model_name_idx[source]
        model = model_endpoint_dict[source_model_name]['model_id']
        endpoint = model_endpoint_dict[source_model_name]['url']

        refined_source_response, _, _, input_token_count, output_token_count = generate_vllm(
            model=model,
            endpoint=endpoint,
            messages=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            debug_txt=f"[Round {round}] [(T -> S): Updating Source] ",
            seed=seed
        )

        input_token_total += input_token_count
        output_token_total += output_token_count

        final_response_dict[source] = refined_source_response

    return final_response_dict, input_token_total, output_token_total


def message_passing(model_endpoint_dict, model_name_idx, initial_responses, source_edges, target_edges, score_dict,
                     source_with_most_edges=None, messages=None,
                     temperature=0.7, max_tokens=512, round=None, final_prompt='', seed=0,
                     confidences=None, graph_build_method="original"):
    """
    Pass messages between nodes (models) to iteratively improve responses.
    Bidirectional: S->T then T->S.
    """
    final_response_dict = {}
    input_token_total = 0
    output_token_total = 0

    try:
        # Step 1: S -> T
        final_response_dict, i_t_c, o_t_c = _run_s_to_t(
            model_endpoint_dict, model_name_idx, initial_responses, target_edges, score_dict,
            final_response_dict, messages, temperature, max_tokens,
            round, final_prompt, seed, confidences, graph_build_method)
        input_token_total += i_t_c
        output_token_total += o_t_c

        after_phase1 = deepcopy(final_response_dict)

        # Step 2: T -> S
        final_response_dict, i_t_c, o_t_c = _run_t_to_s(
            model_endpoint_dict, model_name_idx, initial_responses, source_edges, score_dict,
            final_response_dict, source_with_most_edges, messages, temperature, max_tokens,
            round, final_prompt, seed, confidences, graph_build_method)
        input_token_total += i_t_c
        output_token_total += o_t_c

        return after_phase1, final_response_dict, input_token_total, output_token_total

    except Exception as e:
        print(f"Error in message passing: {e}")
        return initial_responses, initial_responses, input_token_total, output_token_total
