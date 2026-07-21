import json
import re
import numpy as np
from loguru import logger
from utils import (
    generate_vllm, generate_vllm_with_token_uncertainty, parse_confidence_response,
    extract_numbers_as_ints,
)
from .common import CONFIDENCE_THRESHOLD

def generate_initial_response_with_confidence(
    model_id, endpoint, instruction, data=None, num_choice=4,
    temperature=0.7, max_tokens=800, seed=0, debug_txt="",
    uncertainty_source="self_report",
):
    """
    Generate initial response and estimate confidence.

    For U-GoA, confidence can be derived from token logprobs instead of
    self-reported confidence. For the original baseline, keep the older
    self-report path so baseline comparisons are not changed.
    Returns (raw_response, answer, confidence, input_tokens, output_tokens)
    """

    if data in ['MATH', 'MATH_sampled', 'AIME24', 'AMC23', 'FinQA']:
        answer_format_hint = 'a mathematical expression or number (e.g., "42" or "3/4")'
    elif data in ['human_eval']:
        answer_format_hint = 'the completed Python function code'
    else:
        choices_str = ', '.join([chr(65 + i) for i in range(num_choice)])
        answer_format_hint = f'one of the answer choices: {choices_str}'

    if uncertainty_source == "token_logprob":
        structured_instruction = (
            f"\n\nProvide brief reasoning (2-3 key sentences), then output your final answer in JSON format:\n"
            f'{{"reasoning": "<brief reasoning>", '
            f'"answer": "<{answer_format_hint}>"}}\n'
            f"Please strictly output in JSON format."
        )
        augmented_instruction = instruction + structured_instruction

        raw_response, _, _, i_t_c, o_t_c, uncertainty_stats = generate_vllm_with_token_uncertainty(
            model=model_id,
            messages=[augmented_instruction],
            temperature=temperature,
            max_tokens=max_tokens,
            endpoint=endpoint,
            debug_txt=debug_txt,
            seed=seed
        )

        _, answer, _ = parse_confidence_response(
            raw_response, data=data, num_choice=num_choice
        )
        confidence = uncertainty_stats.get("confidence", 0.5)
        logger.info(
            f"{debug_txt}[Token Uncertainty] confidence={confidence:.4f}, "
            f"uncertainty={uncertainty_stats.get('uncertainty', 0.5):.4f}, "
            f"mean_nll={uncertainty_stats.get('mean_nll', 0.0):.4f}, "
            f"tokens={uncertainty_stats.get('num_logprob_tokens', 0)}"
        )

        return raw_response, answer, confidence, i_t_c, o_t_c

    confidence_instruction = (
        f"\n\nProvide brief reasoning (2-3 key sentences), then output your final answer in JSON format:\n"
        f'{{"reasoning": "<brief reasoning>", '
        f'"answer": "<{answer_format_hint}>", '
        f'"confidence_level": "<a float between 0.0 and 1.0>"}}\n'
        f"Please strictly output in JSON format."
    )

    augmented_instruction = instruction + confidence_instruction

    raw_response, _, _, i_t_c, o_t_c = generate_vllm(
        model=model_id,
        messages=[augmented_instruction],
        temperature=temperature,
        max_tokens=max_tokens,
        endpoint=endpoint,
        debug_txt=debug_txt,
        seed=seed
    )

    _, answer, confidence = parse_confidence_response(
        raw_response, data=data, num_choice=num_choice
    )

    return raw_response, answer, confidence, i_t_c, o_t_c


def maybe_replace_with_general(
    node_idx, node_name, confidence, models_dict, general_model_name,
    initial_responses, confidences, answers, sampled_nodes,
    instruction, data, num_choice, temperature, max_tokens, seed,
    uncertainty_source="self_report",
):
    """
    If confidence is N/A (< 0) or below threshold, replace this node with general model.
    Returns (replaced, new_input_tokens, new_output_tokens)
    """
    should_replace = (confidence < 0) or (confidence < CONFIDENCE_THRESHOLD)

    if not should_replace:
        return False, 0, 0

    # Don't replace if this node IS the general model already
    if node_name == general_model_name:
        logger.info(f"[Confidence Replace] Node {node_idx} ({node_name}) has low confidence "
                     f"({confidence}) but is already the general model. Keeping.")
        return False, 0, 0

    logger.info(f"[Confidence Replace] Node {node_idx} ({node_name}) confidence={confidence:.3f} "
                 f"< {CONFIDENCE_THRESHOLD}. Replacing with {general_model_name}.")

    general_dict = models_dict[general_model_name]

    raw_response, answer, new_confidence, i_t_c, o_t_c = generate_initial_response_with_confidence(
        model_id=general_dict["model_id"],
        endpoint=general_dict["url"],
        instruction=instruction,
        data=data,
        num_choice=num_choice,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
        debug_txt=f"[Replacement - {general_model_name} for {node_name}] ",
        uncertainty_source=uncertainty_source,
    )

    initial_responses[node_idx] = raw_response
    confidences[node_idx] = new_confidence
    answers[node_idx] = answer
    sampled_nodes[node_idx] = general_model_name

    return True, i_t_c, o_t_c


def node_sampling_model_card(model, endpoint, messages, model_info_dict, top_k=4, temperature=0.7, max_tokens=512, seed=0):
    """
    Sample top-K relevant models based on the question and model descriptions.
    Simplified prompt: single combined instruction, no repeated criteria.
    """

    input_token_total = 0
    output_token_total = 0
    node_sampling_fallback = False

    try:
        model_descriptions = [{"index": idx, "description": model_info_dict[info]["model_card"]} for idx, info in enumerate(model_info_dict)]
        max_index = len(model_descriptions) - 1

        invalid_attempts = []

        if top_k == -1:
            # Determine difficulty to set top_k
            difficulty_prompt = {
                "role": "user",
                "content": (
                    f"Rate the difficulty of this question from 1 (very easy) to 6 (very hard).\n\n"
                    f"Question: {messages[0]}\n\n"
                    f"Reply with a single number only."
                )
            }

            difficulty_response, _, _, input_token_count, output_token_count = generate_vllm(
                model=model,
                endpoint=endpoint,
                messages=[difficulty_prompt],
                max_tokens=10,
                temperature=temperature,
                debug_txt="[Node Sampling - Difficulty] ",
                seed=seed
            )

            input_token_total += input_token_count
            output_token_total += output_token_count

            difficulty_level = extract_numbers_as_ints(difficulty_response)
            if difficulty_level and 1 <= difficulty_level[0] <= 6:
                top_k = difficulty_level[0]
            else:
                top_k = 3

            print(f"[Node Sampling] Determined Difficulty: {difficulty_level} → Selecting {top_k} models.")


        max_attempts = 5
        attempts = 0

        # Build example based on top_k
        example_dict = {
            1: "0",
            2: "0,3",
            3: "0,1,5",
            4: "0,0,4,5",
            5: "0,1,2,3,5",
            6: "0,0,2,3,4,5"
        }

        while attempts < max_attempts:
            # --- SIMPLIFIED PROMPT: single user message, concise criteria ---
            prompt_content = (
                f"Select {top_k} models best suited for this question.\n\n"
                f"Question: {messages[0]}\n\n"
                f"Available models:\n{json.dumps(model_descriptions, indent=None)}\n\n"
                f"Selection criteria (in priority order):\n"
                f"1. Domain match — prefer models trained in the question's domain\n"
                f"2. Task specialization — prefer models fine-tuned for the required skill\n"
                f"3. Include at least one generalist model if applicable\n"
                f"4. Prefer larger models only when the size gap is significant\n\n"
                f"Rules:\n"
                f"- Output exactly {top_k} comma-separated indices from [0, {max_index}]\n"
                f"- You may repeat an index if the model is highly relevant\n"
                f"- No explanations\n\n"
                f"Example: {example_dict[top_k]}\n\n"
                f"Answer:"
            )

            if invalid_attempts:
                prompt_content += f"\n(Previous invalid responses: {invalid_attempts}. Fix this.)"

            prompt = [{"role": "user", "content": prompt_content}]

            sampled_indices, _, _, input_token_count, output_token_count = generate_vllm(
                model=model,
                endpoint=endpoint,
                messages=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                debug_txt="[Node Sampling] ",
                seed=seed
            )

            input_token_total += input_token_count
            output_token_total += output_token_count

            # Validate extracted indices
            pattern = re.compile(
                r'</think>\s*([\d,]+)'
                r'|(?:Answer:\s*|the answer is:\s*\n?)(\d+)'
                r'|^\s*([\d,]+)\s*$',
                re.IGNORECASE | re.MULTILINE
            )

            match = pattern.search(sampled_indices)

            if match:
                extracted = match.group(1) or match.group(2) or match.group(3)

                if ',' in extracted:
                    sampled_indices = list(map(int, extracted.split(',')))
                else:
                    sampled_indices = [int(extracted)]

                if (0 <= np.array(sampled_indices)).all() and (np.array(sampled_indices) <= max_index).all():
                    break

            # Store invalid response for feedback in the next iteration
            attempts += 1
            invalid_attempts.append(sampled_indices)
            print(f"[Node Sampling] Invalid Answer: {sampled_indices}. Retrying...")


        if attempts == max_attempts:
            sampled_indices = list(np.arange(top_k))
            node_sampling_fallback = True
            print(f"[Node Sampling] Using fallback: selecting first {top_k} models")

        # Convert extracted indices to model names
        models_list = list(model_info_dict.keys())

        try:
            sampled_nodes = list(np.array(models_list)[sampled_indices])
        except Exception as e:
            print(f"Error mapping indices to models: {e}")
            sampled_nodes = [np.array(models_list)[0]]
            node_sampling_fallback = True

        return sampled_nodes, node_sampling_fallback, input_token_total, output_token_total

    except Exception as e:
        print(f"Error in node_sampling: {e}")
        fallback_nodes = list(model_info_dict.keys())[:top_k if top_k > 0 else 3]
        return fallback_nodes, True, input_token_total, output_token_total
