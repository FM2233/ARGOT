import os
import json
import gzip
from pathlib import Path
import datasets
from fire import Fire
from functools import partial
from loguru import logger
from datasets import Dataset
import numpy as np
from copy import deepcopy
from goa_modules.answer_aggregation import graph_pooling, anchor_guided_trajectory_pooling
from goa_modules.common import get_last_graph_diagnostics
from goa_modules.graph_building import edge_sampling
from goa_modules.message_passing import message_passing
from goa_modules.node_selection import (
    generate_initial_response_with_confidence,
    node_sampling_model_card,
)
from goa_modules.task_utils import extract_math_final_answer, ensure_math_boxed_final, normalize_math_answer
from human_eval.evaluation import evaluate_functional_correctness
from utils import (
    seed_everything,
    setup_logger,
    get_alphabet_choice,
    remove_boxed,
    last_boxed_only_string,
    extract_human_eval_completion,
    evaluate,
)
from time import time
from endpoint import model_endpoint_dict

MATH_STYLE_DATASETS = {"MATH", "MATH_sampled", "AIME24", "AMC23", "FinQA"}
FINQA_TEXT_CHAR_LIMIT = 3500
OUTPUT_ROOT = os.environ.get("GOA_OUTPUT_ROOT", "outputs")


def canonicalize_data_name(data_name):
    if data_name.lower() in {"finqa", "finqa_test"}:
        return "FinQA"
    if data_name.lower() in {"amc23", "amc23_test"}:
        return "AMC23"
    return data_name


def join_finqa_text(parts):
    if not parts:
        return ""
    if isinstance(parts, str):
        return parts.strip()
    return "\n".join(str(part).strip() for part in parts if str(part).strip())


def format_finqa_table(table_rows):
    if not table_rows:
        return ""
    lines = []
    for row in table_rows:
        if isinstance(row, (list, tuple)):
            lines.append(" | ".join(str(cell).strip() for cell in row))
        else:
            lines.append(str(row).strip())
    return "\n".join(line for line in lines if line)


def resolve_finqa_text_items(sample, retrieved_items):
    text_rows = []
    text_rows.extend(sample.get("pre_text") or [])
    text_rows.extend(sample.get("post_text") or [])
    resolved = []
    for item in retrieved_items or []:
        item_id = str(item.get("ind", "")) if isinstance(item, dict) else str(item)
        if not item_id.startswith("text_"):
            continue
        try:
            idx = int(item_id.split("_", 1)[1])
        except ValueError:
            continue
        if 0 <= idx < len(text_rows):
            resolved.append(f"{item_id}: {text_rows[idx]}")
    return resolved


def resolve_finqa_table_items(sample, retrieved_items):
    table_rows = sample.get("table") or []
    resolved = []
    for item in retrieved_items or []:
        item_id = str(item.get("ind", "")) if isinstance(item, dict) else str(item)
        if not item_id.startswith("table_"):
            continue
        try:
            idx = int(item_id.split("_", 1)[1])
        except ValueError:
            continue
        if 0 <= idx < len(table_rows):
            row = table_rows[idx]
            if isinstance(row, (list, tuple)):
                row_text = " | ".join(str(cell).strip() for cell in row)
            else:
                row_text = str(row).strip()
            resolved.append(f"{item_id}: {row_text}")
    return resolved


def resolve_finqa_model_input(sample):
    qa = sample.get("qa") or {}
    resolved = []
    for item in qa.get("model_input") or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            resolved.append(f"{item[0]}: {item[1]}")
    return resolved


def trim_finqa_section(text, limit):
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n[truncated]"


def get_sample_gold_answer(sample):
    if "gold_answer" in sample:
        return sample["gold_answer"]
    qa = sample.get("qa")
    if isinstance(qa, dict):
        return qa.get("answer")
    return None


def build_finqa_instruction(sample):
    qa = sample.get("qa") or {}
    sections = []
    evidence_lines = []
    evidence_lines.extend(resolve_finqa_text_items(sample, sample.get("text_retrieved")))
    evidence_lines.extend(resolve_finqa_table_items(sample, sample.get("table_retrieved")))
    if not evidence_lines:
        evidence_lines.extend(resolve_finqa_model_input(sample))
    if not evidence_lines:
        evidence_lines.extend(resolve_finqa_text_items(sample, (sample.get("text_retrieved_all") or [])[:5]))
        evidence_lines.extend(resolve_finqa_table_items(sample, (sample.get("table_retrieved_all") or [])[:5]))
    if not evidence_lines:
        evidence_lines.extend((sample.get("pre_text") or [])[:3])
        evidence_lines.extend(format_finqa_table((sample.get("table") or [])[:6]).splitlines())
        evidence_lines.extend((sample.get("post_text") or [])[:3])

    evidence_text = join_finqa_text(evidence_lines)
    if evidence_text:
        sections.append(f"Evidence:\n{trim_finqa_section(evidence_text, FINQA_TEXT_CHAR_LIMIT)}")
    sections.append(f"Question: {qa.get('question', '')}")
    sections.append(
        "Provide your step-by-step reasoning first, and then print "
        "\"The answer is \\boxed{X}\", where X is the final numerical answer, "
        "at the end of your response."
    )
    return "\n\n".join(sections)


def load_human_eval_dataset_from_json(json_path):
    """
    Load HumanEval dataset from a local JSON file (for debug/dev).
    """
    with open(json_path, 'r') as f:
        samples = json.load(f)

    eval_set = Dataset.from_list(samples)
    eval_set = eval_set.add_column("idx", list(range(len(eval_set))))
    instructions = []
    for data in eval_set:
        prompt = data["prompt"]
        instruction = f"""
            Given the following Python function signature, complete the function to match the expected behavior.

            {prompt}

            Completed Function:
            """
        instructions.append(instruction)

    eval_set = eval_set.add_column("instruction", instructions)
    return eval_set


def load_human_eval_dataset(eval_type):
    """
    Load HumanEval dataset and prepare prompts.
    """
    local_candidates = [
        Path(__file__).resolve().parent / "data" / "human_eval" / "HumanEval.jsonl.gz",
        Path(__file__).resolve().parent / "data" / "test" / "HumanEval.jsonl.gz",
        Path(__file__).resolve().parent / "data" / "test" / "human_eval_test.json",
    ]
    for candidate in local_candidates:
        if not candidate.exists():
            continue
        try:
            if candidate.suffix == ".json":
                with open(candidate, "r", encoding="utf-8") as f:
                    samples = json.load(f)
                eval_set = Dataset.from_list(samples)
            else:
                with gzip.open(candidate, "rt", encoding="utf-8") as f:
                    samples = [json.loads(line) for line in f if line.strip()]
                eval_set = Dataset.from_list(samples)
            eval_set = eval_set.add_column("idx", list(range(len(eval_set))))
            instructions = []
            for data in eval_set:
                prompt = data["prompt"]
                instruction = f"""
        Given the following Python function signature, complete the function to match the expected behavior.

        {prompt}

        Completed Function:
        """
                instructions.append(instruction)
            eval_set = eval_set.add_column("instruction", instructions)
            return eval_set
        except Exception:
            pass

    dataset = datasets.load_dataset("openai_humaneval")
    eval_set = dataset[eval_type]

    eval_set = eval_set.add_column("idx", list(range(len(eval_set))))
    instructions = []
    for data in eval_set:
        prompt = data["prompt"]

        instruction = f"""
        Given the following Python function signature, complete the function to match the expected behavior.

        {prompt}

        Completed Function:
        """

        instructions.append(instruction)

    eval_set = eval_set.add_column("instruction", instructions)

    return eval_set

def remap_keys_and_values(edge_dict, name_map):
    return {
        name_map[key]: [name_map[v] for v in value_list]
        for key, value_list in edge_dict.items()
    }

def make_unique_node_names(sampled_nodes):
    """
    Given a list like ["qwen", "mathstral", "qwen"], returns:
      - unique_names: ["qwen_0", "mathstral", "qwen_1"]
      - unique_to_original: {"qwen_0": "qwen", "mathstral": "mathstral", "qwen_1": "qwen"}
    Only appends index suffix when a name appears more than once.
    """
    from collections import Counter
    counts = Counter(sampled_nodes)
    seen = {}
    unique_names = []
    unique_to_original = {}

    for name in sampled_nodes:
        if counts[name] > 1:
            idx = seen.get(name, 0)
            unique_name = f"{name}_{idx}"
            seen[name] = idx + 1
        else:
            unique_name = name

        unique_names.append(unique_name)
        unique_to_original[unique_name] = name

    return unique_names, unique_to_original


def use_token_logprob():
    return os.environ.get("GOA_USE_TOKEN_LOGPROB", "0").lower() in {"1", "true", "yes"}


def checkpoint_path_for(output_path):
    return f"{output_path}.checkpoint.jsonl"


def load_checkpoint_records(checkpoint_path):
    records_by_idx = {}
    if not os.path.exists(checkpoint_path):
        return records_by_idx

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "idx" not in record:
                continue
            records_by_idx[int(record["idx"])] = record

    return records_by_idx


def append_checkpoint_record(output_path, record):
    checkpoint_path = checkpoint_path_for(output_path)
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    with open(checkpoint_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def process_fn(
    item,
    data=None,
    reference_models=[],
    model_info_dict=None,
    temperature=0.7,
    max_tokens=800,
    rounds=1,
    top_k=1,
    threshold=0.1,
    meta_llm=None,
    graph_pooling_method="trace_synth",
    graph_build_method="ot_causal",
    max_in_edges=2,
    output_path=None,
    num_choice=4,
    final_prompt='',
    seed=0,
    preselected_nodes_by_idx=None,
    enable_low_conf_replacement=False,
):
    if data == "human_eval":
        task_id = item["task_id"]

    answer = None
    instruction = item["instruction"]
    input_token_total = 0
    output_token_total = 0

    start_time = time()

    reference_model_dict = model_endpoint_dict[meta_llm]
    meta_llm_model_name = reference_model_dict['model_id']
    meta_llm_model_endpoint = reference_model_dict['url']
    meta_llm_model_name_graph = meta_llm_model_name
    meta_llm_model_endpoint_graph = meta_llm_model_endpoint

    models_dict = {k: v for k, v in model_endpoint_dict.items() if k in reference_models}

    # 1. Node Sampling
    logger.info("Node Sampling")
    fallback_node_sampling = False
    idx_key = str(item["idx"]) if "idx" in item else None
    preselected_nodes = None
    if preselected_nodes_by_idx is not None and idx_key in preselected_nodes_by_idx:
        preselected_nodes = preselected_nodes_by_idx[idx_key]
    elif "preselected_nodes" in item and item["preselected_nodes"]:
        preselected_nodes = item["preselected_nodes"]

    if preselected_nodes:
        sampled_nodes = list(preselected_nodes)[:top_k]
        i_t_c = 0
        o_t_c = 0
        logger.info(f"Using preselected nodes: {sampled_nodes}")
    else:
        sampled_nodes, fallback_node_sampling, i_t_c, o_t_c = node_sampling_model_card(
            model=meta_llm_model_name,
            endpoint=meta_llm_model_endpoint,
            messages=[instruction],
            model_info_dict=models_dict,
            top_k=top_k,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed
        )

    input_token_total += i_t_c
    output_token_total += o_t_c

    logger.info(f"Sampled Nodes: {sampled_nodes}")

    logger.info("Generating initial responses for nodes")

    final_response = None
    general_model_name = meta_llm

    if len(sampled_nodes) == 1:
        ## single model case
        node = sampled_nodes[0]
        node_model_dict = models_dict[node]

        raw_resp, answer_parsed, conf, i_t_c, o_t_c = generate_initial_response_with_confidence(
            model_id=node_model_dict["model_id"],
            endpoint=node_model_dict["url"],
            instruction=instruction,
            data=data,
            num_choice=num_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            debug_txt="[Initial Response] ",
            uncertainty_source=("token_logprob" if use_token_logprob() else "self_report"),
        )
        final_response = raw_resp

        input_token_total += i_t_c
        output_token_total += o_t_c

    else:
        ## Initial Responses for Nodes (with confidence)
        initial_responses = {}
        confidences = {}
        answers_parsed = {}

        # Create unique names for duplicate nodes
        unique_names, unique_to_original = make_unique_node_names(sampled_nodes)
        model_name_idx = dict(enumerate(unique_names))
        model_idx_domains = [models_dict[unique_to_original[v]]['domain'] for k,v in model_name_idx.items()]

        for i, uname in enumerate(unique_names):
            orig_name = unique_to_original[uname]
            node_model_dict = models_dict[orig_name]
            raw_resp, answer_parsed, conf, i_t_c, o_t_c = generate_initial_response_with_confidence(
                model_id=node_model_dict["model_id"],
                endpoint=node_model_dict["url"],
                instruction=instruction,
                data=data,
                num_choice=num_choice,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                debug_txt=f"[Initial Response - {uname}] ",
                uncertainty_source=("token_logprob" if use_token_logprob() else "self_report"),
            )

            initial_responses[i] = raw_resp
            confidences[i] = conf
            answers_parsed[i] = answer_parsed

            input_token_total += i_t_c
            output_token_total += o_t_c

        logger.info(f"Initial Confidences: {dict(zip(unique_names, [confidences[i] for i in range(len(unique_names))]))}")

        replacements_log = {}
        if enable_low_conf_replacement:
            logger.warning("Low-confidence replacement is disabled in the cleaned OT+trace_synth method; ignoring flag.")
        logger.info("Low-confidence replacement disabled for this run.")

        # Rebuild model_name_idx after preserving original sampled nodes
        model_name_idx = dict(enumerate(unique_names))
        model_idx_domains = [models_dict[unique_to_original[v]]['domain'] for k,v in model_name_idx.items()]

        if replacements_log:
            logger.info(f"Replacements made: {replacements_log}")

        # Build a models_dict that maps unique names to model configs
        models_dict_unique = {uname: models_dict[unique_to_original[uname]] for uname in unique_names}

        # 2. Edge Sampling 
        logger.info("Edge Generation")

        output = edge_sampling(
            models_dict=models_dict_unique,
            model_name_idx=model_name_idx,
            initial_responses=initial_responses,
            messages=[instruction],
            threshold=threshold,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            confidences=confidences,
            answers=answers_parsed,
            graph_build_method=graph_build_method,
            max_in_edges=max_in_edges,
            num_choice=num_choice,
            task_type=data,
        )

        if not isinstance(output, tuple):
            if output == -1:
                # All models below threshold �?fallback to mean pooling of initial responses
                logger.warning("[Edge Sampling] All models pruned by threshold. Falling back to mean pooling of initial responses.")
                final_response, i_t_c, o_t_c = graph_pooling(
                    model=meta_llm_model_name_graph,
                    endpoint=meta_llm_model_endpoint_graph,
                    refined_response=initial_responses,
                    messages=[instruction],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    final_prompt=final_prompt,
                    seed=seed,
                    confidences=confidences,
                )
                input_token_total += i_t_c
                output_token_total += o_t_c
            else:
                final_response = output  # only top-1 case

        else:
            source_edges, target_edges, score_dict, score_matrix_raw, fallback_used, fallback_edge_sampling, i_t_c, o_t_c = output

            input_token_total += i_t_c
            output_token_total += o_t_c

            logger.info(f"Generated edges for Source Nodes: {source_edges} / Generated edges for Target Nodes: {target_edges}")

            source_with_most_edges = None

            # 3. Message Passing
            logger.info("Starting Message Passing")

            round_responses = deepcopy(initial_responses)
            try:
                for _round in range(rounds):
                    after_s_to_t, after_t_to_s, i_t_c, o_t_c = message_passing(
                        model_endpoint_dict=models_dict_unique,
                        model_name_idx=model_name_idx,
                        initial_responses=round_responses,
                        source_edges=source_edges,
                        target_edges=target_edges,
                        score_dict=score_dict,
                        source_with_most_edges=source_with_most_edges,
                        messages=[instruction],
                        temperature=temperature,
                        max_tokens=max_tokens,
                        round=f"{_round+1}/{rounds}",
                        final_prompt=final_prompt,
                        seed=seed,
                        confidences=confidences,
                        graph_build_method=graph_build_method,
                    )

                    input_token_total += i_t_c
                    output_token_total += o_t_c

                    round_responses = deepcopy(after_t_to_s)

                final_response_dict = round_responses

                if final_response is None:
                    # 4: Graph Pooling
                    logger.info("Graph Pooling initiated.")

                    if graph_pooling_method not in {'trace_synth', 'trace_synthesis'}:
                        logger.warning(
                            f"Unsupported pooling method '{graph_pooling_method}' in cleaned method; "
                            "using trace_synth."
                        )

                    final_response, i_t_c, o_t_c = anchor_guided_trajectory_pooling(
                        refined_response=final_response_dict,
                        model=meta_llm_model_name_graph,
                        endpoint=meta_llm_model_endpoint_graph,
                        messages=[instruction],
                        weights=score_dict,
                        confidences=confidences,
                        answers=answers_parsed,
                        num_choice=num_choice,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        final_prompt=final_prompt,
                        seed=seed,
                        node_models=sampled_nodes,
                        task_type=data,
                        initial_responses=initial_responses,
                    )

                    input_token_total += i_t_c
                    output_token_total += o_t_c

                    if final_response is None:
                        logger.warning("[Anchor Evidence Verification] Falling back to anchor synthesis because verification failed.")
                        final_response, i_t_c, o_t_c = graph_pooling(
                            model=meta_llm_model_name_graph,
                            endpoint=meta_llm_model_endpoint_graph,
                            refined_response=final_response_dict,
                            weights=score_dict,
                            messages=[instruction],
                            temperature=temperature,
                            max_tokens=max_tokens,
                            final_prompt=final_prompt,
                            seed=seed,
                            confidences=confidences,
                        )

                        input_token_total += i_t_c
                        output_token_total += o_t_c

            except Exception as e:
                logger.error(f"Error in message passing / graph pooling: {e}")
                if data in MATH_STYLE_DATASETS and final_response is None:
                    fallback_candidates = []
                    for node, candidate in (answers_parsed or {}).items():
                        parsed_candidate = extract_math_final_answer(candidate)
                        if parsed_candidate is None:
                            parsed_candidate = normalize_math_answer(candidate)
                        if parsed_candidate is None:
                            continue
                        try:
                            confidence = float(confidences.get(node, 0.5))
                        except (TypeError, ValueError):
                            confidence = 0.5
                        if confidence < 0.0 or confidence > 1.0:
                            confidence = 0.5
                        fallback_candidates.append((confidence, str(parsed_candidate)))
                    if fallback_candidates:
                        _, fallback_answer = max(fallback_candidates, key=lambda item: item[0])
                        final_response, _ = ensure_math_boxed_final("", fallback_answer=fallback_answer)
                        logger.warning(
                            "[Math Fallback] Graph pooling failed; using highest-confidence parsed agent answer."
                        )

    if final_response is None:
        final_response = ""

    if data in MATH_STYLE_DATASETS:
        final_response, normalized_math_answer = ensure_math_boxed_final(final_response)
        answer = normalized_math_answer
        if answer is None:
            answer = remove_boxed(last_boxed_only_string(final_response))
            answer = extract_math_final_answer(answer)
        if answer is None or str(answer).strip() in ("", "N/A"):
            answer = "0"
            logger.warning(f"[Final Parse] Unparseable {data} answer; defaulting to 0.")

    elif data in ['human_eval']:
        completion = extract_human_eval_completion(final_response)

        result = {
            "idx": item["idx"],
            "task_id": task_id,
            "meta_llm": meta_llm,
            "sampled_nodes": sampled_nodes,
            "final_response": final_response,
            "completion": completion,
            "graph_diagnostics": get_last_graph_diagnostics(),
        }

        if output_path:
            append_checkpoint_record(output_path, result)

        return result

    else:
        if answer is None:
            trace_diagnostics = get_last_graph_diagnostics().get("trace_synthesis", {})
            selected_answer = trace_diagnostics.get("selected_answer")
            if isinstance(selected_answer, str) and selected_answer.strip().upper() in [chr(65 + i) for i in range(num_choice)]:
                answer = selected_answer.strip().upper()
            else:
                answer = get_alphabet_choice(final_response, num_choice=num_choice)
        if answer is None or str(answer).strip() in ("", "N/A"):
            answer = np.random.choice([chr(65 + i) for i in range(num_choice)])
            
    end_time = time()
    total_time = end_time - start_time

    result = {
        "idx": item["idx"],
        "instruction": instruction,
        "meta_llm": meta_llm,
        "sampled_nodes": sampled_nodes,
        "graph_build_method": graph_build_method,
        "final_response": final_response,
        "answer": answer if answer is not None else "N/A",
        "agent_answers": {str(k): (None if v is None else str(v)) for k, v in answers_parsed.items()},
        "agent_confidences": {str(k): float(v) for k, v in confidences.items()},
        "graph_diagnostics": get_last_graph_diagnostics(),
        "replacements_log": replacements_log if 'replacements_log' in locals() else {},
    }

    if output_path:
        append_checkpoint_record(output_path, result)

    return result

def main(
    data: str = "GPQA",
    eval: str = "test",  # 'dev' or 'test'
    reference_models: str = "qwen,qwen_coder,mathstral,biomedical_llama,finance_llama,saul",
    meta_llm: str = "qwen",
    graph_pooling_method: str = "trace_synth",
    graph_build_method: str = "ot_causal",
    max_in_edges: int = 2,
    output_file_name: str = None,
    temperature: float = 0.7,
    max_tokens: int = 800,
    top_k: int = 3,
    rounds: int = 1,
    num_proc: int = 1,
    threshold: float = 0.05,
    seed: int = 0,
    node_sampling_only: bool = False,
    preselected_nodes_path: str = None,
    selected_indices_path: str = None,
    enable_low_conf_replacement: bool = False,
):

    data = canonicalize_data_name(data)
    seed_everything(seed=seed)

    output_path = f"{OUTPUT_ROOT}/{data}/{eval}/"

    global_logger = setup_logger('./logs', f'{data}', f'{data}_{eval}_num_proc_{num_proc}.txt')

    log_summary = "======================================================================================\n"

    model_kwargs = {
        "model": 'GoA',
        "data": data,
        "eval": eval,
        "seed": seed,
        "graph_pooling_method": graph_pooling_method,
        "graph_build_method": graph_build_method,
        "max_in_edges": max_in_edges,
        "top_k": top_k,
        "threshold": threshold,
        "rounds": rounds,
        "reference_models": reference_models,
        "meta_llm": meta_llm,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    log_summary += f"Model configuration: {model_kwargs}\n"

    os.makedirs(output_path, exist_ok=True)

    if output_file_name is None:
        if isinstance(reference_models, str):
            reference_models = reference_models.split(',')

        reference_model_names = ",".join(reference_models)
        meta_llm_name = meta_llm.split("/")[-1]
        output_file_name = f"goa_{graph_build_method}_r_{reference_model_names}_m_{meta_llm_name}_pooling_{graph_pooling_method}_top_k_{top_k}_t_{threshold}_n_{rounds}_seed_{seed}"
    output_path += f"{output_file_name}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if data == 'human_eval':
        output_path += "l"

    print("File will be saved:", output_path)

    if reference_models is None:
        reference_models = []
    else:
        if isinstance(reference_models, str):
            reference_models = reference_models.split(',')

    # Load dataset
    is_math = False
    num_choice = 0
    final_prompt = ''

    if data == "human_eval":
        if eval.startswith('dev'):
            eval_set = load_human_eval_dataset_from_json(os.getcwd() + f'/data/{eval}/human_eval_{eval}.json')
        else:
            eval_set = load_human_eval_dataset(eval)

    else:
        data_path = os.getcwd() + f'/data/{eval}/{data}_{eval}.json'
        with open(data_path, 'rb') as f:
            samples = json.load(f)

        if data.lower() == 'mmlu' or data.lower() == 'mmlu_sampled':
            num_choice = 4
            is_math = False
        elif data.lower() in {'mmlu_pro', 'mmlu_pro_sampled', 'mmlu_pro_sampled1050'}:
            num_choice = 10
            is_math = False
        elif data.lower() == 'gpqa' or data.lower().startswith('medmcqa'):
            num_choice = 4
            is_math = False
        elif data.lower() in {'aime24', 'amc23'}:
            num_choice = 0
            is_math = True
        elif data.lower() in ['math', 'math_sampled', 'finqa']:
            num_choice = 0
            is_math = True

        if data == "FinQA":
            eval_dict = {
                'question': [(item.get("qa") or {}).get("question", "") for item in samples],
                'gold_answer': [get_sample_gold_answer(item) for item in samples]
            }
        else:
            eval_dict = {
                'question': [item['question'] for item in samples],
                'gold_answer': [item['gold_answer'] for item in samples]
            }

        eval_set = Dataset.from_dict(eval_dict)

        if data == "FinQA":
            instructions = [build_finqa_instruction(sample) for sample in samples]

            final_prompt = (
                "Please conclude by printing \"The answer is \\boxed{X}\", "
                "where X is the final numerical answer, at the end of your response."
            )

        elif data in MATH_STYLE_DATASETS:
            instructions = [
                f"Question: {sample['question']}\n"
                f"Provide your step-by-step reasoning first, and then print \"The answer is \\boxed{{X}}\", "
                f"where X is the final answer, at the end of your response."
                for sample in samples
            ]

            final_prompt = f"Please conclude by printing \"The answer is \\boxed{{X}}\", where X is the final answer, at the end of your response."

        else:
            instructions = [
                f"Question: {sample['question']}\n"
                f"Provide your step-by-step reasoning first, and then print \"The answer is (x)\", "
                f"where x is the answer choice (one capital letter), at the end of your response."
                for sample in samples
            ]

            final_prompt = f"Please conclude by printing \"The answer is (x)\", where x is the answer choice (one capital letter), at the end of your response."

        eval_set = eval_set.add_column("idx", list(range(len(eval_set))))
        eval_set = eval_set.add_column(f"instruction", instructions)

    if selected_indices_path:
        with open(selected_indices_path, 'r', encoding='utf-8') as f:
            selected_payload = json.load(f)
        if selected_payload and isinstance(selected_payload[0], dict):
            selected_indices = {int(record["idx"]) for record in selected_payload}
        else:
            selected_indices = {int(idx) for idx in selected_payload}
        eval_set = eval_set.filter(lambda item: int(item["idx"]) in selected_indices)
        logger.info(f"Filtered eval set to {len(eval_set)} selected items from {selected_indices_path}.")

    if len(reference_models):
        logger.info(
            f"`reference_models` provided: {reference_models}. Will generate reference responses on-the-fly."
        )

    preselected_nodes_by_idx = None
    if preselected_nodes_path:
        with open(preselected_nodes_path, 'r', encoding='utf-8') as f:
            preselected_records = json.load(f)
        preselected_nodes_by_idx = {
            str(record["idx"]): record["sampled_nodes"]
            for record in preselected_records
            if "idx" in record and "sampled_nodes" in record
        }
        logger.info(f"Loaded preselected nodes for {len(preselected_nodes_by_idx)} items from {preselected_nodes_path}.")

    if node_sampling_only:
        models_dict = {k: v for k, v in model_endpoint_dict.items() if k in reference_models}
        reference_model_dict = model_endpoint_dict[meta_llm]
        node_sampling_records = []
        partial_output_path = output_path + ".jsonl"
        os.makedirs(os.path.dirname(partial_output_path), exist_ok=True)
        completed_indices = set()
        if os.path.exists(partial_output_path):
            with open(partial_output_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "idx" in record:
                        completed_indices.add(int(record["idx"]))
                        node_sampling_records.append(record)
            logger.info(f"Resuming node sampling with {len(completed_indices)} completed items.")

        for item in eval_set:
            if int(item["idx"]) in completed_indices:
                continue

            sampled_nodes, fallback_node_sampling, i_t_c, o_t_c = node_sampling_model_card(
                model=reference_model_dict['model_id'],
                endpoint=reference_model_dict['url'],
                messages=[item["instruction"]],
                model_info_dict=models_dict,
                top_k=top_k,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed
            )
            record = {
                "idx": item["idx"],
                "sampled_nodes": sampled_nodes,
                "fallback_node_sampling": fallback_node_sampling,
                "input_tokens": i_t_c,
                "output_tokens": o_t_c,
            }
            node_sampling_records.append(record)
            with open(partial_output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
                f.flush()

        node_sampling_records = sorted(node_sampling_records, key=lambda record: int(record["idx"]))
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(node_sampling_records, f, indent=2)
        logger.info(f"Node sampling results saved to {output_path}.")
        global_logger.info(log_summary + f"Node sampling results saved to {output_path}.\n")
        return

    logger.info(f"Start.")

    total_required = len(eval_set)
    checkpoint_path = checkpoint_path_for(output_path)
    checkpoint_records_by_idx = load_checkpoint_records(checkpoint_path)
    if checkpoint_records_by_idx:
        completed_indices = set(checkpoint_records_by_idx)
        logger.info(
            f"Resuming formal eval with {len(completed_indices)}/{total_required} "
            f"completed items from {checkpoint_path}."
        )
        eval_set = eval_set.filter(lambda item: int(item["idx"]) not in completed_indices)
        logger.info(f"Remaining formal eval items: {len(eval_set)}.")

    try:
        if len(eval_set):
            eval_set = eval_set.map(
                partial(
                    process_fn,
                    data=data,
                    reference_models=reference_models,
                    meta_llm=meta_llm,
                    graph_pooling_method=graph_pooling_method,
                    graph_build_method=graph_build_method,
                    max_in_edges=max_in_edges,
                    top_k=top_k,
                    threshold=threshold,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    rounds=rounds,
                    output_path=output_path,
                    num_choice=num_choice,
                    final_prompt=final_prompt,
                    seed=seed,
                    preselected_nodes_by_idx=preselected_nodes_by_idx,
                    enable_low_conf_replacement=enable_low_conf_replacement,
                ),
                batched=False,
                num_proc=num_proc,
                load_from_cache_file=False,
                remove_columns=["instruction"],
            )
            new_records = list(eval_set)
        else:
            new_records = []

    except Exception as e:
        logger.error(f"Error during eval_set.map: {e}")
        new_records = []

    all_records_by_idx = dict(checkpoint_records_by_idx)
    for record in new_records:
        if "idx" in record:
            all_records_by_idx[int(record["idx"])] = record

    final_records = [
        all_records_by_idx[idx]
        for idx in sorted(all_records_by_idx)
    ]

    if len(final_records) < total_required:
        partial_msg = (
            f"Formal eval checkpoint has {len(final_records)}/{total_required} items. "
            f"Keeping checkpoint at {checkpoint_path}; final output not written yet."
        )
        logger.warning(partial_msg)
        global_logger.info(log_summary + partial_msg + "\n")
        return

    eval_set = Dataset.from_list(final_records)

    logger.info(f"Saving outputs to {output_path}.")

    if data == "human_eval":
        with open(output_path, "w") as f:
            for r in final_records:
                f.write(json.dumps(r) + "\n")

        logger.info(f"HumanEval results written to {output_path}. Evaluating...")
        try:
            pass_at_k = evaluate_functional_correctness(sample_file=output_path, k=[1], ignore_incomplete=eval.startswith('dev'))
            human_eval_log = f"[Human-Eval] pass@1: {pass_at_k.get('pass@1', 0.0):.2%}"
            logger.info(human_eval_log)
            log_summary += human_eval_log + "\n"
        except Exception as e:
            logger.error(f"Error during HumanEval evaluation: {e}")
            log_summary += "[Human-Eval] Evaluation failed.\n"

    else:

        with open(output_path, "w") as f:
            json_str = json.dumps(final_records, indent=2)
            f.write(json_str)

        if all("gold_answer" in record for record in final_records):
            acc = evaluate(eval_set, pred_key='answer', is_math=is_math) * 100
            overall_log = f"Overall Accuracy: {acc:.2f}%\n"
            logger.info(overall_log)
            log_summary += overall_log
        else:
            missing_gold_msg = "Skipped accuracy because some final records do not contain gold_answer.\n"
            logger.warning(missing_gold_msg)
            log_summary += missing_gold_msg

    global_logger.info(log_summary)

if __name__ == "__main__":
    Fire(main)
