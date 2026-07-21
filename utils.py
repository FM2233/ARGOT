import os
import json
import time
import requests
from transformers import AutoTokenizer, AutoConfig
from loguru import logger
from math_verify import parse, verify
import numpy as np
import re
import torch
import logging
import random
import math

DEBUG = True

def count_tokens(text, tokenizer):
    return len(tokenizer.encode(text, add_special_tokens=False))

def setup_logger(log_path, log_name, file_name):
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    logger = logging.getLogger(log_name)
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(os.path.join(log_path, file_name))
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

def seed_everything(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def is_math_equiv(ref, pred):
    # Test math equivalence of ref and pred,
    # can also handle answer choices e.g., A vs. (A)
    try:
        if any([verify(parse(f"${ref}$"), parse(f"${pred}$")),
               verify(parse(ref), parse(pred)),
               verify(parse(ref), parse(pred.replace("\\(", "").replace("\\)", "")))]):
            return True
    except:
        return False
    return False

def remove_boxed(s):
    left = "\\boxed{"
    try:
        assert s[:len(left)] == left
        assert s[-1] == "}"
        return s[len(left):-1]
    except:
        return s

def last_boxed_only_string(string):
    if not string: return "N/A"
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return string

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx == None:
        retval = string
    else:
        retval = string[idx:right_brace_idx + 1]

    return retval

def evaluate(test_samples, pred_key='pred', is_math=False):
    num_correct = 0
    for i in test_samples:
        if is_math:
            if is_math_equiv(str(i[pred_key]), str(i['gold_answer'])):
                 num_correct += 1
        else:
            if i[pred_key] == i['gold_answer']:
                num_correct += 1
    acc = round(num_correct / len(test_samples), 4)
    return acc

def get_alphabet_choice(text, num_choice=4):
    choices = '|'.join([chr(65 + i) for i in range(num_choice)])
    if not text:
        return "N/A"

    text = str(text)

    # Prefer structured aggregation outputs. This avoids accidentally taking
    # option letters from the explanation/reason field.
    json_obj = None
    try:
        parsed = json.loads(text.strip())
        if isinstance(parsed, dict):
            json_obj = parsed
    except (json.JSONDecodeError, ValueError):
        pass
    if json_obj is None:
        fenced = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
        if fenced:
            try:
                json_obj = json.loads(fenced.group(1))
            except (json.JSONDecodeError, ValueError):
                pass
    if json_obj is None:
        start = text.find('{')
        if start != -1:
            depth = 0
            for pos in range(start, len(text)):
                if text[pos] == '{':
                    depth += 1
                elif text[pos] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            parsed = json.loads(text[start:pos + 1])
                            if isinstance(parsed, dict):
                                json_obj = parsed
                        except (json.JSONDecodeError, ValueError):
                            pass
                        break

    if isinstance(json_obj, dict):
        for key in ("answer", "selected_cluster", "winner"):
            value = json_obj.get(key)
            if isinstance(value, str):
                match = re.fullmatch(f'\\s*\\(?([{choices}])\\)?\\s*', value.strip(), flags=re.IGNORECASE)
                if match:
                    return match.group(1).upper()

    priority_patterns = [
        rf'"answer"\s*:\s*"\(?([{choices}])\)?"',
        rf'"selected_cluster"\s*:\s*"\(?([{choices}])\)?"',
        rf'\bthe\s+answer\s+is\s*\(?([{choices}])\)?',
        rf'\bfinal\s+answer\s*[:=]?\s*\(?([{choices}])\)?',
        rf'\(([{choices}])\)',
    ]
    for pattern in priority_patterns:
        match = re.findall(pattern, text, flags=re.IGNORECASE)
        if match:
            return str(match[-1]).upper()

    # Last resort: standalone capital option only, not arbitrary letters in words.
    match = re.findall(rf'\b([{choices}])\b', text)
    return match[-1] if match else "N/A"


def parse_confidence_response(response_text, data=None, num_choice=4):
    """
    Parse a JSON-formatted response containing reasoning, answer, and confidence_level.
    Returns (raw_response_text, answer, confidence) where:
      - raw_response_text: the full original response (for message passing)
      - answer: extracted answer (letter for MCQ, boxed for math, code for HumanEval)
      - confidence: float 0.0-1.0, or -1 if extraction failed

    Handles multiple formats:
      1. Clean JSON: {"reasoning": "...", "answer": "...", "confidence_level": "..."}
      2. JSON embedded in text (with preamble or markdown code blocks)
      3. Fallback: regex extraction from free-form text
    """
    if response_text is None:
        return None, "N/A", -1.0

    def extract_loose_json_scalar(field):
        pattern = rf'"{re.escape(field)}"\s*:\s*("((?:[^"\\]|\\.)*)"|[-+]?\d+(?:\.\d+)?|[^,\n\r}}]+)'
        matches = list(re.finditer(pattern, response_text, flags=re.DOTALL | re.IGNORECASE))
        if not matches:
            return None
        token = matches[-1].group(1).strip()
        if token.startswith('"') and token.endswith('"'):
            try:
                return json.loads(token)
            except (json.JSONDecodeError, ValueError):
                return token[1:-1]
        return token.strip().strip('"').strip()

    answer = None
    confidence = -1.0

    # Try to extract JSON from the response
    json_obj = None

    # Strategy 1: Direct JSON parse
    try:
        parsed = json.loads(response_text.strip())
        if isinstance(parsed, dict):
            json_obj = parsed
    except (json.JSONDecodeError, ValueError):
        pass

    # Strategy 2: Find JSON block in markdown code fence
    if json_obj is None:
        json_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_block_match:
            try:
                json_obj = json.loads(json_block_match.group(1))
            except (json.JSONDecodeError, ValueError):
                pass

    # Strategy 3: Find first {...} in the text
    if json_obj is None:
        brace_match = re.search(r'\{[^{}]*"answer"[^{}]*\}', response_text, re.DOTALL)
        if brace_match:
            try:
                json_obj = json.loads(brace_match.group(0))
            except (json.JSONDecodeError, ValueError):
                pass

    # Strategy 4: Find nested JSON (reasoning may contain braces)
    if json_obj is None:
        # Find the outermost { ... } that contains "answer"
        start = response_text.find('{')
        if start != -1:
            depth = 0
            for i in range(start, len(response_text)):
                if response_text[i] == '{':
                    depth += 1
                elif response_text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            json_obj = json.loads(response_text[start:i+1])
                        except (json.JSONDecodeError, ValueError):
                            pass
                        break

    if isinstance(json_obj, dict):
        # Extract answer
        raw_answer = json_obj.get("answer", None)
        if raw_answer is not None:
            raw_answer = str(raw_answer).strip()

            if data in ['MATH', 'MATH_sampled', 'AIME24', 'AMC23', 'FinQA']:
                # For math, the answer could be a number or expression
                answer = raw_answer
            elif data in ['human_eval']:
                answer = raw_answer
            else:
                # For MCQ, extract the letter
                choices = [chr(65 + i) for i in range(num_choice)]
                # Try to find a single letter answer
                letter_match = re.search(r'([A-Z])', raw_answer.upper())
                if letter_match and letter_match.group(1) in choices:
                    answer = letter_match.group(1)
                else:
                    answer = None

        # Extract confidence
        raw_confidence = json_obj.get("confidence_level", json_obj.get("confidence", None))
        if raw_confidence is not None:
            try:
                confidence = float(str(raw_confidence).strip())
                if confidence < 0 or confidence > 1:
                    confidence = -1.0
            except (ValueError, TypeError):
                confidence = -1.0

    if answer is None:
        raw_answer = extract_loose_json_scalar("answer")
        if raw_answer is not None:
            raw_answer = str(raw_answer).strip()
            if data in ['MATH', 'MATH_sampled', 'AIME24', 'AMC23', 'FinQA', 'human_eval']:
                answer = raw_answer
            else:
                choices = [chr(65 + i) for i in range(num_choice)]
                letter_match = re.search(r'([A-Z])', raw_answer.upper())
                if letter_match and letter_match.group(1) in choices:
                    answer = letter_match.group(1)

    # Fallback: regex extraction if JSON parsing failed
    if answer is None:
        if data in ['MATH', 'MATH_sampled', 'AIME24', 'AMC23', 'FinQA']:
            boxed = last_boxed_only_string(response_text)
            answer = remove_boxed(boxed) if boxed != response_text else "N/A"
        elif data in ['human_eval']:
            answer = extract_human_eval_completion(response_text)
        else:
            answer = get_alphabet_choice(response_text, num_choice=num_choice)

    if confidence < 0:
        # Try regex extraction of confidence from free text
        conf_match = re.search(r'"confidence_level"\s*:\s*"?([\d.]+)"?', response_text)
        if not conf_match:
            conf_match = re.search(r'confidence[:\s]+([01]\.?\d*)', response_text, re.IGNORECASE)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                if confidence < 0 or confidence > 1:
                    confidence = -1.0
            except (ValueError, TypeError):
                confidence = -1.0

    return response_text, answer, confidence


def _extract_token_logprobs(choice):
    logprobs = choice.get("logprobs") if isinstance(choice, dict) else None
    if not logprobs:
        return []

    token_logprobs = logprobs.get("token_logprobs")
    if isinstance(token_logprobs, list):
        return [float(v) for v in token_logprobs if isinstance(v, (int, float))]

    content = logprobs.get("content")
    if isinstance(content, list):
        values = []
        for item in content:
            if not isinstance(item, dict):
                continue
            value = item.get("logprob")
            if isinstance(value, (int, float)):
                values.append(float(value))
        return values

    return []


def compute_token_uncertainty_from_logprobs(token_logprobs):
    """
    Convert generated-token logprobs into a task-agnostic confidence signal.

    We use mean negative log likelihood as token-level uncertainty and map it
    to confidence with exp(-NLL), i.e. the geometric mean probability of the
    generated tokens. This does not rely on a model's self-reported confidence.
    """
    if not token_logprobs:
        return 0.5, 0.5, 0.0

    clipped = [min(0.0, float(v)) for v in token_logprobs if math.isfinite(float(v))]
    if not clipped:
        return 0.5, 0.5, 0.0

    mean_nll = -sum(clipped) / len(clipped)
    # Normalize NLL into [0, 1] with a smooth bounded map. This avoids making
    # normal multi-token reasoning look spuriously "near zero confidence".
    uncertainty = mean_nll / (1.0 + mean_nll)
    confidence = 1.0 - uncertainty
    confidence = min(max(confidence, 0.0), 1.0)
    uncertainty = min(max(uncertainty, 0.0), 1.0)
    return uncertainty, confidence, mean_nll


def extract_human_eval_completion(response: str) -> str:
    """
    Extract only the valid function implementation for HumanEval completion.

    Args:
        response (str): The model's raw output.

    Returns:
        str: The extracted function implementation.
    """
    try:
        # 1. Try to extract from ```json { "answer": "..." } ``` blocks
        json_match = re.search(r"```json\s*\n(.*?)```", response, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1).strip())
                if isinstance(parsed, dict) and "answer" in parsed:
                    response = parsed["answer"]
            except json.JSONDecodeError:
                pass

        # 2. Try to extract from inline "answer": "..." (without json fence)
        if not json_match or "answer" not in (json_match.group(1) if json_match else ""):
            inline_match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', response, re.DOTALL)
            if inline_match and not json_match:
                try:
                    answer_str = json.loads('"' + inline_match.group(1) + '"')
                    # Only use if it looks like code (contains def or return or common Python)
                    if re.search(r'\b(def |return |for |if |while |import )', answer_str):
                        response = answer_str
                except:
                    pass

        # 3. Try to extract from ```python ... ``` blocks
        python_match = re.search(r"```python\s*\n(.*?)```", response, re.DOTALL)
        if python_match:
            response = python_match.group(1).strip()

        # 4. Try to extract from generic ``` ... ``` blocks if response still looks non-code
        if not re.match(r'\s*(from |import |def |class |\s)', response):
            generic_match = re.search(r"```\s*\n(.*?)```", response, re.DOTALL)
            if generic_match:
                candidate = generic_match.group(1).strip()
                if re.search(r'\b(def |return |for |if )', candidate):
                    response = candidate

        lines = response.split("\n")
        filtered_lines = []
        for line in lines:
            stripped_line = line.strip()

            if stripped_line.startswith("print("):
                continue

            if re.match(r"^#\s*Test cases", stripped_line, re.IGNORECASE):
                continue

            filtered_lines.append(line)

        return "\n".join(filtered_lines).strip()
    except:
        return ""


def generate_vllm(
    model,
    messages,
    max_tokens=2048,
    temperature=0.8,
    streaming=False,
    endpoint=None,
    seed=0,
    debug_txt="",
    return_raw_response=False,
    logprobs=None,
):

    output = None
    case_1 = 0
    case_2 = 0

    for sleep_time in [1, 2, 4, 8, 16, 32]:

        try:
            if DEBUG:
                if isinstance(messages[0], str):
                    logger.debug(
                    f"{debug_txt}Sending messages (`{messages[-1][90:120]}...`) to `{model}`."
                    )
                else:
                    logger.debug(
                    f"{debug_txt}Sending messages (`{messages[-1]['content'][-1][90:120]}...`) to `{model}`."
                    )


            if model in ['THUDM/glm-4-9b-chat', 'internlm/internlm3-8b-instruct', 'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct']:
                tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model)

            if isinstance(messages[0], str):
                msg = [{"role": "user", "content": messages[0]}]

                if tokenizer.chat_template is None: # 'instruction-pretrain/finance-Llama3-8B'
                    prompt = ""
                    prompt += f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                    prompt += f"<|im_start|>user\n{messages[0]}<|im_end|>\n"
                    prompt += "<|im_start|>assistant\n"

                else:
                    prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

            else:
                og_prompt = None
                msg = []

                if tokenizer.chat_template is None: # 'instruction-pretrain/finance-Llama3-8B'
                    prompt = ""
                    for message in messages:
                        if message['role'] == 'system':
                            prompt += f"<|im_start|>system\n{message['content']}<|im_end|>\n"
                        elif message['role'] == 'user':
                            prompt += f"<|im_start|>user\n{message['content']}<|im_end|>\n"

                        msg.append(message)

                    prompt += "<|im_start|>assistant\n"

                else:
                    for message in messages:
                        if message['role'] == 'og_user':
                            tmp_msg = {}
                            tmp_msg['role'] = 'user'
                            tmp_msg['content'] = message['content']
                            og_content = message['content']
                            og_prompt = tokenizer.apply_chat_template(
                                [tmp_msg],
                                tokenize=False,
                                add_generation_prompt=True
                            )
                        else:
                            msg.append(message) # [{"role": "system", "content": ...}, {"role": "user", "content": ...}]

                    prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

            input_token_count = count_tokens(prompt, tokenizer)

            try:
                request_payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": (temperature if temperature > 1e-4 else 0),
                    "prompt": prompt,
                    "seed": seed
                }
                if logprobs is not None:
                    request_payload["logprobs"] = logprobs

                res = requests.post(
                    endpoint,
                    json=request_payload,
                    timeout=300
                )

                res.raise_for_status()
                res = res.json()

            except Exception as e:
                # max_token legnth issue
                logger.debug(e)
                refine_prompt = False
                if model in ['THUDM/glm-4-9b-chat', 'internlm/internlm3-8b-instruct', 'LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct']:
                    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
                else:
                    config = AutoConfig.from_pretrained(model)
                max_token_length = min(
                    int(getattr(config, "max_position_embeddings", 4096)),
                    int(os.environ.get("GOA_VLLM_MAX_MODEL_LEN", "4096")),
                )

                input_token_length = input_token_count

                if input_token_length < max_token_length:
                    logger.warning("Input Prompt Length is Fine, Reducing Output Token Length...")
                    # input prompt is fine, reduce output token
                    max_tokens = min(max_tokens, max(64, max_token_length - input_token_length - 64))
                    # max_tokens = max_token_length - input_token_length
                    case_1 += max_tokens

                    if max_tokens < 300:
                        # too short for reasoning
                        logger.warning(f"Number of Remaining Token, {max_tokens} < 300, is too small for reasoning...")
                        refine_prompt = True

                else:
                    refine_prompt = True

                if refine_prompt:

                    logger.warning(f"Truncating Prompt...")
                    # input prompt is too long, reduce system prompt
                    max_input_length = max(256, max_token_length - max_tokens - 64)

                    try:
                        if og_prompt is None:
                            if len(msg) > 1:
                                user_length = len(tokenizer.encode(msg[1]['content'])) # user content
                            elif len(msg) == 1:
                                user_length = len(tokenizer.encode(msg[0]['content'])) # user content

                            max_system_length = max_input_length - user_length - 100 # 20 as buffer
                            case_2 += max_system_length

                            if max_system_length < 0:
                                logger.warning("System message is too long, even after reduction.")
                                max_system_length = 0

                            system_content = tokenizer.encode(msg[0]['content'])
                            truncated_tokens = system_content[:max_system_length]
                            new_system_content = tokenizer.decode(truncated_tokens)

                            msg[0]['content'] = new_system_content
                        else:
                            og_user_length = len(tokenizer.encode(og_prompt))
                            max_user_length = max_input_length - og_user_length - 20 # 20 as buffer
                            case_2 += max_user_length

                            if max_user_length < 0:
                                logger.warning("System message is too long, even after reduction.")
                                max_user_length = 0

                            user_content = tokenizer.encode(msg[0]['content'])
                            truncated_tokens = user_content[-max_user_length:]
                            new_user_content = tokenizer.decode(truncated_tokens)

                            msg[0]['content'] = og_content + new_user_content

                    except Exception as e:
                        print(e)

                    if tokenizer.chat_template is None: # 'instruction-pretrain/finance-Llama3-8B'
                        prompt = ""
                        prompt += f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                        prompt += f"<|im_start|>user\n{msg[1]['content'][:max_input_length]}<|im_end|>\n"
                        prompt += "<|im_start|>assistant\n"

                    else:
                        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

                request_payload = {
                    "model": model,
                    "max_tokens": max_tokens,
                    "temperature": (temperature if temperature > 1e-4 else 0),
                    "prompt": prompt,
                    "seed": seed,
                }
                if logprobs is not None:
                    request_payload["logprobs"] = logprobs

                res = requests.post(
                    endpoint,
                    json=request_payload,
                    timeout=300
                )

                res.raise_for_status()
                res = res.json()

            output = [r['text'] for r in res['choices']]

            answer = output[0]

            output_token_count = count_tokens(answer, tokenizer)

            if DEBUG:
                logger.debug(
                f"{debug_txt} Answer: `{str(answer)[-30:]}`."
                )

            if return_raw_response:
                return answer, case_1, case_2, input_token_count, output_token_count, res

            return answer, case_1, case_2, input_token_count, output_token_count

        except Exception as e:
            logger.error(e)
            if DEBUG:
                logger.debug(f"Msgs: `{messages}`")

            logger.info(f"Retry in {sleep_time}s..")
            time.sleep(sleep_time)

    if return_raw_response:
        return None, case_1, case_2, input_token_count, 0, None

    return None, case_1, case_2, input_token_count, 0


def generate_vllm_with_token_uncertainty(
    model,
    messages,
    max_tokens=2048,
    temperature=0.8,
    streaming=False,
    endpoint=None,
    seed=0,
    debug_txt=""
):
    answer, case_1, case_2, input_token_count, output_token_count, raw_response = generate_vllm(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        streaming=streaming,
        endpoint=endpoint,
        seed=seed,
        debug_txt=debug_txt,
        return_raw_response=True,
        logprobs=1,
    )

    token_logprobs = []
    try:
        if raw_response and raw_response.get("choices"):
            token_logprobs = _extract_token_logprobs(raw_response["choices"][0])
    except Exception as e:
        logger.warning(f"{debug_txt} Failed to parse token logprobs: {e}")

    uncertainty, confidence, mean_nll = compute_token_uncertainty_from_logprobs(token_logprobs)
    stats = {
        "uncertainty": uncertainty,
        "confidence": confidence,
        "mean_nll": mean_nll,
        "num_logprob_tokens": len(token_logprobs),
    }
    return answer, case_1, case_2, input_token_count, output_token_count, stats


def extract_numbers_as_ints(text):
    """
    Extracts all numeric values from a given text and returns them as a list of integers.

    Args:
        text (str): The input text from which to extract numbers.

    Returns:
        List[int]: A list of extracted integers.
    """
    numbers = re.findall(r'\d+', text)  # Find all numeric sequences
    return list(map(int, numbers)) if numbers else -1
