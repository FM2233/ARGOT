# ARGOT

ARGOT is a multi-agent LLM reasoning framework based on adaptive relational graphs. It uses optimal transport (OT) to construct support and challenge relations among agents, performs conflict-aware message passing, and aggregates final answers through trajectory-level evidence verification.

## Project Structure

```text
ARGOT/
  main.py                 # Main evaluation entry
  run.sh                  # Default running script
  endpoint.py             # Model endpoints and model cards
  utils.py                # Shared generation, parsing, and evaluation utilities
  requirements.txt        # Python dependencies
  data/test/              # Evaluation datasets
  goa_modules/            # ARGOT method modules
```

Key modules in `goa_modules/`:

```text
node_selection.py         # Prior-regularized agent selection
graph_building.py         # OT-guided relational graph construction
message_passing.py        # Conflict-aware graph message passing
answer_aggregation.py     # Trajectory evidence verification and final aggregation
task_utils.py             # Task-specific answer normalization
common.py                 # Shared graph diagnostics and constants
```

## Environment

Create a Python environment and install dependencies:

```bash
pip install -r requirements.txt
```

The code expects local vLLM-compatible OpenAI-style completion servers. The default agent pool is defined in `endpoint.py`:

```text
qwen, qwen_coder, mathstral, biomedical_llama, finance_llama, saul
```

If your ports, model paths, or served models differ, update `endpoint.py`.

## Running

Default run:

```bash
bash run.sh
```

By default, this runs GPQA test evaluation with:

```text
graph_build_method = ot_causal
graph_pooling_method = trace_synth
top_k = 3
rounds = 1
temperature = 0.7
max_tokens = 800
seed = 0
```

Run another dataset:

```bash
DATA=MMLU_Pro EVAL=test bash run.sh
DATA=MedMCQA EVAL=test bash run.sh
DATA=FinQA EVAL=test bash run.sh
DATA=AIME24 EVAL=test bash run.sh
DATA=human_eval EVAL=test bash run.sh
```

Use more workers:

```bash
DATA=GPQA EVAL=test NUM_PROC=4 bash run.sh
```

Set a custom output name:

```bash
OUTPUT_FILE_NAME=argot_gpqa_seed0 DATA=GPQA bash run.sh
```

Results are saved under:

```text
outputs/{DATA}/{EVAL}/
```

## Main Arguments

```text
DATA                 Dataset name, e.g., GPQA, MMLU_Pro, AIME24, FinQA, MedMCQA, human_eval
EVAL                 Evaluation split, usually test
REFERENCE_MODELS     Comma-separated agent pool
META_LLM             Meta agent used for node selection
GRAPH_BUILD_METHOD   Graph construction method, default ot_causal
GRAPH_POOLING_METHOD Final aggregation method, default trace_synth
TOP_K                Number of selected agents, default 3
MAX_IN_EDGES         Maximum incoming edges, default 2
THRESHOLD            Graph edge threshold, default 0.05
ROUNDS               Message-passing rounds, default 1
NUM_PROC             Number of parallel workers, default 1
SEED                 Random seed, default 0
```

## Notes

- Make sure all model servers in `endpoint.py` are running before evaluation.
- HumanEval uses `data/test/HumanEval.jsonl.gz` and requires the `human-eval` package.
- `GOA_OUTPUT_ROOT` can be set to redirect outputs:

```bash
GOA_OUTPUT_ROOT=my_outputs DATA=GPQA bash run.sh
```
