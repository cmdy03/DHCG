# DHCG: Dynamic Construction of Hierarchical Collaboration Graphs for LLM-Based Multi-Agent Reasoning

**AAAI 2027** · [Paper](https://arxiv.org/abs/2610.07835) · Jie Ren, Jiakang Yuan, Chenyu Huang, Hezeer Ma, Jiayuan Fan, Tao Chen

DHCG builds a collaboration graph for each question at inference time. The **Planner** assigns Worker roles and routes their outputs; it chooses whether to expand the graph or finalize it. The **Generator** combines the selected outputs into the answer scored by the benchmark.

**To evaluate:** install the client → configure model services (local vLLM **or** an existing API) → verify connectivity → prepare the selected data → run a complete benchmark or all seven. **Training is optional.** A base Planner runs the framework, but is not the trained Planner evaluated in the main paper. Neither base weights nor a trained adapter are in this repository.

## Install the client

Use Python 3.10 or 3.11. Run the commands from the repository root. The evaluation client does not require a local GPU when it uses existing model endpoints.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Configure model access before running DHCG

Choose **one** of the following. All three roles must be configured, but they do not require three servers. The default config routes Planner to port 8000 and both Worker and Generator to port 8001. Inference does **not** start a server, download an adapter or train a Planner.

### Option A — serve locally with vLLM

Install [vLLM](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) in a **separate serving environment** compatible with your GPU/CUDA. Launch one Planner command in terminal 1 and the Worker command in terminal 2. Keep them running. These loopback addresses assume the client can reach the same host; use a private route if the client is in a separate container or on another machine.

**Terminal 1, A1: run the framework without training**, or collect initial rollouts. Serve the base model as `planner`:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8000 --served-model-name planner \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

**Terminal 1, A2: use a trained Planner instead.** Choose this *instead of A1* if you already have a compatible LoRA or have completed training below. The request model `planner` now selects the **adapter**, not the base alias `planner-base`. Use the actual adapter directory containing `adapter_config.json` and its weights; increase the rank limit if your adapter requires it. See [vLLM LoRA serving](https://docs.vllm.ai/en/stable/features/lora/).

```bash
export ATO_LORA=/absolute/path/to/planner-ato-lora
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8000 --served-model-name planner-base \
  --enable-lora --max-lora-rank 16 --lora-modules "planner=$ATO_LORA" \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

**Terminal 2: serve the unmodified Worker and Generator model** for either A1 or A2:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-8B \
  --host 127.0.0.1 --port 8001 --served-model-name worker \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

**Client terminal:** select the configuration. Loopback-only servers without authentication do not need a key. For authenticated servers, set `DHCG_API_KEY` via your secret manager and pass `--api-key "$DHCG_API_KEY"` to both servers.

```bash
export DHCG_CONFIG=config/default.yaml
```

### Option B — use existing OpenAI-compatible APIs (no local vLLM)

Copy the whole config so decoding, tool and repair settings are preserved:

```bash
cp config/default.yaml config/api.local.yaml
export DHCG_CONFIG=config/api.local.yaml
```

In that copy, edit the fields below **inside the existing three sections**. Use the provider's real HTTPS API base and exact served model IDs. Supply the keys in the environment of the client, e.g. via a secret manager; `env:NAME` tells DHCG which variable to read. Do not write a secret into the YAML. One endpoint, model or environment variable can be reused across roles. No commercial provider's API key is needed to use option A.

```yaml
planner:
  base_url: https://your-provider.example/v1
  model: your-planner-model-id
  api_key: env:PLANNER_API_KEY
  send_chat_template_kwargs: false
worker:
  base_url: https://your-provider.example/v1
  model: your-worker-model-id
  api_key: env:WORKER_API_KEY
  send_chat_template_kwargs: false
generator:
  base_url: https://your-provider.example/v1
  model: your-worker-model-id
  api_key: env:WORKER_API_KEY
  send_chat_template_kwargs: false
```

The client uses `POST /v1/chat/completions` with `messages`, `temperature`, `top_p` and `max_tokens` and expects text in `choices[0].message.content`. Supply the base URL, **not** the full completions route. Hosted models with different protocols or unsupported sampling arguments are not drop-in replacements. Changing models is supported for framework evaluation; it does not reproduce the Qwen3-8B main setup.

For an interactive **Bash** session, enter each credential without writing it in the command history. Generator uses the Worker variable in the example above:

```bash
read -rsp 'Planner API key: ' PLANNER_API_KEY; echo; export PLANNER_API_KEY
read -rsp 'Worker/Generator API key: ' WORKER_API_KEY; echo; export WORKER_API_KEY
```

### Verify the services (both options)

```bash
python scripts/check_endpoints.py --config "$DHCG_CONFIG"
```

Expect `OK planner`, `OK worker`, and `OK generator`. This makes three short, potentially billable requests using neutral text, not benchmark questions. If any fails, check server readiness, model aliases, authentication and API compatibility before launching a benchmark.

## Prepare the evaluation data

“Full benchmark” here means **every row in the paper's evaluation split**, not the full upstream corpus. The published splits total **2,955 questions** per run.

| CLI name | Paper split | Rows | Preparation |
|---|---|---:|---|
| GSM8K | GSM8K | 1,055 | Included |
| AIME | AIME 2025 I + II | 30 | Local import |
| MATH-500 | MATH-500 | 500 | Local import |
| GPQA | GPQA Diamond | 198 | Authorized local import |
| MMLU_PRO | MMLU-Pro, 50 per subject | 700 | Local import |
| HumanEval | HumanEval | 131 | Included |
| MBPP | MBPP | 341 | Included |

If evaluating only GSM8K, HumanEval or MBPP, no download is required. For all seven, obtain the [AIME 2025 JSONL](https://huggingface.co/datasets/math-ai/aime25/blob/main/test.jsonl) and the [authors’ GPQA Diamond CSV](https://huggingface.co/datasets/Idavidrein/gpqa) under their access conditions. Use the CSV with the **Pre-Revision** columns as in the experiments; the script recovers the original order of questions and options, not a new shuffle. Keep these inputs outside Git. For MATH-500 and MMLU-Pro the command below loads upstream datasets and selects the exact paper records. Use an inference endpoint authorized to process the selected benchmark, and keep predictions/traces private: they can contain evaluation questions and answers.

```bash
# Only needed for the two --hf-* data sources; not a training dependency here.
python -m pip install 'datasets>=3,<4'
python scripts/prepare_data.py \
  --aime /path/to/aime25.jsonl --gpqa-csv /path/to/gpqa_diamond.csv \
  --hf-math500 --hf-mmlu-pro
python scripts/prepare_data.py --verify eval
```

For offline use, replace the two `--hf-*` flags with `--math500 /path/to/math500.jsonl --mmlu-pro /path/to/mmlu-pro.jsonl` using upstream test rows. If you already have the unchanged paper artifact, copy the four missing `*_test.jsonl` files into `data/eval/` and run the same verifier. It checks the contents and order of all records against the submitted splits, not just counts; it refuses mismatches.

## Run DHCG on complete benchmarks

After the service check and data preparation, **evaluate all seven** with one command. Two splits execute generated Python: run the client in an unprivileged, isolated environment, with no secrets or sensitive mounts, and use a secured model gateway if authentication is required.

```bash
python infer.py \
  --datasets GSM8K,AIME,MATH-500,GPQA,MMLU_PRO,HumanEval,MBPP \
  --config "$DHCG_CONFIG" --output_dir outputs/eval/all --epoch test
```

To evaluate **one complete benchmark** (all 1,055 GSM8K questions), change only the selection and output location:

```bash
python infer.py --datasets GSM8K --config "$DHCG_CONFIG" \
  --output_dir outputs/eval/gsm8k --epoch test
```

No example above sets a sample cap. `--problem_concurrency` controls parallelism, **not** the number of questions. Read `outputs/eval/all/inference_summary-mixed-test.json`: `dataset_summaries` gives each benchmark's coverage, accuracy, average score and token counts. For a complete run, `num_problems == num_requested` and `num_failed == 0` in each dataset. For paper comparisons use the **per-benchmark** results; the pooled accuracy weights larger datasets more heavily. Keep separate output directories for different runs.

The paper averages **three inference runs with the same trained Planner**. For example, on a backend that supports seeds:

```bash
for seed in 42 43 44; do
  python infer.py --datasets GSM8K,AIME,MATH-500,GPQA,MMLU_PRO,HumanEval,MBPP \
    --config "$DHCG_CONFIG" --seed "$seed" --epoch test \
    --output_dir "outputs/eval/run-$seed" || break
done
```

**Code execution:** HumanEval, MBPP and KodCode execute generated Python. Run the evaluator/collector as an unprivileged process in a disposable sandbox with no sensitive mounts, credentials or unrestricted network; allow access only to the necessary model service via a secured gateway where needed. The built-in subprocess timeout is **not** a security sandbox. For code benchmarks, keep provider credentials outside the execution environment (for example in the gateway).

## Optional: train your own Planner

Only DeepMath and KodCode are used to collect training trajectories (2,000 problems each); the files named `*_validate.jsonl` are the **rollout pools**, not the seven evaluation splits. Install `python -m pip install -r requirements-train.txt` in a separate CUDA training environment. Keep serving resources available for collection; before the four-GPU training step, free or allocate the required devices. The pair builder itself needs no model service.

### 1. Collect branching rollouts

Use the **base** Planner service from option A1 (or its API equivalent), not the trained adapter you are trying to reproduce. Worker and Generator remain unchanged. Pass the same CLI configuration path that passed the endpoint check. The default paths are inferred from the benchmark registry: DeepMath and KodCode use the two files under `data/train/`.

```bash
python generate_action_tree_rollouts.py \
  --datasets DeepMath,KodCode \
  --task optimize \
  --config "$DHCG_CONFIG" \
  --output_dir outputs/rollouts \
  --epoch train \
  --planner_temperature 0.7 \
  --graph_num 3 \
  --expand_num 3
```

Important outputs are:

- `outputs/rollouts/stepwise_tree_nodes-train.jsonl`
- `outputs/rollouts/stepwise_trajectories-train.jsonl`
- `outputs/rollouts/stepwise_summary-train.json`

The rollout stage records terminal benchmark scores and each action's direct token cost. The recursive return is computed once, in the next stage, with the paper's `gamma=0.99` and `lambda=1e-5` settings:

```text
V_T = r - lambda * C_T
V_t = gamma * mean(V_child) - lambda * C_t
```

Cross-action pairs are oriented by discounted task reward without cost; same-action pairs use the cost-aware recursive value above.

### 2. Construct action-aware pairs

```bash
python build_action_aware_dpo_pairs.py \
  --tree_nodes outputs/rollouts/stepwise_tree_nodes-train.jsonl \
  --trajectories outputs/rollouts/stepwise_trajectories-train.jsonl \
  --output_dir outputs/preferences \
  --epoch train \
  --gamma 0.99 \
  --token_penalty 0.00001 \
  --drop_trees_with_invalid_init \
  --cross_action_margin 0.05 \
  --same_action_margin 0.03 \
  --min_descendants 3 \
  --min_finalize_descendants 1 \
  --max_cross_action_weight 1.0 \
  --max_same_action_weight 0.5 \
  --max_pairs_per_state 2 \
  --max_pairs_per_problem 30
```

The training file is `outputs/preferences/ato_dpo_pairs-train.jsonl`. Each row contains `prompt`, `chosen`, `rejected`, the comparison margin, `delta_v`, and `sample_weight`. With the paper's collected rollouts and filtering rules, this stage produced 21,582 preference pairs.

### 3. Fit and serve the Planner adapter

```bash
export BASE_MODEL=Qwen/Qwen3-8B

torchrun --nproc_per_node=4 train_planner_ato_dpo.py \
  --model_name_or_path "$BASE_MODEL" \
  --preference_data outputs/preferences/ato_dpo_pairs-train.jsonl \
  --output_dir outputs/planner-ato-lora \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 5e-6 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --beta 0.1 \
  --max_prompt_length 8192 \
  --max_length 10240 \
  --bf16 \
  --gradient_checkpointing
```

This command initializes ATO directly from the base Planner, matching the training protocol described in the paper.


The training defaults are rank 16, alpha 32 and dropout 0.05. They target the attention projections (`q_proj,k_proj,v_proj,o_proj`) **and** MLP projections (`gate_proj,up_proj,down_proj`); use `--lora_target_modules` to change this deliberately. The Worker and Generator are not fine-tuned. The original 21,582 is a reported count, not a guaranteed output from stochastic recollection. After training, restart **only the Planner** using option A2 and point `ATO_LORA` at `outputs/planner-ato-lora`; rerun the service check and the same benchmark command.

## Repository structure

```text
config/default.yaml                 # endpoints, model aliases, decoding, tools, and rollout limits
infer.py                            # graph construction, routing, generation, and benchmark evaluation
generate_action_tree_rollouts.py    # branching Planner rollouts on the two training pools
build_action_aware_dpo_pairs.py     # recursive backup and action-aware preference construction
dpo_pair_utils.py                   # shared rollout parsing, filtering, and state grouping
train_planner_ato_dpo.py            # value-weighted DPO trainer for Planner LoRA
requirements.txt                    # inference and scoring dependencies
requirements-train.txt              # extends the client dependencies for GPU training
scripts/check_endpoints.py          # check each role before spending a benchmark run
scripts/prepare_data.py             # restore local-only data and verify ordered splits
data/splits.json                    # counts, ordered split fingerprints and reconstruction metadata
data/eval/                          # *_test.jsonl for the seven benchmarks (four materialized locally)
data/train/                         # deepmath_validate.jsonl and kodcode_validate.jsonl
data/humaneval_public_test.jsonl    # visible HumanEval tests, stored separately (160 source rows)
data/mbpp_public_test.jsonl         # visible MBPP tests (428 source rows)
data/kodcode_public_test.jsonl      # visible tests for the 2,000 KodCode tasks
dhcg/
  __init__.py                       # package entry
  params.py                         # maps CLI names to dataset adapters
  planner_prompts.py                # INIT, EXPAND and FINALIZE instructions
  python_tool.py                    # optional Worker Python tool; off by default
  code_feedback.py                  # bounded syntax and visible-test feedback for code Workers
  training.py                       # shared tokenizer, model, LoRA and data-split helpers
  benchmarks/
    __init__.py, benchmark.py       # adapter package, shared interface and JSONL loading
    generator_prompts.py            # final-answer aggregation and code extraction
    aime.py, gsm8k.py, gpqa.py      # parsing and scoring for the named datasets
    math.py, math500.py             # math equivalence and MATH-500 adapter
    mmlu.py, mmlu_pro.py            # choice parsing and MMLU-Pro adapter
    humaneval.py, mbpp.py           # visible feedback and final test scoring
    apps_humaneval_like.py          # shared HumanEval-like execution helper for KodCode
    deepmath.py, kodcode.py         # adapters for the training pools
tests/test_release.py               # offline smoke tests; no weights or benchmark questions needed
LICENSE, THIRD_PARTY.md, licenses/  # original code license and separate upstream notices
```

The three public-test files are unchanged experimental inputs, not three extra benchmarks. HumanEval/MBPP allow up to two Generator repairs on available visible tests; final scoring uses the benchmark scorer. The math Worker Python tool is off and there is no extra mathematical final-verification step. To check a fresh clone offline: `python scripts/prepare_data.py --verify bundled` and `python -m unittest discover -s tests -v`.

## Citation and license

```bibtex
@article{ren2026dhcg,
  title   = {DHCG: Dynamic Construction of Hierarchical Collaboration Graphs for LLM-Based Multi-Agent Reasoning},
  author  = {Ren, Jie and Yuan, Jiakang and Huang, Chenyu and Ma, Hezeer and Fan, Jiayuan and Chen, Tao},
  journal = {arXiv preprint arXiv:2610.07835},
  year    = {2026}
}
```

Original DHCG code: [MIT](LICENSE). Third-party code, benchmarks and models are **not** relicensed by this repository; see [third-party notices](THIRD_PARTY.md), including the noncommercial terms for KodCode.
