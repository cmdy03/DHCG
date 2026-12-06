# [AAAI 2027] DHCG: Dynamic Construction of Hierarchical Collaboration Graphs for LLM-Based Multi-Agent Reasoning

<div align="center">

[![Paper: arXiv 2610.07835](https://img.shields.io/badge/arXiv-2610.07835-b31b1b.svg)](https://arxiv.org/abs/2610.07835)
[![Website: DHCG](https://img.shields.io/badge/Website-DHCG-00897B.svg)](https://cmdy03.github.io/DHCG/)
[![Quickstart: Run DHCG](https://img.shields.io/badge/Quickstart-Run%20DHCG-007ec6.svg)](#install-the-client)

</div>

## Motivation

<p align="center">
  <img src="docs/figures/motivation.png" width="640" alt="Three panels compare pruning a graph template, refining a workflow of predefined operators, and building a graph from Worker feedback.">
</p>

[Figure 1](https://arxiv.org/html/2610.07835v1#S1.F1) compares three ways to organize a multi-agent system:

- **(a) Graph-based:** Start with a graph template and learn which nodes and connections to keep. The links can change, but the roles come from the template.
- **(b) Workflow-based:** Assemble and refine a sequence of predefined operators, such as a solver and a critic. The workflow specifies how those operators will work together.
- **(c) DHCG:** Build the next layer *after* seeing what the current Workers produced. Their outputs guide which roles to create, which evidence each role needs, and whether another layer is needed at all.

## Overview

DHCG constructs a hierarchical collaboration graph while a question is being solved. Each node represents a Worker with a task-specific role, and each edge specifies which earlier output that Worker receives. The graph takes shape one layer at a time through three design choices:

- **Dynamic roles and routing.** The Planner creates complementary roles for each new layer and selects the earlier outputs relevant to each role. Workers in the same layer can then reason in parallel from different evidence.
- **Adaptive graph size.** After each layer, the Planner decides whether the available evidence is sufficient. It can recruit another set of Workers or pass selected outputs to the Generator for a final answer.
- **Action-aware Planner training.** The Planner learns from alternative decisions made at the same state. Decisions to expand or stop are compared by downstream task reward; alternatives of the same action type are compared using both task reward and token cost.

## Method

<p align="center">
  <img src="docs/figures/framework.png" width="92%" alt="Top: the Planner initializes roles and uses Worker outputs to expand or finalize the graph. Bottom: alternative decisions form a trajectory tree for action-aware Planner training.">
</p>

[Figure 2](https://arxiv.org/html/2610.07835v1#S2.F2) shows how the graph is built at inference time and how the Planner learns those decisions.

- **(a) Inference:** `INIT` assigns the first Worker roles. After reading their outputs, the Planner either chooses `EXPAND` and routes selected outputs to new roles, or chooses `FINALIZE` and passes the evidence needed for the Generator to answer.
- **(b) Planner training:** Sample alternative decisions from the same state and score their downstream outcomes. When comparing `EXPAND` with `FINALIZE`, use discounted task reward without a token penalty. When comparing two decisions of the same type, also account for token cost. The resulting preference pairs train the Planner with DPO, weighted by the value gap.

[Run all seven benchmarks](#run-dhcg-on-complete-benchmarks) · [Repository structure](#repository-structure)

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

After the service check and data preparation, **evaluate all seven** with one command.

**Code execution:** HumanEval, MBPP, and KodCode run model-generated Python; use an isolated environment without credentials or sensitive files, since a timeout is not a sandbox.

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

The tree shows the `main` branch. Each of the seven evaluation benchmarks and two rollout-training benchmarks has its own adapter under `dhcg/benchmarks/`. Four evaluation files marked `[local]` appear **only after data preparation**; they are not distributed in Git.

```text
DHCG/
├── infer.py                             # run the graph and score benchmark predictions
├── generate_action_tree_rollouts.py     # collect branching Planner trajectories
├── build_action_aware_dpo_pairs.py      # compare actions by their backed-up returns
├── dpo_pair_utils.py                    # parse and group rollout records
├── train_planner_ato_dpo.py             # fit the Planner LoRA with weighted DPO
├── config/
│   └── default.yaml                     # endpoints, model aliases, decoding and tool settings
├── scripts/
│   ├── check_endpoints.py               # verify Planner, Worker and Generator connectivity
│   └── prepare_data.py                  # reconstruct local splits and verify their fingerprints
├── data/
│   ├── splits.json                      # record counts, fingerprints and reconstruction metadata
│   ├── eval/                            # seven paper evaluation splits
│   │   ├── aime_test.jsonl              # [local] AIME 2025
│   │   ├── gpqa_test.jsonl              # [local] GPQA Diamond
│   │   ├── gsm8k_test.jsonl
│   │   ├── humaneval_test.jsonl
│   │   ├── math500_test.jsonl           # [local] MATH-500
│   │   ├── mbpp_test.jsonl
│   │   └── mmlu_pro_test.jsonl          # [local] MMLU-Pro
│   ├── train/                           # two training pools for rollout collection
│   │   ├── deepmath_validate.jsonl
│   │   └── kodcode_validate.jsonl
│   ├── humaneval_public_test.jsonl      # visible tests for HumanEval
│   ├── mbpp_public_test.jsonl           # visible tests for MBPP
│   └── kodcode_public_test.jsonl        # visible tests for KodCode
├── dhcg/
│   ├── __init__.py                      # framework package
│   ├── params.py                        # benchmark registry used by the entry points
│   ├── planner_prompts.py               # Planner instructions for INIT, EXPAND and FINALIZE
│   ├── code_feedback.py                 # bounded syntax and visible-test feedback
│   ├── python_tool.py                   # optional Worker tool (off by default)
│   ├── training.py                      # tokenizer, model, LoRA and data-split helpers
│   └── benchmarks/
│       ├── __init__.py                  # benchmark adapter package
│       ├── benchmark.py                 # common adapter interface and JSONL loader
│       ├── generator_prompts.py         # answer aggregation and code extraction
│       ├── aime.py                      # AIME integer-answer parsing and scoring
│       ├── gsm8k.py                     # GSM8K numeric answers
│       ├── gpqa.py                      # GPQA multiple-choice answers
│       ├── math500.py                   # MATH-500 prompts, normalization and equivalence
│       ├── mmlu_pro.py                  # MMLU-Pro prompts and A–J answer scoring
│       ├── humaneval.py                 # HumanEval code evaluation and visible-test repair
│       ├── mbpp.py                      # MBPP code evaluation and visible-test repair
│       ├── deepmath.py                  # DeepMath rollout scoring
│       └── kodcode.py                   # KodCode prompts, visible tests and rollout scoring
├── docs/
│   └── figures/
│       ├── motivation.png               # paper Figure 1: three ways to organize agents
│       └── framework.png                # paper Figure 2: inference and Planner training
├── tests/
│   └── test_release.py                  # offline checks with synthetic data and a mock API
├── requirements.txt                     # inference and scoring
├── requirements-train.txt               # additional GPU training dependencies
├── .gitignore                           # excludes keys, local splits, weights and run outputs
├── README.md                            # setup, evaluation, training and citation
└── LICENSE                              # MIT license for original DHCG code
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

Original DHCG code: [MIT](LICENSE). Third-party materials retain their own terms; the KodCode data are for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

<details>
<summary>Third-party notices and licenses</summary>

The root MIT license applies to the DHCG authors' original code and documentation. It does not grant rights in third-party benchmarks, model weights, or pre-existing source material. This repository contains no model weights. Use the upstream papers and dataset cards when citing or redistributing data.

| Material | Attribution and terms | What DHCG distributes |
|---|---|---|
| [GSM8K](https://github.com/openai/grade-school-math) | Cobbe et al., OpenAI; [MIT notice](#gsm8k-mit-notice) | Paper evaluation subset in the DHCG schema. |
| [HumanEval](https://github.com/openai/human-eval) | Chen et al., OpenAI; [MIT notice](#humaneval-mit-notice) | Paper evaluation subset and associated visible tests. |
| [Mostly Basic Python Problems](https://huggingface.co/datasets/google-research-datasets/mbpp) | Austin et al., Google Research; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selected tasks and tests, adapted to the evaluation schema. |
| [AFlow](https://github.com/FoundationAgents/AFlow) | Zhang et al., FoundationAgents; [MIT notice](#aflow-mit-notice) | Acknowledgment for benchmark evaluation conventions and the HumanEval/MBPP visible-test collections adapted for the experiments. |
| [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) | He et al.; [MIT notice](#deepmath-mit-notice) | Selected 2,000 problems, final answers and metadata for rollout collection. |
| [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) | Xu et al.; [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | Selected 2,000 prompts with scoring tests, plus a separate derived visible-test file. The **noncommercial** condition still applies to these data. |

For [AIME 2025](https://huggingface.co/datasets/math-ai/aime25) (Mathematical Association of America), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) (Rein et al.) and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (Wang et al.), the public repository contains only reconstruction metadata and software. Obtain and use the upstream material under its terms. In particular, respect GPQA's request not to publish examples in plaintext or images online; do not post logs that reproduce the questions.

The example model is [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Model downloads, adapters, hosted providers and third-party Python dependencies are governed by their own terms.

## Third-party MIT notices

### AFlow MIT notice

MIT License

Copyright (c) 2025 FoundationAgents

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### DeepMath MIT notice

MIT License

Copyright (c) 2025 Zhiwei He

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### GSM8K MIT notice

MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### HumanEval MIT notice

The MIT License

Copyright (c) OpenAI (https://openai.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

</details>
