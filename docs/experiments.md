# Reproducing the experiments

[Inference](../results/reference.md) · [LoRA](../results/lora.md) · [Entropy reduction](../results/entropy.md) · [Run your own problems](running.md)

## Check the published results

From the repository root, run the following command with Python 3.11 or newer. It uses the standard library and the aggregate JSON files in [results](../results/).

```bash
python -m unittest discover -s tests -p "test_results.py"
```

This checks the published numbers for internal consistency and regenerates the Markdown reports and SVGs in memory. A fresh evaluation requires the models and data below. Raw traces, question text, answer keys and trained weights stay local.

## Study design

The ten [public reference problems](https://github.com/abonvalle/AIMO3-Kaggle/blob/main/data/reference.csv) are evaluated in file order. The loader checks their contents and ordering against a fixed digest. Only the problem text reaches the model. A missing prediction counts as incorrect even if the fallback integer happens to match the answer key.

The [configuration](../configs/experiments.json) defines one change at each step. The three full prompts form a single treatment. The comparison cannot separate their individual effects.

| Stage | Change from the previous stage | Measurement |
| --- | --- | --- |
| S0 | One attempt, short instruction, no tools, 300 seconds | Live |
| S1 | Allow stateful Python | Live |
| S2 | Start eight attempts and count votes | Live |
| S3 | Weight votes by inverse entropy | Replay S2 attempts in completion order |
| S4 | Use the full prompt set | Live |
| S5 | Cancel outstanding attempts when four answers agree | Live |
| S6 | Allocate 300–900 seconds per problem | Live |

The six live runs use seed 42. Each starts with a fresh 50-problem budget. S6 exercises the first ten positions, so these results say little about timing near the end of a full session. Generations and completion order can vary between runs. S3 alone holds candidates fixed and has no independent runtime.

## Execution

The experiments used one NVIDIA H100 80 GB on Linux with Python 3.12.3. Run from the repository root. Prepare only the environment and inputs for the study you need.

### Inference environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/inference.txt
python -m pip check
python -m tools.prepare_public reference
```

This stages the [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a), token encodings and reference CSV. The [downloader](../tools/prepare_public.py) verifies existing files before reuse.

**Switch to an isolated, offline environment before inference.** Model-generated Python runs with the permissions of its Jupyter workers. Keep credentials and personal files out of reach.

```bash
source .venv/bin/activate
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export REFERENCE="$PWD/data/public/reference.csv"
export WEIGHTS="$PWD/data/public/gpt-oss-120b"
export ENCODINGS="$PWD/data/public/encodings"
python -m tools.check_kernel
python -m experiments.campaign --reference "$REFERENCE" --weights "$WEIGHTS" --encodings "$ENCODINGS" --check
python -m experiments.campaign --reference "$REFERENCE" --weights "$WEIGHTS" --encodings "$ENCODINGS" --out runs/reference
python -m tools.publish_results runs/reference
```

The runner loads the model once. Repeat the command after an interruption. Completed stages are reused only when the model inventory, code, data order, packages and settings match. An interrupted stage restarts at the first row. Use a fresh output directory if any input changes.

The report validates each manifest and decision before pairing outcomes. It reads the recorded stage identifiers using the runner fingerprint and leaves the original traces untouched. The default job list contains the six live stages. For an individual run, append a flag such as `--stages S6`. The full report requires all six stages.

### LoRA and Triton environment

Use a separate environment for the two independent studies. The first install selects the same CUDA 12.8 build of PyTorch used for the measurements.

```bash
python3.12 -m venv build/study
source build/study/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0+cu128
python -m pip install -r requirements/study.txt
python -m pip check
```

### Short-answer training

The [training code](../experiments/lora.py) adapts [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) with rank-16 LoRA on the query, key, value and output projections. The base weights stay frozen. One pass over 256 [GSM8K](https://github.com/openai/grade-school-math) examples gives 32 optimizer updates. Prompt tokens are masked. The loader checks file digests, excludes normalized overlaps with evaluation questions and samples by question hash.

```bash
env -u HF_HUB_OFFLINE python -m tools.prepare_public lora
export HF_HUB_OFFLINE=1
export MODEL20="$PWD/data/public/gpt-oss-20b"
export GSM="$PWD/data/public/gsm8k"
export REFERENCE="$PWD/data/public/reference.csv"
python -m experiments.lora --model "$MODEL20" --data "$GSM" --reference "$REFERENCE" --check
python -m experiments.lora --model "$MODEL20" --data "$GSM" --reference "$REFERENCE" --out runs/lora
python -m tools.publish_study lora runs/lora
```

The base and reloaded adapter use greedy decoding with a final-channel prefix, a 256-token limit and no tools. The script verifies that the adapter changed during training and that the saved parameters match after reload. It evaluates 64 held-out GSM8K questions and the ten AIMO3 problems separately.

### Entropy reduction

The [two Triton kernels](../experiments/entropy_kernel.py) accumulate masked token contributions in tiles and reduce them to a mean in bits per attempt. The [benchmark](../experiments/entropy.py) checks the solver and PyTorch implementations on empty attempts, missing ranks, nonfinite inputs and a partial final tile. This experiment requires no model or dataset.

```bash
source build/study/bin/activate
python -m experiments.entropy --out runs/entropy
python -m tools.publish_study entropy runs/entropy
```

The timed input is a synthetic FP32 tensor with shape `[8, 4096, 5]`. Median and p95 latency cover the reduction on resident GPU tensors after warmup. Generation, parsing and transfers fall outside the timing window.

## Reading the reports

All report commands above write to `build/report/`. Use fresh run directories for the LoRA and Triton studies. Keep the adapter, step log and individual outcomes outside version control.

| Report | What to check |
| --- | --- |
| [Inference](../results/reference.json) | Count a win when the later stage solves a previously missed question. Check losses separately. A generation miss means all parsed candidates were wrong. A selection miss means the vote discarded a correct candidate. |
| [LoRA](../results/lora.json) | Compare loss across four-update windows, then check held-out gains, losses and missing answers. |
| [Triton](../results/entropy.json) | Compare median and p95 latency alongside the largest numerical discrepancy in bits. |

Inference timing includes cancellation and excludes model startup. Token counts cover collected attempts. GPU memory is sampled device-wide once per second and can miss short peaks.

## Optional CPU pilot

The [Qwen3-8B pilot](../results/pilot.json) tests answer formatting at a 256-token cap. Run a local Ollama server with `qwen3:8b` installed. The runner disables thinking and GPU use and alternates the two prompts within pairs.

```bash
python -m experiments.pilot data/public/reference.csv --out runs/pilot.jsonl
python -m experiments.pilot_report runs/pilot.jsonl --out build/report/pilot.json
```

![The concise prompt recovered four parseable outputs. Only one was correct.](../results/pilot.svg)

The shorter prompt improved coverage from 0/10 to 4/10. Three of those four outputs were wrong. The 120B study therefore tracks missing predictions separately from wrong predictions.
