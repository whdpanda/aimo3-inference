# Run the solver

[Results](../results/reference.md) · [Experiment guide](experiments.md) · [Command-line entry point](../aimo3/__main__.py)

## Prepare the model

The measured configuration used Linux, Python 3.12.3 and one H100 80 GB. The inference server and the Python workers run on the same host. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/inference.txt
python -m pip check
python -m tools.prepare_public model
python -m aimo3 --check
```

The [downloader](../tools/prepare_public.py) fetches the pinned public GPT-OSS-120B checkpoint and two token encodings. The `model` option skips all evaluation data. For the ten-question study, use `reference` in place of `model`. Both commands reuse files already present in `data/public/`.

The file check verifies the model revision, shard inventory, file digests and encodings without starting vLLM. To use a different storage directory, pass `--dest DIR` to the downloader and `--data-dir DIR` to the solver.

## Solve a problem

**Use a disposable offline environment without credentials or personal files.** The model can execute arbitrary Python with the permissions of its workers. Restrict their access to the host, filesystem and network. A namespace reset alone provides no isolation.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.check_kernel
python -m aimo3 --problem 'What is the remainder when 7^2026 is divided by 1000?'
```

For multiline input, use `python -m aimo3 < problem.txt`. To share one model server and time budget across several problems, create a UTF-8 file with one JSON object per line. Each object must have a unique string `id` and a `problem`. The loader rejects extra fields, including answer labels, and batches longer than 50 problems.

```jsonl
{"id":"a","problem":"Find the least positive multiple of both 24 and 36."}
{"id":"b","problem":"How many positive divisors does 360 have?"}
```

```bash
python -m aimo3 --jsonl problems.jsonl > answers.jsonl
```

Each output line contains the input `id`, integer `answer`, `fallback`, number of collected `attempts` and `early_stop` flag. A fallback returns zero. Check the flag to distinguish a missing answer from a genuine prediction of zero.

## Solver internals

1. [Start the server](../aimo3/runtime.py). vLLM serves a 65,536-token context on the loopback interface at port 8000. The client uses a local endpoint. Startup diagnostics go to `vllm_server.log`.
2. [Allocate time](../aimo3/config.py). A session starts with 17,400 seconds. The scheduler reserves 300 seconds per later problem, then clamps the current allowance to 300–900 seconds. Each attempt shares this deadline.
3. [Generate candidates](../aimo3/generation.py). Eight seeds produce independent conversations. Each attempt borrows a [Python worker](../aimo3/kernels.py), keeps its state across calls and returns it for reset. The [prompts](../aimo3/prompts.py) ask for a boxed integer.
4. [Stop collecting](../aimo3/solver.py). Four matching integers trigger cancellation of outstanding work. Cancellation is cooperative, so waiting for workers can extend wall time past the deadline.
5. [Choose the integer](../aimo3/selection.py). For each attempt, the solver averages the entropy contributions of the returned top-five tokens without renormalizing the missing tail. It adds `1 / max(mean_entropy_bits, 1e-9)` to that integer's score. The largest score wins. Ties favor the first integer seen in completion order.

## Checks without a model

`python -m unittest discover -s tests` uses the Python 3.11+ standard library. The optional `python -m tools.check_kernel` check starts a real Jupyter worker, evaluates a factorial, checks that state clears and shuts down the worker. It needs `jupyter_client`, `ipykernel`, `numpy`, `sympy` and `mpmath`.
