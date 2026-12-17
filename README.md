# AIMO3 inference on a single H100

How long should a math solver keep searching once several attempts agree?

With GPT-OSS-120B, stopping at four matching answers cut solve time by **23.8%** while preserving the same **9 of 10** correct answers. The adaptive time budget recovered the last answer at a cost of **8 minutes 7 seconds** across the set.

[Full analysis](results/reference.md) · [Run the solver](docs/running.md) · [Reproduce the experiments](docs/experiments.md)

## Where the time went

Each stage changes one part of the previous policy. Six runs generated answers to the same ten public AIMO3 problems on one H100 80 GB with seed 42. S3 replayed the 63 attempts collected in S2.

| Stage | Change | Solved | Total minutes |
| --- | --- | ---: | ---: |
| S0 | One attempt, no tools, 300 seconds per problem | 8/10 | 22.48 |
| [S1](results/reference.md#one-attempt-with-python) | Allow stateful Python | 6/10 | 18.16 |
| [S2](results/reference.md#eight-attempts) | Run eight attempts in parallel and take a majority vote | 9/10 | 33.15 |
| [S3](results/reference.md#same-candidates-different-vote) | Weight the same votes by inverse entropy | 9/10 | Replay |
| [S4](results/reference.md#instructions-and-verification) | Add instructions for exploration, tool use and verification | 9/10 | 31.94 |
| [S5](results/reference.md#when-to-stop) | Stop when four attempts agree | 9/10 | 24.33 |
| [S6](results/reference.md#time-across-problems) | Allocate 300–900 seconds from a shared budget | 10/10 | 32.45 |

![Outcomes by stage. Every miss came from an absent or incorrect candidate. Voting never discarded a correct answer.](results/outcomes.svg)

**The largest gain came from generating more candidates.** With Python available, a single attempt solved six problems. Eight attempts produced a correct candidate on nine, and the majority vote kept all nine. There were no selection errors for entropy weighting to fix.

**The same score hid different failures.** S4 returned a wrong integer on the one problem it missed. S5 returned no parseable answer on that problem. It stopped early on eight problems and saved 7.61 minutes overall. S6 solved all ten, but the run covered only the first ten positions of a 50-problem budget.

The [AI Mathematical Olympiad – Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) entry earned solo silver. These single-seed measurements on public problems cannot establish a hidden leaderboard score.

## How the solver chooses an answer

The [scheduler](aimo3/solver.py) starts eight attempts with different seeds and one deadline. Each attempt can run Python in its own [Jupyter session](aimo3/kernels.py) and pass the output back to [the model](aimo3/generation.py).

Four matching integers trigger cancellation. The [voting rule](aimo3/selection.py) then sums inverse-entropy weights for each integer across the collected attempts. A different integer can win if fewer attempts support it with enough confidence.

## Two related experiments

| Question | Result |
| --- | --- |
| [Does short-answer LoRA help GPT-OSS-20B?](results/lora.md) | Training loss fell from 1.1493 to 0.5829. Held-out GSM8K accuracy fell from 60/64 to 51/64. Both models scored 0/10 on AIMO3. |
| [How fast is the entropy calculation?](results/entropy.md) | On GPU-resident tensors, median latency fell from 87.04 µs in PyTorch to 9.12 µs in Triton. The 9.54× speedup covers the reduction alone. |

The 120B solver uses fixed weights and computes entropy in Python. Both experiments run independently.

## Run locally

**Check the results on CPU.** The tests use Python 3.11+ and the standard library. They exercise the solver and regenerate all three reports and seven charts from the published aggregates.

```bash
python -m unittest discover -s tests
```

**Solve a problem on GPU.** Follow the [Linux setup](docs/running.md#prepare-the-model) to install the inference dependencies and download the pinned checkpoint. The solver executes model-generated Python. Run it in a disposable offline environment without credentials or personal files.

```bash
python -m aimo3 --check
python -m aimo3 --problem 'What is the remainder when 7^2026 is divided by 1000?'
```

For multiple questions, [load a JSONL batch](docs/running.md#solve-a-problem) to share the model and time budget. The [experiment guide](docs/experiments.md#execution) covers the six live runs, voting replay, LoRA training and Triton benchmark.
