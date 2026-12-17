# How the solver reaches an answer

Which changes help GPT-OSS-120B find a correct answer, and which help it keep that answer when several attempts disagree? The model weights stay fixed throughout the study.

## What counts as a solution?

In the [Qwen3-8B pilot](pilot.json), the standard prompt produced 0 parseable answers in ten attempts. With the 80-word instruction the solver returned 4 parseable answers and solved 1/10 problems. Both conditions had a 256-token limit. Recovering a readable answer is only the first hurdle.

Each problem has four possible outcomes. The solver can return the correct integer, fail to parse any integer, generate only wrong candidates, or choose a wrong candidate despite having the right one. A fallback of zero counts as a failure even when it matches by chance.

Each live run used the same [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a).

**Measured on ten problems with seed 42.** The single-attempt baseline solved 8/10. The adaptive policy solved 10/10. Six live runs and one replay separate the intermediate decisions.

![Counts of correct answers and three failure modes](outcomes.svg)

## One attempt with Python

S0 asks for one boxed integer within 300 seconds. S1 keeps the same short instruction and deadline but gives the model a stateful Python session. A calculation can check a conjecture or eliminate an arithmetic error. Every call also consumes part of the deadline.

**S0 → S1** · 0 gained, 2 lost, 8 unchanged.

S1 made 147 tool calls and recorded 11 errors. S0 returned a parseable integer on 8/10 problems. S1 did so on 8/10, with 2 incorrect integers. The error count alone cannot tell us why a particular solution failed.

## Eight attempts

One attempt can follow an unproductive approach until time runs out. S2 starts eight attempts with different seeds under the same 300-second deadline. The most frequent integer wins. The gap between problems with a correct candidate and problems solved measures the opportunity to improve voting.

**S1 → S2** · 3 gained, 0 lost, 7 unchanged.

Correct candidates appeared on 6/10 problems with one attempt and 9/10 with eight. Majority voting retained 9 correct answers and lost 0.

![Gains and losses on the same questions](paired.svg)

## Same candidates, different vote

Several attempts can repeat the same error and outvote a correct minority answer. S3 reuses the exact S2 attempts and their completion order. Each parsed answer receives a weight of `1 / max(mean_entropy_bits, 1e-9)`. The score of an integer is the sum of its weights.

Entropy uses the five returned log probabilities at each position without renormalizing them. A confident mistake can outweigh several correct answers. The replay counts both gains and losses.

**S2 → S3** · 0 gained, 0 lost, 10 unchanged.

No problem changed correctness. Both voting rules scored the same 63 collected attempts. Only this comparison holds generation fixed. S3 has no separate runtime.

## Instructions and verification

A vote cannot recover an answer that was never proposed. S4 switches from the short instruction to the [full prompt set](../aimo3/prompts.py). It asks for alternative approaches, describes how to use Python and calls for verification. These three instructions change together.

**S3 → S4** · 0 gained, 0 lost, 10 unchanged.

With the short prompts, 9/10 problems had a parsed candidate and 9/10 had a correct one. With the full prompts, those counts were 10/10 and 9/10. The comparison cannot isolate any one instruction.

## When to stop

S4 waits for all eight attempts or the deadline. S5 requests cancellation when four completed attempts agree. Counting votes decides when to stop. Entropy weighting still decides which answer to return, so the two rules can favor different integers.

**S4 → S5** · 0 gained, 0 lost, 10 unchanged.

S5 reached four votes before collecting all attempts on 8 problems. Total solve time was 31.94 minutes for S4 and 24.33 for S5, including cancellation. The later policy used less time for the same number solved.

![Solved counts for all seven stages and wall time for the six live runs](runtime.svg)

## Time across problems

A short solution leaves unused time. S6 can spend some of it on the next problem. The scheduler begins with 17,400 seconds for 50 problems, reserves 300 seconds for each later problem and limits the current one to 900 seconds. The reference set exercises only the first ten positions.

**S5 → S6** · 1 gained, 0 lost, 9 unchanged.

S6 finished with 10/10 correct in 32.45 minutes. The added time per net additional solve was 486.9 seconds on this set.

The highest observed count was 10/10 (S6). A single question moves the result by ten percentage points. This comparison cannot establish a reliable ranking or reproduce a hidden competition score.

## How S6 runs

The [experiment definitions](../configs/experiments.json) build S6 one change at a time. The [parity test](../tests/test_variants.py) checks the resulting settings against the solver defaults.

| Decision | Implementation |
| --- | --- |
| Allocate time and start attempts | [Settings.budget](../aimo3/config.py) and [Solver.solve](../aimo3/solver.py) |
| Run Python and pass the result back to the model | [PythonPool](../aimo3/kernels.py) and [Generate](../aimo3/generation.py) |
| Stop at four votes and select the answer | [TokenEntropy, reached_quorum and choose](../aimo3/selection.py) |

[Execution guide](../docs/experiments.md#execution) · [Solver internals](../docs/running.md)

## Run totals

| Run | Source | Correct | No answer | Generation miss | Selection miss | Attempts | Tokens | Tool calls | Tool errors | Total s | Median s | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0-42 | measured | 8 | 2 | 0 | 0 | 10 | 279085 | 0 | 0 | 1348.97 | 125.97 | 79597 |
| S1-42 | measured | 6 | 2 | 2 | 0 | 10 | 208290 | 147 | 11 | 1089.54 | 56.26 | 79597 |
| S2-42 | measured | 9 | 1 | 0 | 0 | 63 | 857086 | 685 | 58 | 1988.92 | 224.27 | 79597 |
| S3-42 | replay S2 | 9 | 1 | 0 | 0 | 63 | 857086 | 685 | 58 | — | — | — |
| S4-42 | measured | 9 | 0 | 1 | 0 | 69 | 928380 | 845 | 85 | 1916.44 | 187.5 | 79597 |
| S5-42 | measured | 9 | 1 | 0 | 0 | 41 | 476538 | 372 | 43 | 1459.96 | 123.07 | 79599 |
| S6-42 | measured | 10 | 0 | 0 | 0 | 46 | 810087 | 924 | 71 | 1946.86 | 138.52 | 79599 |

## Matched outcomes

A win means the second policy solved a question the first missed.

| Contrast | Wins | Losses | Unchanged |
| --- | ---: | ---: | ---: |
| S0 to S1 (42) | 0 | 2 | 8 |
| S1 to S2 (42) | 3 | 0 | 7 |
| S2 to S3 (42) | 0 | 0 | 10 |
| S3 to S4 (42) | 0 | 0 | 10 |
| S4 to S5 (42) | 0 | 0 | 10 |
| S5 to S6 (42) | 1 | 0 | 9 |

## Measurement boundaries

A generation miss means every parsed answer was wrong. A selection miss means the vote discarded a correct candidate. A problem with no parsed answer is counted separately.
Time excludes model startup. Memory is the peak sampled device-wide footprint during each run.
Replay uses the observed prefix only. Token counts cover collected attempts and exclude abandoned work. Live timings include cancellation.
S3 reuses S2 candidates. Other comparisons use fresh generations. Completion order can vary even with a fixed seed.
The reference set is for development. These figures do not establish leaderboard performance.
