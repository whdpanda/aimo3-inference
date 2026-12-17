"""Keep the experiment questions and the measured comparisons in one report."""

from .campaign import HF_ID, HF_REVISION, REFERENCE_SEED
from .figures import stages


def tradeoff(before, after):
    delta = after["correct"] - before["correct"]
    elapsed = after["wall_s"] - before["wall_s"]
    if delta == 0:
        if elapsed == 0:
            return "The number solved and recorded time were unchanged."
        order = "less" if elapsed < 0 else "more"
        return f"The later policy used {order} time for the same number solved."
    if delta > 0:
        if elapsed > 0:
            return f"The added time per net additional solve was {elapsed / delta:.1f} seconds on this set."
        return "The later policy solved more problems without increasing total time."
    if elapsed < 0:
        return "The time saving came with a drop in the number solved."
    return "The later policy solved fewer problems without reducing total time."


def analysis(pilot, data=None):
    """With only the pilot, describe the protocol without inferring 120B results."""
    p = pilot["conditions"]
    standard, brief = p["standard"], p["concise"]
    lines = [
        "# How the solver reaches an answer",
        "",
        "Which changes help GPT-OSS-120B find a correct answer, and which help it keep that answer when several attempts disagree? The model weights stay fixed throughout the study.",
        "",
        "## What counts as a solution?",
        "",
        f"In the [Qwen3-8B pilot](pilot.json), the standard prompt produced {standard['parsed']} parseable answers in ten attempts. "
        f"With the 80-word instruction the solver returned {brief['parsed']} parseable answers and solved {brief['correct']}/10 problems. "
        "Both conditions had a 256-token limit. Recovering a readable answer is only the first hurdle.",
        "",
        "Each problem has four possible outcomes. The solver can return the correct integer, fail to parse any integer, generate only wrong candidates, or choose a wrong candidate despite having the right one. A fallback of zero counts as a failure even when it matches by chance.",
        "",
    ]
    if data is None:
        lines += [
            "**Current evidence.** The pilot is the only completed measurement here. The sections below lay out six GPT-OSS-120B runs and one voting replay.",
            "",
        ]
    else:
        r = dict(stages(data))

        def coverage(stage):
            return r[stage]["correct"] + r[stage]["selection_miss"]

        def contrast(a, b):
            pair = data["paired"][f"{a} to {b} ({REFERENCE_SEED})"]
            wins, losses = pair["wins"], pair["losses"]
            if (
                wins - losses != r[b]["correct"] - r[a]["correct"]
                or sum(pair.values()) != 10
            ):
                raise ValueError("Paired outcomes disagree with run totals")
            return f"**{a} → {b}** · {wins} gained, {losses} lost, {pair['unchanged']} unchanged."

        if coverage("S2") != coverage("S3"):
            raise ValueError("Replay changed candidate coverage")
        lines += [
            (
                f"Each live run used the same [GPT-OSS-120B checkpoint](https://huggingface.co/openai/gpt-oss-120b/tree/{HF_REVISION})."
                if data["inputs"].get("model") == HF_ID
                else "The model came from the competition's GPT-OSS-120B default v1 mount."
            ),
            "",
            f"**Measured on ten problems with seed {REFERENCE_SEED}.** The single-attempt baseline solved {r['S0']['correct']}/10. "
            f"The adaptive policy solved {r['S6']['correct']}/10. Six live runs and one replay separate the intermediate decisions.",
            "",
            "![Counts of correct answers and three failure modes](outcomes.svg)",
            "",
        ]
    lines += [
        "## One attempt with Python",
        "",
        "S0 asks for one boxed integer within 300 seconds. S1 keeps the same short instruction and deadline but gives the model a stateful Python session. A calculation can check a conjecture or eliminate an arithmetic error. Every call also consumes part of the deadline.",
        "",
    ]
    if data is not None:
        lines += [
            contrast("S0", "S1"),
            "",
            f"S1 made {r['S1']['calls']} tool calls and recorded {r['S1']['errors']} errors. "
            f"S0 returned a parseable integer on {10 - r['S0']['fallback']}/10 problems. "
            f"S1 did so on {10 - r['S1']['fallback']}/10, with {r['S1']['generation_miss']} incorrect integers. "
            "The error count alone cannot tell us why a particular solution failed.",
            "",
        ]
    lines += [
        "## Eight attempts",
        "",
        "One attempt can follow an unproductive approach until time runs out. S2 starts eight attempts with different seeds under the same 300-second deadline. The most frequent integer wins. The gap between problems with a correct candidate and problems solved measures the opportunity to improve voting.",
        "",
    ]
    if data is not None:
        lines += [
            contrast("S1", "S2"),
            "",
            f"Correct candidates appeared on {coverage('S1')}/10 problems with one attempt and {coverage('S2')}/10 with eight. "
            f"Majority voting retained {r['S2']['correct']} correct answers and lost {r['S2']['selection_miss']}.",
            "",
            "![Gains and losses on the same questions](paired.svg)",
            "",
        ]
    lines += [
        "## Same candidates, different vote",
        "",
        "Several attempts can repeat the same error and outvote a correct minority answer. S3 reuses the exact S2 attempts and their completion order. Each parsed answer receives a weight of `1 / max(mean_entropy_bits, 1e-9)`. The score of an integer is the sum of its weights.",
        "",
        "Entropy uses the five returned log probabilities at each position without renormalizing them. A confident mistake can outweigh several correct answers. The replay counts both gains and losses.",
        "",
    ]
    if data is not None:
        vote = data["paired"][f"S2 to S3 ({REFERENCE_SEED})"]
        if vote["wins"] == vote["losses"]:
            effect = (
                "Gains and losses cancelled out."
                if vote["wins"]
                else "No problem changed correctness."
            )
        elif vote["wins"] > vote["losses"]:
            effect = "Reweighting recovered more answers than it discarded."
        else:
            effect = (
                "Majority voting retained more correct answers on these candidates."
            )
        lines += [
            contrast("S2", "S3"),
            "",
            f"{effect} Both voting rules scored the same {r['S2']['used']} collected attempts. "
            "Only this comparison holds generation fixed. S3 has no separate runtime.",
            "",
        ]
    lines += [
        "## Instructions and verification",
        "",
        "A vote cannot recover an answer that was never proposed. S4 switches from the short instruction to the [full prompt set](../aimo3/prompts.py). It asks for alternative approaches, describes how to use Python and calls for verification. These three instructions change together.",
        "",
    ]
    if data is not None:
        lines += [
            contrast("S3", "S4"),
            "",
            f"With the short prompts, {10 - r['S3']['fallback']}/10 problems had a parsed candidate and {coverage('S3')}/10 had a correct one. "
            f"With the full prompts, those counts were {10 - r['S4']['fallback']}/10 and {coverage('S4')}/10. "
            "The comparison cannot isolate any one instruction.",
            "",
        ]
    lines += [
        "## When to stop",
        "",
        "S4 waits for all eight attempts or the deadline. S5 requests cancellation when four completed attempts agree. Counting votes decides when to stop. Entropy weighting still decides which answer to return, so the two rules can favor different integers.",
        "",
    ]
    if data is not None:
        lines += [
            contrast("S4", "S5"),
            "",
            f"S5 reached four votes before collecting all attempts on {r['S5']['early_stops']} problems. "
            f"Total solve time was {r['S4']['wall_s'] / 60:.2f} minutes for S4 and {r['S5']['wall_s'] / 60:.2f} for S5, including cancellation. "
            + tradeoff(r["S4"], r["S5"]),
            "",
            "![Solved counts for all seven stages and wall time for the six live runs](runtime.svg)",
            "",
        ]
    lines += [
        "## Time across problems",
        "",
        "A short solution leaves unused time. S6 can spend some of it on the next problem. The scheduler begins with 17,400 seconds for 50 problems, reserves 300 seconds for each later problem and limits the current one to 900 seconds. The reference set exercises only the first ten positions.",
        "",
    ]
    if data is not None:
        lines += [
            contrast("S5", "S6"),
            "",
            f"S6 finished with {r['S6']['correct']}/10 correct in {r['S6']['wall_s'] / 60:.2f} minutes. "
            + tradeoff(r["S5"], r["S6"]),
            "",
        ]
        best = max(row["correct"] for row in r.values())
        leaders = ", ".join(code for code, row in r.items() if row["correct"] == best)
        lines += [
            f"The highest observed count was {best}/10 ({leaders}). "
            "A single question moves the result by ten percentage points. This comparison cannot establish a reliable ranking or reproduce a hidden competition score.",
            "",
        ]
    lines += [
        "## How S6 runs",
        "",
        "The [experiment definitions](../configs/experiments.json) build S6 one change at a time. "
        "The [parity test](../tests/test_variants.py) checks the resulting settings against the solver defaults.",
        "",
        "| Decision | Implementation |",
        "| --- | --- |",
        "| Allocate time and start attempts | [Settings.budget](../aimo3/config.py) and [Solver.solve](../aimo3/solver.py) |",
        "| Run Python and pass the result back to the model | [PythonPool](../aimo3/kernels.py) and [Generate](../aimo3/generation.py) |",
        "| Stop at four votes and select the answer | [TokenEntropy, reached_quorum and choose](../aimo3/selection.py) |",
        "",
        "[Execution guide](../docs/experiments.md#execution) · [Solver internals](../docs/running.md)",
        "",
    ]
    return lines
