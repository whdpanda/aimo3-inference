"""Deterministic, dependency-free SVG figures drawn from aggregate measurements."""

from html import escape

INK, MUTED, GRID = "#162e47", "#496179", "#e5ebf0"
TEAL, BLUE, GOLD, RED, GRAY = "#00796f", "#355b9f", "#efb851", "#b84d39", "#cbd6e0"


class Chart:
    def __init__(self, height, title, subtitle):
        self.h = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
            f'viewBox="0 0 1000 {height}" role="img" font-family="Arial, Helvetica, sans-serif">',
            f"<title>{escape(title)}</title>",
            f"<desc>{escape(subtitle)}</desc>",
        ]
        self.bar(0, 0, 1000, height, "#ffffff")
        self.bar(36, 29, 6, 29, TEAL)
        self.text(56, 53, title, 29, bold=True)
        self.text(36, 85, subtitle, 17, MUTED)

    def text(self, x, y, value, size=18, color=INK, anchor="start", bold=False):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>'
        )

    def bar(self, x, y, width, height, color):
        if width > 0:
            self.parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" fill="{color}"/>'
            )

    def legend(self, entries):
        for x, color, label in entries:
            self.bar(x, 111, 14, 14, color)
            self.text(x + 22, 124, label, 16)

    def stack(self, y, counts, colors, n, x=235, width=725):
        if sum(counts) != n or min(counts) < 0 or n <= 0:
            raise ValueError("Invalid outcome counts")
        for count, color in zip(counts, colors, strict=True):
            w = width * count / n
            self.bar(x, y - 16, w, 32, color)
            if w > 30:
                fg = INK if color in (GRAY, GOLD) else "white"
                self.text(x + w / 2, y + 6, count, 17, fg, "middle", True)
            x += w

    def finish(self, note):
        self.bar(36, self.h - 56, 928, 1, GRID)
        self.text(36, self.h - 23, note, 16, MUTED)
        return ("\n".join([*self.parts, "</svg>"]) + "\n").encode("utf-8")


def pilot(data):
    n = data["run"]["n"]
    chart = Chart(
        316,
        "Answer format under a 256-token limit",
        f"Qwen3-8B on CPU  /  {n} reference problems per prompt  /  Counts of final answers",
    )
    chart.legend(
        [
            (36, TEAL, "Correct"),
            (208, BLUE, "Parsed, incorrect"),
            (451, GRAY, "No parsed answer"),
        ]
    )
    for i, (key, label) in enumerate(
        [("standard", "Standard prompt"), ("concise", "80-word request")]
    ):
        r = data["conditions"][key]
        y = 166 + 55 * i
        chart.text(36, y + 6, label, bold=True)
        chart.stack(
            y,
            (r["correct"], r["parsed"] - r["correct"], n - r["parsed"]),
            (TEAL, BLUE, GRAY),
            n,
        )
    a, b = (data["conditions"][k] for k in ("standard", "concise"))
    return chart.finish(
        f"Token limit reached in {a['length_stops']}/{n} standard and {b['length_stops']}/{n} concise responses. Both prompts used the same problems."
    )


def stages(data):
    for key, values in data["runs"].items():
        yield key.split("-")[0], values


def outcomes(data):
    chart = Chart(
        524,
        "Where solutions were lost",
        "GPT-OSS-120B  /  Ten reference problems per condition  /  Seed 42",
    )
    chart.legend(
        [
            (36, TEAL, "Correct"),
            (201, BLUE, "No correct candidate"),
            (476, GOLD, "Lost in voting"),
            (708, GRAY, "No parsed answer"),
        ]
    )
    labels = (
        "Single",
        "Python",
        "8 attempts",
        "Reweight",
        "Full prompts",
        "Early stop",
        "Adaptive",
    )
    for i, ((code, row), label) in enumerate(zip(stages(data), labels, strict=True)):
        y = 164 + 45 * i
        chart.text(36, y + 6, code, bold=True)
        chart.text(83, y + 6, label, 17, MUTED)
        counts = [
            row[k] for k in ("correct", "generation_miss", "selection_miss", "fallback")
        ]
        chart.stack(y, counts, (TEAL, BLUE, GOLD, GRAY), row["n"])
    return chart.finish(
        "S3 reuses all S2 candidates. A missing answer counts as a failure, including when the fallback happens to match."
    )


def changes(data):
    c = Chart(
        475,
        "Which changes helped the same problems?",
        "Each comparison counts changes in correctness across the same ten problems.",
    )
    c.legend([(36, RED, "Correct to wrong"), (264, TEAL, "Wrong to correct")])
    c.text(945, 124, "Net hits", 16, MUTED, "end")
    center = 535
    max_count = max(
        1, max(max(p["wins"], p["losses"]) for p in data["paired"].values())
    )
    scale = 282 / max_count
    c.bar(center - 1, 146, 2, 251, GRAY)
    for i, (key, pair) in enumerate(data["paired"].items()):
        y = 162 + 44 * i
        lost, won = pair["losses"], pair["wins"]
        c.text(36, y + 6, key.split(" (")[0], bold=True)
        c.bar(center - lost * scale, y - 12, lost * scale, 24, RED)
        c.bar(center, y - 12, won * scale, 24, TEAL)
        c.text(center - lost * scale - 10, y + 6, lost, 17, RED, "end", True)
        c.text(center + won * scale + 10, y + 6, won, 17, TEAL, "start", True)
        c.text(
            945,
            y + 6,
            f"{won - lost:+d}" if won != lost else "0",
            anchor="end",
            bold=True,
        )
    return c.finish(
        "The remaining problems kept the same correctness status. A net change of zero can hide gains and losses."
    )


def cost(data):
    c = Chart(
        524,
        "Compute time and solved problems",
        "Six live runs and one replay  /  Total wall time over ten problems  /  Model startup excluded",
    )
    rows = list(stages(data))
    maximum = max(r["wall_s"] for _, r in rows if r["source"] == "measured") or 1
    c.text(120, 124, "Minutes", 16, BLUE, bold=True)
    c.text(672, 124, "Problems solved", 16, TEAL, bold=True)
    for i, (code, r) in enumerate(rows):
        y = 162 + 44 * i
        c.text(36, y + 6, code, bold=True)
        if r["source"] == "measured":
            c.bar(120, y - 11, 414, 22, GRID)
            c.bar(120, y - 11, 414 * r["wall_s"] / maximum, 22, BLUE)
            c.text(608, y + 6, f"{r['wall_s'] / 60:.2f}", 17, INK, "end")
        else:
            c.text(120, y + 6, "Replay of S2 candidates", 17, MUTED)
            c.text(608, y + 6, "—", 17, MUTED, "end")
        for j in range(10):
            c.bar(672 + 22 * j, y - 10, 18, 20, TEAL if j < r["correct"] else GRID)
        c.text(960, y + 6, f"{r['correct']}/10", 17, INK, "end")
    return c.finish(
        "S3 has no independent timing. S6 uses only the first ten positions of the competition budget."
    )


def training(data):
    c = Chart(
        418,
        "Training dynamics of the attention adapter",
        "GPT-OSS-20B  /  32 optimizer updates  /  Each point averages four consecutive steps",
    )
    for x, key, label, color in [
        (36, "loss", "Training loss", BLUE),
        (524, "gradient_norm", "Gradient norm before clipping", TEAL),
    ]:
        values = [row[key] for row in data["windows"]]
        peak = max(values) or 1
        c.text(x, 134, label, 19, color, bold=True)
        points = []
        for frac in [0, 0.5, 1]:
            y = 304 - frac * 134
            c.bar(x + 64, y, 357, 1, GRID)
            c.text(x + 53, y + 5, f"{peak * frac:.3g}", 14, MUTED, "end")
        for i, v in enumerate(values):
            px, py = x + 68 + i * 50, 304 - 134 * v / peak
            points.append(f"{px:.2f},{py:.2f}")
            c.text(px, 330, (i + 1) * 4, 15, MUTED, "middle")
            c.parts.append(f'<circle cx="{px}" cy="{py:.2f}" r="4.5" fill="{color}"/>')
        c.parts.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
    return c.finish(
        "Horizontal axes mark the last step in each window. Compare held-out answers separately from optimization behavior."
    )


def transfer(data):
    c = Chart(
        438,
        "Does short-answer training transfer?",
        "Greedy decoding  /  Same questions before and after adapter reload  /  256 new tokens, no tools",
    )
    c.legend(
        [
            (36, TEAL, "Correct"),
            (204, BLUE, "Parsed, incorrect"),
            (454, GRAY, "No parsed answer"),
        ]
    )
    for i, (key, label) in enumerate(
        [("gsm8k", "GSM8K"), ("reference", "AIMO3 reference")]
    ):
        r = data["evaluation"][key]
        n = r["n"]
        y = 165 + i * 116
        c.text(36, y, f"{label}    n = {n}", 18, INK, bold=True)
        c.text(958, y, f"{r['wins']} gained   /   {r['losses']} lost", 16, MUTED, "end")
        for j, (prefix, model) in enumerate([("before", "Base"), ("after", "LoRA")]):
            yc = y + 28 + 37 * j
            good, missing = r[prefix + "_correct"], r[prefix + "_unparsed"]
            c.text(36, yc + 6, model, 17)
            c.stack(
                yc,
                (good, n - good - missing, missing),
                (TEAL, BLUE, GRAY),
                n,
                x=122,
                width=716,
            )
            c.text(958, yc + 6, f"{good}/{n} right", 16, INK, "end")
    return c.finish(
        "Each bar spans its own evaluation set. Segment labels are counts. The report gives exact values for narrow segments."
    )


def latency(data):
    c = Chart(
        381,
        "GPU latency of top-five entropy reduction",
        "FP32  /  8 attempts × 4,096 positions × 5 log probabilities  /  Synthetic inputs already on GPU",
    )
    c.legend([(36, BLUE, "PyTorch"), (211, TEAL, "Triton")])
    c.text(961, 124, "Microseconds", 16, MUTED, "end")
    peak = max(data[k]["p95"] for k in ("torch_ms", "triton_ms"))
    for i, metric in enumerate(("p50", "p95")):
        y = 161 + 83 * i
        c.text(36, y + 22, metric, bold=True)
        for j, (name, color) in enumerate([("torch_ms", BLUE), ("triton_ms", TEAL)]):
            value = data[name][metric]
            c.bar(119, y + 32 * j - 12, 686 * value / peak, 24, color)
            c.text(961, y + 32 * j + 6, f"{value * 1000:.4g}", 18, INK, "end")
    return c.finish(
        f"Median ratio (PyTorch / Triton) = {data['median_speedup']:.3g}×. Maximum error vs. solver = {data['max_abs_error_bits']:.3g} bits. Excludes data transfer."
    )
