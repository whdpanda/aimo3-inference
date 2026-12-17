"""Local research notes. Keep row-level diagnostics outside the publication bundle."""

import json
import os
from pathlib import Path

from experiments.campaign import REFERENCE_SEED
from experiments.figures import stages


def reference(data, cases):
    rows = dict(stages(data))
    outputs = {
        "correct": "对",
        "fallback": "空",
        "generation_miss": "缺",
        "selection_miss": "失",
    }
    lines = [
        "# A　推理结果复盘",
        "",
        "![各阶段失败类型](outcomes.svg)",
        "",
        "## 正确答案在哪一步丢失",
        "",
        "“空”表示没有解析到答案。“缺”表示有可解析的答案，但没有正确候选。“失”表示候选中存在正确答案，投票却选错。行号对应参考集顺序。",
        "",
        "| 行 | " + " | ".join(rows) + " |",
        "| ---: |" + " --- |" * len(rows),
    ]
    for i in range(data["inputs"]["n"]):
        lines.append(
            f"| {i + 1} | " + " | ".join(outputs[cases[k][i]] for k in rows) + " |"
        )

    def coverage(code):
        return rows[code]["correct"] + rows[code]["selection_miss"]

    def paired(a, b):
        return data["paired"][f"{a} to {b} ({REFERENCE_SEED})"]

    def ids(condition):
        return (
            "、".join(str(i + 1) for i in range(data["inputs"]["n"]) if condition(i))
            or "无"
        )

    def gained(a, b, i):
        return cases[a][i] != "correct" and cases[b][i] == "correct"

    vote = paired("S2", "S3")
    s4, s5, s6 = (rows[k] for k in ("S4", "S5", "S6"))
    lines.extend(
        [
            "",
            f"S0 到 S1 的命中变化为 {rows['S1']['correct'] - rows['S0']['correct']:+d} 题。S1 调用工具 {rows['S1']['calls']} 次，记录到 {rows['S1']['errors']} 次错误。请同时看调用次数和错误次数，开放工具不代表每题都调用了它。",
            "",
            f"从一次到八次尝试，至少出现一次正确候选的题数从 {coverage('S1')} 变为 {coverage('S2')}。最终答对数从 {rows['S1']['correct']} 变为 {rows['S2']['correct']}。两者的差距反映了投票可以挽回的题数。",
            "",
            "## 按同一道题比较",
            "",
            "![成对得失](paired.svg)",
            "",
            f"S2 到 S3 共改对 {vote['wins']} 题，改错 {vote['losses']} 题。"
            f"改对的行号为 {ids(lambda i: gained('S2', 'S3', i))}，"
            f"改错的行号为 {ids(lambda i: gained('S3', 'S2', i))}。",
            "",
            "只在这一对中固定了同一批候选。若有改错，先核查低熵错误答案是否获得过大权重。若全对错状态不变，本批没有观测到重加权的净收益。",
            "",
            f"完整提示词相对短提示词改对 {paired('S3', 'S4')['wins']} 题，改错 {paired('S3', 'S4')['losses']} 题。S3 与 S4 的无解析数分别为 {rows['S3']['fallback']} 和 {s4['fallback']}。三段提示词一起变化，不能单独归因。",
            "",
            "## 时间花在哪里",
            "",
            "![实跑成本](runtime.svg)",
            "",
            f"四票早停记录到 {s5['early_stops']} 次。S5 相对 S4 总耗时变化 {(s5['wall_s'] - s4['wall_s']) / 60:+.2f} 分钟，命中变化 {s5['correct'] - s4['correct']:+d} 题。"
            f"S4 对、S5 错的行号为 {ids(lambda i: gained('S5', 'S4', i))}。",
            "",
            f"动态预算 S6 相对 S5 总耗时变化 {(s6['wall_s'] - s5['wall_s']) / 60:+.2f} 分钟，命中变化 {s6['correct'] - s5['correct']:+d} 题。仅观察五十题预算中的前十个位置。",
            "",
            "## 下一步先检查什么",
            "",
        ]
    )
    advice = {
        "fallback": "检查空输出对应的超时、工具错误和解析失败。现有计数只能定位现象，不能直接确定原因。",
        "generation_miss": "先检查没有正确候选的题。固定这些候选时，任何只在候选中挑选的投票规则都无法补回答案。",
        "selection_miss": "先核查有正确候选却选错的题，比较各匿名候选的票数和逆熵权重，确认少数高权重答案是否改变选择。",
    }
    worst = max(s6[k] for k in advice)
    if worst:
        for k, note in advice.items():
            if s6[k] == worst:
                lines.append(f"- S6 中有 {worst} 题标为“{outputs[k]}”。{note}")
    else:
        lines.append("- 本批 S6 全部答对，无法用这十道题判断更难题上的收益。")
    lines.extend(
        [
            "",
            "这些是现有数据给出的优先核查方向。十题、单个种子不足以证明稳定提升，改错的题也应保留。",
        ]
    )
    return lines


def lora(data):
    first, last = data["windows"][0], data["windows"][-1]
    lines = [
        "# B　适配器训练与迁移",
        "",
        "![训练损失与梯度范数](training.svg)",
        "",
        f"共 {data['optimizer_steps']} 步。前四步平均损失 {first['loss']:.4g}，最后四步 {last['loss']:.4g}。每个点汇总四次更新，尖峰请查私有步骤日志。梯度范数为裁剪前的数值。",
        "",
        f"基座 {data['base_parameters']:,} 个参数，可训练 {data['trainable_parameters']:,} 个。适配器已更新且重载校验通过。训练损失只反映训练样本上的目标。",
        "",
        "![微调前后同题对照](transfer.svg)",
        "",
    ]
    for key, label in (("gsm8k", "GSM8K 留出集"), ("reference", "AIMO3 参考集")):
        r = data["evaluation"][key]
        lines.extend(
            [
                f"## {label}（{r['n']} 题）",
                "",
                f"答对 {r['before_correct']} → {r['after_correct']}，无法解析 {r['before_unparsed']} → {r['after_unparsed']}。改对 {r['wins']}，改错 {r['losses']}。",
                "",
            ]
        )
        if r["after_unparsed"] < r["before_unparsed"] and r["wins"] <= r["losses"]:
            lines.append("答案更容易解析，答对数却未增加。先分开检查格式和计算错误。")
        elif r["wins"] > r["losses"]:
            lines.append("本组观察到净增益。核对仍然改错的题，避免只记录成功案例。")
        elif r["wins"] == r["losses"]:
            lines.append("净增益为零。用改对和改错的数量区分结果互换与完全不变。")
        else:
            lines.append(
                "本组命中数下降。保留基座对照，先核查输出长度限制及任务分布差异。"
            )
        lines.append("")
    lines.append("两个题集分别判断。只在 GSM8K 上有改善时，仍缺少迁移到竞赛题的证据。")
    return lines


def entropy(data):
    ratio = data["median_speedup"]
    a, b = data["torch_ms"], data["triton_ms"]
    if ratio > 1 and b["p95"] <= a["p95"]:
        note = "两项时延都未变差。若考虑集成，下一步应计入从 Python 字典构造张量和传输的代价。"
    elif ratio > 1:
        note = "中位数更快但长尾变慢。先检查 p95 波动及调度开销。"
    else:
        note = (
            "这组输入上没有中位数优势。保留现有实现，先检查小批量时的启动和归约开销。"
        )
    return [
        "# C　熵计算",
        "",
        "![GPU 算子时延](latency.svg)",
        "",
        f"与原始算法相比，校验样例最大绝对误差 {data['max_abs_error_bits']:.4g} bit。时延按微秒报告。",
        "",
        f"PyTorch 到 Triton 的 p50 为 {a['p50'] * 1000:.4g} → {b['p50'] * 1000:.4g}，p95 为 {a['p95'] * 1000:.4g} → {b['p95'] * 1000:.4g}。中位数比值为 {ratio:.4g}。",
        "",
        note,
        "",
        "输入是已在 GPU 上的单一尺寸合成张量。这里无法推导整道题或整场比赛的加速比。",
    ]


def write_review(study, outputs, report_dir, cases=None):
    data = json.loads(outputs[f"results/{study}.json"])
    lines = (
        reference(data, cases)
        if study == "reference"
        else {"entropy": entropy, "lora": lora}[study](data)
    )
    review = report_dir.parent / "review"
    if review.resolve() == report_dir.resolve():
        raise ValueError("Separate review and public report directories")
    review.mkdir(parents=True, exist_ok=True)
    body = "\n".join(lines) + "\n"
    for name in outputs:
        if name.endswith(".svg"):
            leaf = Path(name).name
            link = (
                Path(os.path.relpath(report_dir / leaf, review))
                .as_posix()
                .replace(" ", "%20")
            )
            body = body.replace(f"]({leaf})", f"]({link})")
    path = review / f"{study}.md"
    path.write_bytes(body.encode("utf-8"))
    print("Local review", path)
