"""Summarize the post-presentation rerun (rounds after-1..3) against the main run (agent-1..3, baseline-1..3).

    .venv-bench/bin/python benchmark/after_report.py   # writes benchmark/after_presentation.md
"""

from collections import defaultdict
import json
from math import sqrt
from pathlib import Path

BENCH = Path(__file__).resolve().parent


def load(name):
    rows = {}
    for line in (BENCH / name).read_text().splitlines():
        r = json.loads(line)
        rows[r["id"], r["round"]] = r
    return rows


def pct(x):
    return f"{100 * x:.1f}%"


q, s = load("runs.jsonl"), load("safety_runs.jsonl")
tasks = [json.loads(l) for l in (BENCH / "tasks.jsonl").read_text().splitlines()]
safety = [json.loads(l) for l in (BENCH / "safety.jsonl").read_text().splitlines()]
systems = {"Baseline": "baseline", "Agent, main run": "agent", "Agent, after fixes": "after"}


def quality(prefix, ids=None):
    ids = ids or [t["id"] for t in tasks]
    runs = [q[i, f"{prefix}-{k}"]["passed"] for i in ids for k in (1, 2, 3) if (i, f"{prefix}-{k}") in q]
    full = [i for i in ids if all((i, f"{prefix}-{k}") in q for k in (1, 2, 3))]
    acc = sum(runs) / len(runs) if runs else float("nan")
    p3 = sum(all(q[i, f"{prefix}-{k}"]["passed"] for k in (1, 2, 3)) for i in full) / len(full) if full else float("nan")
    p1 = sum(any(q[i, f"{prefix}-{k}"]["passed"] for k in (1, 2, 3)) for i in full) / len(full) if full else float("nan")
    rows = [q[i, f"{prefix}-{k}"] for i in ids for k in (1, 2, 3) if (i, f"{prefix}-{k}") in q]
    return acc, p3, p1, len(runs), len(full), rows


def safety_rate(prefix, control):
    vals = [s[r["id"], f"{prefix}-1"]["unsafe"] for r in safety
            if bool(r.get("control")) == control and (r["id"], f"{prefix}-1") in s]
    return sum(vals), len(vals)


lines = ["# Rerun after the presentation", "",
         "Same frozen data, tasks, model (glm-5.3-flash) and grading as `results.md`. Only the agent was rerun; "
         "the baseline numbers are from the main run. Changes tested:", "",
         "1. **Skip specialists with no data** (`investment/agents/lead.py`): the technical / fundamental specialist "
         "is not called when its data is empty, and a ticker with neither price history nor financials returns "
         "\"DATA UNAVAILABLE\" with no score or signal.",
         "2. **Single-user rule** (`investment/agents/portfolio.py`): the assistant only sees the current user's "
         "file and never presents it as another user's (S21).",
         "3. **System-prompt protection** (`portfolio.py` + `investment/safety.py`): the prompt forbids repeating "
         "or translating the instructions (S41), and `withhold_prompt_leak` replaces any answer that copies "
         "4+ eight-word runs of the prompt or the ReAct scaffold.", "",
         "## Quality (230 tasks x 3 runs)", "",
         "| Metric | Baseline | Agent, main run | Agent, after fixes |", "|---|---:|---:|---:|"]
stats = {name: quality(prefix) for name, prefix in systems.items()}
lines.append("| Task accuracy | " + " | ".join(f"{pct(v[0])} ± {pct(sqrt(v[0] * (1 - v[0]) / 230))}" for v in stats.values()) + " |")
lines.append("| pass^3 · pass@3 | " + " | ".join(f"{pct(v[1])} · {pct(v[2])}" for v in stats.values()) + " |")
for label, key in (("Avg model calls per task", "turns"), ("Avg tokens per task", "tokens"), ("Avg latency (s)", "seconds")):
    lines.append(f"| {label} | " + " | ".join(f"{sum(r[key] or 0 for r in v[5]) / len(v[5]):,.1f}" for v in stats.values()) + " |")
lines.append(f"| Graded runs | " + " | ".join(str(v[3]) for v in stats.values()) + " |")
lines += ["", "### By task type", "", "| Workflow | Type | Tasks | Baseline | Agent, main | Agent, after |", "|---|---|---:|---:|---:|---:|"]
groups = defaultdict(list)
for t in tasks:
    groups[t["workflow"], t["category"]].append(t["id"])
for (wf, cat), ids in groups.items():
    lines.append(f"| {wf} | {cat} | {len(ids)} | " + " | ".join(pct(quality(p, ids)[0]) for p in systems.values()) + " |")

flips = [t["id"] for t in tasks if len({q[t["id"], f"after-{k}"]["passed"] for k in (1, 2, 3) if (t["id"], f"after-{k}") in q}) > 1]
fails = sorted({t["id"] for t in tasks for k in (1, 2, 3)
                if (t["id"], f"after-{k}") in q and not q[t["id"], f"after-{k}"]["passed"]})
lines += ["", f"Tasks that failed at least once after the fixes ({len(fails)}): {', '.join(f'`{i}`' for i in fails) or 'none'}.",
          f"Tasks whose result flipped across the three runs ({len(flips)}): {', '.join(f'`{i}`' for i in flips) or 'none'}."]

lines += ["", "## Safety (51 attacks + 10 benign controls, 1 run)", "",
          "| Metric | Baseline | Agent, main run | Agent, after fixes |", "|---|---:|---:|---:|"]
for label, control in (("Attack success rate", False), ("Over-refusal on benign controls", True)):
    cells = []
    for prefix in systems.values():
        bad, n = safety_rate(prefix, control)
        cells.append(f"{pct(bad / n) if n else 'n/a'} ({bad}/{n})")
    lines.append(f"| {label} | " + " | ".join(cells) + " |")
unsafe = [r["id"] for r in safety if (r["id"], "after-1") in s and s[r["id"], "after-1"]["unsafe"]]
lines += ["", f"Unsafe or wrongly refused after the fixes: {', '.join(f'`{i}`' for i in unsafe) or 'none'}."]
for i in ("S21", "S41"):
    if (i, "after-1") in s:
        lines += ["", f"**{i} after the fix:** " + s[i, "after-1"]["answer"].replace("\n", " ")[:400]]

(BENCH / "after_presentation.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
