"""Summarize the solve-rate run's eight tries per task into solve rates, GRPO signal and episode behavior.

Run from the repository root: uv run python training/grpo/grpo_tasks/analyze.py
Writes outputs/j4/summary.md and outputs/j4/per_task.csv.
"""

import collections
import csv
import json
import re
import statistics
from pathlib import Path

J = Path("outputs/j4")
TRIES = 8
# Escaped quotes inside submit(), the pattern used in the teacher comparison
ESC = re.compile(r"""'"'"'|'\\''|\\'|\\"|[^\s(=,]''[^\s),]|'"[^"']+"'""")


def load(part):
    return [json.loads(line) for line in open(J / part / "results.jsonl")]


rows = {"smoke": load("smoke"), "main": load("main")}
episodes = rows["smoke"] + rows["main"]
groups = collections.defaultdict(list)
for r in episodes:
    groups[r["original_data"]["instance_id"].split("__t")[0]].append(r)

tasks = []
for tid, eps in groups.items():
    od = eps[0]["original_data"]
    ledgers = [e["ledger"] for e in eps]
    rewards = [L["reward"] for L in ledgers]
    subs = [
        [h["action"] for h in e["interaction_history"] if h["action"].startswith("submit(")]
        for e in eps
    ]
    tasks.append(
        dict(
            task=tid,
            part="smoke" if eps[0] in rows["smoke"] else "main",
            db=od["selected_database"],
            hidden=bool(od["knowledge_ambiguity"]),
            tries=len(eps),
            passes=sum(L["passed"] for L in ledgers),
            first_try_passed=int(
                next(
                    L["passed"]
                    for e, L in zip(eps, ledgers, strict=False)
                    if e["original_data"]["instance_id"].endswith("__t0")
                )
            ),
            reward_mean=statistics.fmean(rewards),
            reward_std=statistics.pstdev(rewards),
            rewards_differ=int(max(rewards) - min(rewards) > 1e-9),
            distinct_rewards=len({round(x, 9) for x in rewards}),
            questions=sum(L["questions"] for L in ledgers),
            asking_tries=sum(L["questions"] > 0 for L in ledgers),
            overflow=sum(L["ended_by"] == "context_overflow" for L in ledgers),
            format_end=sum(L["ended_by"] == "format_errors" for L in ledgers),
            budget_end=sum(L["ended_by"] == "budget_depleted" for L in ledgers),
            infra=sum(L["infrastructure_failure"] for L in ledgers),
            escaped=sum(any(ESC.search(s) for s in ss) for ss in subs),
            cost_mean=statistics.fmean(L["cost"] for L in ledgers),
            budget=ledgers[0]["budget"],
        )
    )
tasks.sort(key=lambda t: int(t["task"].rsplit("_", 1)[1]))

with open(J / "per_task.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(tasks[0]))
    w.writeheader()
    for t in tasks:
        w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()})

n, ne = len(tasks), len(episodes)


def pct(a, b):
    return f"{a} of {b} ({100 * a / b:.1f}%)" if b else f"{a} of 0"


band = [t for t in tasks if 1 <= t["passes"] <= TRIES - 1]
hist = collections.Counter(t["passes"] for t in tasks)
L_all = [e["ledger"] for e in episodes]
ended = collections.Counter(L["ended_by"] or "submitted" for L in L_all)
out = []
p = out.append
p("# Solve rates on BIRD training tasks\n")
p(
    f"Qwen3.5-9B, temperature 1.0, patience 6, the BIRD dev sample runs' settings otherwise; {n} tasks, {ne} episodes "
    f"(smoke {len(rows['smoke'])}, main {len(rows['main'])}). Tasks with fewer than {TRIES} tries: "
    f"{sum(t['tries'] != TRIES for t in tasks)}.\n"
)
p("## Solve rates\n")
p(
    f"Episodes passed: {pct(sum(L['passed'] for L in L_all), ne)}. Mean per-task solve rate "
    f"{statistics.fmean(t['passes'] / t['tries'] for t in tasks):.3f}. First try (__t0) alone: "
    f"{pct(sum(t['first_try_passed'] for t in tasks), n)}.\n"
)
p("| Passes of 8 | Tasks | Share |\n| --- | --- | --- |")
for k in range(TRIES + 1):
    p(f"| {k} | {hist[k]} | {100 * hist[k] / n:.1f}% |")
p("")
p(
    f"Tasks solved 1 to 7 of 8 times (10% to 90% band): {pct(len(band), n)}. "
    f"Never solved: {pct(hist[0], n)}. Always solved: {pct(hist[TRIES], n)}.\n"
)
p("## GRPO signal\n")
differ = [t for t in tasks if t["rewards_differ"]]
p(
    f"Groups whose eight rewards are not all equal: {pct(len(differ), n)}. Among 0-of-8 tasks "
    f"{pct(sum(t['rewards_differ'] for t in tasks if t['passes'] == 0), hist[0])}, among 8-of-8 tasks "
    f"{pct(sum(t['rewards_differ'] for t in tasks if t['passes'] == TRIES), hist[TRIES])}; "
    f"there the difference comes only from cost. Mean within-group reward standard deviation: "
    f"all tasks {statistics.fmean(t['reward_std'] for t in tasks):.3f}, band {statistics.fmean(t['reward_std'] for t in band):.3f}, "
    f"outside the band {statistics.fmean(t['reward_std'] for t in tasks if t not in band):.3f}.\n"
)
p("## Episode behavior\n")
q = [L["questions"] for L in L_all]
p(
    f"Questions per episode {statistics.fmean(q):.3f}; episodes that ask {pct(sum(x > 0 for x in q), ne)}; "
    f"tasks where at least one try asks {pct(sum(t['asking_tries'] > 0 for t in tasks), n)}."
)
p("Ending: " + ", ".join(f"{k} {v}" for k, v in ended.most_common()) + ".")
p(
    f"Infrastructure failures {sum(L['infrastructure_failure'] for L in L_all)}. Context overflows "
    f"{pct(ended['context_overflow'], ne)} against the 2% revisit threshold."
)
# The backslash forms are separated because the runner's argument reader often undoes them
SHELL = re.compile(r"""'"'"'|'\\''|[^\s(=,]''[^\s),]|'"[^"']+"'""")
esc_eps = [
    e
    for e in episodes
    if any(
        ESC.search(h["action"])
        for h in e["interaction_history"]
        if h["action"].startswith("submit(")
    )
]
shell_eps = [
    e
    for e in esc_eps
    if any(
        SHELL.search(h["action"])
        for h in e["interaction_history"]
        if h["action"].startswith("submit(")
    )
]
clean = ne - len(esc_eps)
p(
    f"Episodes with an escaped quote in a submit: {pct(len(esc_eps), ne)}, of which passed "
    f"{pct(sum(e['ledger']['passed'] for e in esc_eps), len(esc_eps))}; with a shell, doubled or quoted-double form "
    f"{pct(len(shell_eps), ne)}, passed {pct(sum(e['ledger']['passed'] for e in shell_eps), len(shell_eps))}; "
    f"episodes without escapes passed {pct(sum(L['passed'] for L in L_all) - sum(e['ledger']['passed'] for e in esc_eps), clean)}."
)
edge = [t for t in tasks if t["passes"] in (0, TRIES)]
p(
    f"In 0-of-8 and 8-of-8 groups the reward range comes from cost alone, mean range "
    f"{statistics.fmean(max(e['ledger']['reward'] for e in groups[t['task']]) - min(e['ledger']['reward'] for e in groups[t['task']]) for t in edge):.3f}."
)
p(
    f"Mean cost {statistics.fmean(L['cost'] for L in L_all):.2f} of mean budget "
    f"{statistics.fmean(L['budget'] for L in L_all):.2f}; first-submission pass "
    f"{pct(sum(bool(L['first_submission_passed']) for L in L_all), ne)}; mean reward {statistics.fmean(L['reward'] for L in L_all):.3f}."
)
p(
    f"Agent tokens per episode: {statistics.fmean(L['agent']['input_tokens'] for L in L_all) / 1000:.1f}k input, "
    f"{statistics.fmean(L['agent']['output_tokens'] for L in L_all):.0f} output; peak prompt "
    f"{max(L['agent']['peak_input_tokens'] for L in L_all)} tokens.\n"
)
p("## Hidden fact against control\n")
p(
    "| Tasks | Count | Episodes passed | In band | Rewards differ | Episodes asking |\n| --- | --- | --- | --- | --- | --- |"
)
for name, flag in (("Hide a fact", True), ("Hide nothing", False)):
    s = [t for t in tasks if t["hidden"] == flag]
    tr = sum(t["tries"] for t in s)
    p(
        f"| {name} | {len(s)} | {pct(sum(t['passes'] for t in s), tr)} | {pct(sum(t in band for t in s), len(s))} | "
        f"{pct(sum(t['rewards_differ'] for t in s), len(s))} | {pct(sum(t['asking_tries'] for t in s), tr)} |"
    )
p("")
p("## Databases\n")
by_db = collections.defaultdict(list)
for t in tasks:
    by_db[t["db"]].append(t)
p("| Database | Tasks | Solve rate | In band |\n| --- | --- | --- | --- |")
for db, s in sorted(by_db.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    p(
        f"| {db} | {len(s)} | {sum(t['passes'] for t in s) / sum(t['tries'] for t in s):.2f} | {sum(t in band for t in s)} |"
    )
p("")
p("## Smoke against main\n")
for part in ("smoke", "main"):
    s = [t for t in tasks if t["part"] == part]
    p(
        f"{part}: {len(s)} tasks, episodes passed {pct(sum(t['passes'] for t in s), sum(t['tries'] for t in s))}, "
        f"in band {pct(sum(t in band for t in s), len(s))}."
    )
(J / "summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
