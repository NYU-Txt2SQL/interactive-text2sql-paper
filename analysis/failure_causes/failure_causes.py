"""Label each failed S2 task in the first prompted-agent sweep by cause and regrade submissions the quote bug broke.

Reads outputs/a6_rerun/patience{0,6,14}. The task annotations and the simulator's labels are read
only here, after the runs, for the analysis, and none of it reaches an agent.
"""

import collections
import glob
import json
import re
from importlib import import_module
from pathlib import Path

BASE = (
    "interactive_text2sql.mini_interact.knowledge_based.mini_interact_agent.batch_run_bird_interact"
)
handler = import_module(BASE + ".action_handler_sqlite")
SampleStatus = import_module(BASE + ".sample_status").SampleStatus
DATA = "data/mini-interact"
LABEL = re.compile(r'<s>\s*(labeled|unlabeled|unanswerable)\(\s*"?([^")]*)"?', re.I)


def intended(inner: str) -> str:
    """Return the SQL the agent meant, removing one wrapping pair of quotes, triple or single."""
    for q in ('"""', "'''"):
        if inner.startswith(q) and inner.endswith(q) and len(inner) >= 6:
            return inner[3:-3]
    if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "'\"":
        return inner[1:-1]
    return inner


def runner_sql(inner: str) -> str:
    """Return the SQL the runner ran, which strips every quote character from both ends."""
    return inner.strip().strip("'\"")


def labels_by_turn(run_dir: str) -> dict:
    """Return the simulator's label for each question, keyed by task index and turn."""
    out = {}
    for f in glob.glob(f"{run_dir}/*user_encoder_raw_turn_*.jsonl"):
        turn = int(re.search(r"turn_(\d+)", f).group(1))
        for line in open(f):
            if not line.strip():
                continue
            d = json.loads(line)
            m = LABEL.search(d.get("response") or "")
            out[(int(d["id"]), turn)] = (
                (m.group(1).lower(), m.group(2).strip()) if m else ("none", "")
            )
    return out


def norm(s: str) -> str:
    return re.sub(r"\W+", "", s.lower())


def analyze(level: int, regrade: bool):
    run = f"outputs/a6_rerun/patience{level}"
    labels = labels_by_turn(run)
    causes, rows, quote_cases = collections.Counter(), [], []
    for line in open(f"{run}/results.jsonl"):
        r = json.loads(line)
        od, hist = r["original_data"], r["interaction_history"]
        iid = od["instance_id"]
        crit = [a["term"] for a in od.get("user_query_ambiguity", {}).get("critical_ambiguity", [])]
        know = [a["term"] for a in od.get("knowledge_ambiguity", [])]
        asked = set()
        for t in hist:
            if t["action"].strip().startswith("ask("):
                kind, term = labels.get((r["idx"], t["turn"]), ("none", ""))
                if kind == "labeled":
                    asked.add(norm(term))
        graded = []
        for t in hist:
            a, o = t["action"].strip(), t["observation"] or ""
            if a.startswith("submit(") and a.endswith(")") and t["interaction_object"] == "User":
                if "Correct" in o:
                    graded.append(("pass", a))
                elif "Error executing submitted SQL" in o:
                    graded.append(("sql error", a))
                elif "failed test case" in o:
                    graded.append(("wrong result", a))
            if a.startswith(("submit(", "execute(")) and a.endswith(")"):
                name = a.split("(", 1)[0]
                inner = a[len(name) + 1 : -1].strip()
                if runner_sql(inner) != intended(inner).strip() and name == "submit":
                    quote_cases.append((iid, intended(inner).strip(), r))
        if r.get("phase1_completed"):
            continue
        missing_know = [k for k in know if norm(k) not in asked]
        missing_crit = [c for c in crit if norm(c) not in asked]
        if not graded:
            cause = "never submitted"
        else:
            last, action = graded[-1]
            inner = action[len("submit(") : -1].strip()
            if last == "sql error" and runner_sql(inner) != intended(inner).strip():
                cause = "SQL error from the quote bug"
            elif last == "sql error":
                cause = "SQL error"
            elif missing_know:
                cause = "wrong result, withheld fact never asked"
            elif missing_crit:
                cause = "wrong result, ambiguity never clarified"
            else:
                cause = "wrong result, every ambiguity asked"
        causes[cause] += 1
        rows.append(
            {
                "task": iid,
                "cause": cause,
                "ambiguities": len(crit) + len(know),
                "asked": len(asked),
                "missing_withheld": len(missing_know),
                "missing_other": len(missing_crit),
            }
        )
    recovered = []
    if regrade:
        for iid, sql, r in quote_cases:
            st = SampleStatus(idx=0, original_data=r["original_data"])
            _, _, passed, _, _ = handler.execute_submit_action(sql, st, DATA)
            db = r["original_data"]["selected_database"]
            handler.close_db_connection(f"{DATA}/{db}/{db}.sqlite")
            if passed:
                recovered.append(iid)
    return causes, rows, len(quote_cases), sorted(set(recovered))


if __name__ == "__main__":
    out = {}
    for level in (0, 6, 14):
        causes, rows, n_quote, recovered = analyze(level, regrade=True)
        out[level] = {
            "causes": dict(causes),
            "rows": rows,
            "quote_broken_submissions": n_quote,
            "tasks_that_would_pass": recovered,
        }
        print(
            f"patience {level}: failed {sum(causes.values())} | quote-broken submissions {n_quote} | would pass with the quote intact: {recovered}"
        )
        for k, v in causes.most_common():
            print(f"   {v:3d}  {k}")
    Path("outputs/a4_analysis_rerun/causes.json").write_text(json.dumps(out, indent=1))
