"""Pass the smoke run only if every episode finished without an infrastructure failure and the tries differ."""

import collections
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1])]
infra = sum(r["ledger"]["infrastructure_failure"] for r in rows)
paths = collections.defaultdict(set)
for r in rows:
    paths[r["original_data"]["instance_id"].split("__t")[0]].add(
        tuple(t["action"] for t in r["interaction_history"])
    )
varied = sum(len(p) > 1 for p in paths.values())
passed = sum(r["ledger"]["passed"] for r in rows)
print(
    f"{len(rows)} episodes, {infra} infrastructure failures, {passed} passed, "
    f"{varied} of {len(paths)} tasks with differing tries"
)
sys.exit(0 if len(rows) == 80 and infra == 0 and varied >= 8 else 1)
