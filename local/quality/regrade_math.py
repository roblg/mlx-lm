"""Regrade saved MATH-500 results (math500.py --out files) with the current grader."""

import json
import sys

from math500 import equivalent, last_boxed

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    old = sum(r["ok"] for r in rows)
    new = sum(equivalent(last_boxed(r["text"]), r["gold"]) for r in rows)
    n = len(rows)
    print(f"{path.rsplit('/', 1)[-1]:40s} {old}/{n} = {old / n:.1%}  ->  {new}/{n} = {new / n:.1%}")
