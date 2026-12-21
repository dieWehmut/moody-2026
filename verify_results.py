"""Audit aggregate-only experiment records; no participant-level data or training."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

scores = read("scores.csv")
summary = read("summary.csv")
tuning = read("inner_selection.csv")
group = defaultdict(list)
inner = defaultdict(list)
for r in scores:
    assert all(math.isfinite(float(r[m])) for m in ("age_auc", "ap", "auroc"))
    group[r["protocol"], r["model"]].append(r)
for r in tuning:
    assert math.isfinite(float(r["inner_age_auc"]))
    inner[r["protocol"], r["split"]].append(r)
assert len(group) == 8 and len(inner) == 8
assert all(len(v) == 18 and len({r["candidate"] for r in v}) == 18 for v in inner.values())
expected = {(r["protocol"], r["model"]): r for r in summary}
assert set(group) == set(expected)
for key, rows in sorted(group.items()):
    n_splits = 5 if key[0] == "fivefold" else 3
    assert len(rows) == len({r["split"] for r in rows}) == n_splits
    assert sum(int(r["n"]) for r in rows) == 1080
    assert sum(int(r["positives"]) for r in rows) == 83
    values = [float(r["age_auc"]) for r in rows]
    assert math.isclose(statistics.mean(values), float(expected[key]["mean"]), abs_tol=1e-12)
    assert math.isclose(statistics.stdev(values), float(expected[key]["std"]), abs_tol=1e-12)
    if key[1] == "nested_selected":
        for r in rows:
            choices = inner[r["protocol"], r["split"]]
            assert r["selected_candidate"] == max(choices, key=lambda x: float(x["inner_age_auc"]))["candidate"]
    print(f"{key[0]:8} {key[1]:16} Age-AUC={statistics.mean(values):.4f} AP={statistics.mean(float(r['ap']) for r in rows):.4f}")
for protocol in ("fivefold", "loso"):
    signatures = [
        sorted((r["split"], r["n"], r["positives"]) for r in rows)
        for (p, _), rows in group.items() if p == protocol
    ]
    assert all(s == signatures[0] for s in signatures)
print("PASS: aggregate cohort counts, summaries, finite metrics, and inner selection.")
print("Not a subject-level coverage, raw-data, or external-test verification.")
