"""Additional sensitivity analysis of existing out-of-fold aggregate scores.

Results are descriptive; weighting site-level scores by participant count is
not the pooled age-conditioned AUROC. No participant data or model fitting.
"""
import csv
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent
with (root / "scores.csv").open(newline="", encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))
out = []
comparisons = [("A_fixed", "D_fixed"), ("D_fixed", "E_fixed"), ("D_fixed", "nested_selected")]
for protocol in ("fivefold", "loso"):
    rows = {(r["split"], r["model"]): r for r in data if r["protocol"] == protocol}
    splits = sorted({key[0] for key in rows})
    for before, after in comparisons:
        paired = [(rows[s, before], rows[s, after]) for s in splits]
        assert all(a["n"] == b["n"] and a["positives"] == b["positives"] for a,b in paired)
        n = [int(a["n"]) for a,b in paired]
        for metric in ("age_auc", "ap", "auroc"):
            a = [float(r[metric]) for r,_ in paired]
            b = [float(r[metric]) for _,r in paired]
            delta = [y-x for x,y in zip(a,b)]
            wa = sum(w*x for w,x in zip(n,a)) / sum(n)
            wb = sum(w*x for w,x in zip(n,b)) / sum(n)
            out.append(dict(protocol=protocol, before=before, after=after, metric=metric,
                splits=len(n), improved=sum(x>0 for x in delta),
                same=sum(x==0 for x in delta), degraded=sum(x<0 for x in delta),
                macro_before=st.mean(a), macro_after=st.mean(b), macro_delta=st.mean(delta),
                subject_count_weighted_before=wa, subject_count_weighted_after=wb,
                subject_count_weighted_delta=wb-wa,
                worst_split_before=min(a), worst_split_after=min(b),
                largest_split_delta=delta[n.index(max(n))]))
path = root / "robustness_summary.csv"
with path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
for r in out:
    if r["metric"] == "age_auc":
        print(f'{r["protocol"]:8} {r["before"]} -> {r["after"]}: '
              f'macro {r["macro_before"]:.4f}->{r["macro_after"]:.4f}, '
              f'count-weighted {r["subject_count_weighted_before"]:.4f}->{r["subject_count_weighted_after"]:.4f}, '
              f'improved {r["improved"]}/{r["splits"]}')
print("CAUTION: count-weighted site scores are not pooled AUROC.")
