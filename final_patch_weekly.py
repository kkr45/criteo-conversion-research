#!/usr/bin/env python3
"""Patch for final_thoroughness.py: the weekly-bin edges in that script
ended at 2020-10-30, silently dropping the Oct 30-Nov 2 test rows from
the weekly table (only 2 bins were reported). This recomputes the weekly
table with edges that cover the whole test period, and also fixes the
nb_clicks means to be valid-only (the first version averaged in the -1
sentinel values). Updates metrics_final.json in place; nothing else.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milestone2_run as m2  # noqa: E402

DATA = Path(os.environ.get("CRITEO_DATA", "data/CriteoSearchData"))
OUT = Path(os.environ.get("FINAL_OUT", "outputs"))
FH = open(OUT / "patch_log.txt", "w")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {msg}"
    print(line, flush=True)
    FH.write(line + "\n")
    FH.flush()


def ap_fast(y, p):
    order = np.argsort(-p, kind="stable")
    ps = p[order]
    ys = y[order]
    tp_cum = np.cumsum(ys)
    n_pos = ys.sum()
    ends = np.flatnonzero(np.r_[ps[1:] != ps[:-1], True])
    prec_at = tp_cum[ends] / (ends + 1)
    tp_at = tp_cum[ends]
    tp_prev = np.r_[0, tp_at[:-1]]
    return float(np.sum(prec_at * (tp_at - tp_prev) / n_pos))


def main():
    t0 = time.time()
    metrics = json.loads((OUT / "metrics_final.json").read_text())
    df530, _, _, _ = m2.load_sample(DATA, 500_000, seed=530)
    parts, _ = m2.chronological_parts(df530)
    test = parts["test"].reset_index(drop=True)
    y_test = parts["test"]["Sale"].astype(int).to_numpy()
    scores = {n: pd.read_csv(OUT / f"test_scores_seed530_{n}.csv")["p"].to_numpy()
              for n in ("D_logistic", "D_gbm")}
    assert (pd.read_csv(OUT / "test_scores_seed530_D_logistic.csv")["Sale"]
            .to_numpy() == y_test).all()

    # Weekly bins covering the WHOLE test period: 7-day bins from Oct 16,
    # final bin truncated at the test end (Nov 2).
    tmin = test["_click_time"].min()
    edges = [tmin.floor("D"), tmin.floor("D") + pd.Timedelta(days=7),
             tmin.floor("D") + pd.Timedelta(days=14),
             test["_click_time"].max().ceil("D")]
    bins = pd.cut(test["_click_time"], bins=edges)
    weekly = []
    for b, idx in test.groupby(bins, observed=True).groups.items():
        ii = np.array(sorted(idx))
        row = {"bin_start_utc": str(b.left), "bin_end_utc": str(b.right),
               "n": int(len(ii)),
               "prevalence": round(float(y_test[ii].mean()), 4),
               "conversions": int(y_test[ii].sum())}
        for name in ("D_logistic", "D_gbm"):
            if len(ii) >= 200 and y_test[ii].sum() >= 30:
                row[f"{name}_AP"] = round(ap_fast(y_test[ii], scores[name][ii]), 4)
                row[f"{name}_AP_note"] = None
            else:
                row[f"{name}_AP"] = None
                row[f"{name}_AP_note"] = (
                    f"too few for stable AP (n={len(ii)}, "
                    f"conversions={int(y_test[ii].sum())})")
        weekly.append(row)
    assert sum(r["n"] for r in weekly) == len(test), "weekly bins must cover all test rows"
    metrics["thoroughness"]["subgroup_temporal_stability_seed530_test"][
        "by_week_of_test"] = weekly
    metrics["thoroughness"]["subgroup_temporal_stability_seed530_test"][
        "by_week_note"] = ("Weekly bins corrected 2026-12-01: the first "
                           "version's edges ended 2020-10-30 and dropped "
                           "the Oct 30-Nov 2 rows; this version covers all "
                           "100,000 test rows in 3 bins.")
    log(f"weekly bins corrected: {[(r['bin_start_utc'][:10], r['n'], r['D_logistic_AP']) for r in weekly]}")

    # nb_clicks means on valid (non-sentinel) values only, by Sale label.
    nb = pd.to_numeric(df530["nb_clicks_1week"], errors="coerce")
    y_all = df530["Sale"].astype(int).to_numpy()
    valid_means = {}
    for label in (0, 1):
        v = nb[(y_all == label) & nb.ne(-1) & nb.notna()]
        valid_means[str(label)] = round(float(v.mean()), 3)
    aud = metrics["thoroughness"]["nb_clicks_timing_audit_seed530"]
    aud["mean_valid_only_by_Sale"] = valid_means
    aud["evidence_statement"] = (
        "nb_clicks_1week has no timestamp of its own in the log, so the data "
        "alone cannot prove it was known at click time. The check is "
        "therefore indirect: outcome-derived fields in this log show extreme "
        "label-dependence (product_price is 0.0 for 100% of non-conversions; "
        "SalesAmountInEuro/time_delay are -1 for 100% of non-conversions). "
        "nb_clicks_1week does NOT show that pattern: its -1 sentinel rate "
        f"is {aud['sentinel_minus1_rate_by_Sale']['0']}% for "
        f"non-conversions vs {aud['sentinel_minus1_rate_by_Sale']['1']}% "
        "for conversions, and its mean among valid (non-sentinel) values is "
        f"{valid_means['0']} vs {valid_means['1']}. "
        "That is consistent with, but does not prove, click-time "
        "availability; the timing remains uncertain and the feature is "
        "retained in arm D only with this caveat, as in Milestone 2.")
    log(f"nb_clicks valid-only means: {valid_means}")

    (OUT / "metrics_final.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    log(f"PATCH DONE in {time.time() - t0:.1f}s")
    FH.close()
    print(json.dumps(weekly, indent=2))
    print("valid means:", valid_means)


if __name__ == "__main__":
    main()
