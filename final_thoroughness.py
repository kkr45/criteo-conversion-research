#!/usr/bin/env python3
"""ANLY 530 KA1/KA2 Week 13 — supplementary thoroughness checks (7-12).

Runs AFTER final_run.py (needs outputs/test_scores_seed530_*.csv and
outputs/metrics_final.json). Re-draws the seed-530 sample (same seed ->
same sample) for row-level joins, re-trains D-logistic / D-GBM once for
the validation-threshold operating point, and re-draws seed 531 for the
overlap check. No numbers are invented; everything is computed here.

 7. Subgroup / temporal stability (seed 530 test, D-log + D-GBM):
    AP + prevalence by week of test period, by device_type (all values),
    by product_category1 (top 5 + others).
 8. Operating point: threshold maximising F1 on validation only, applied
    to test; confusion matrix, precision, recall, F1, specificity.
 9. Duplicate sensitivity: drop exact duplicate rows, re-evaluate
    D-logistic test AP on the de-duplicated test set.
10. Second-sample overlap: shared rows between seed-530 and seed-531
    500k samples (row-hash + timestamp/user/product key).
11. nb_clicks_1week timing audit: -1 sentinel rate by Sale label,
    distribution summary, evidence statement.
12. Bootstrap 95% CIs (2000 resamples, seed 42) for precision@10% and
    recall@10% for D-logistic on seed-530 test.

Appends a "thoroughness" section to outputs/metrics_final.json and
writes outputs/thoroughness_log.txt.
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import milestone2_run as m2  # noqa: E402
# NOTE: do NOT import final_run -- its module level opens run_log.txt for
# writing, which would truncate the main run's log. Fast metrics are
# redefined locally (identical formulas, verified against sklearn in
# final_run.py).


def ap_fast(y, p):
    """Tie-grouped non-interpolated AP, identical to sklearn's
    average_precision_score (see final_run.py for why per-rank is wrong)."""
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


def precision_at_k(y, p, fracs=(0.05, 0.10, 0.20)):
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    total_pos = int(ys.sum())
    prev = float(y.mean())
    rows = []
    for f in fracs:
        k = int(round(f * len(y)))
        top = ys[:k]
        prec = float(top.mean())
        rows.append({"fraction": f, "k": k, "precision": prec,
                     "recall": float(top.sum() / total_pos),
                     "lift": round(prec / prev, 3),
                     "top_conversion_rate": prec})
    return rows

DATA = Path(os.environ.get("CRITEO_DATA", "data/CriteoSearchData"))
OUT = Path(os.environ.get("FINAL_OUT", "outputs"))
N_BOOT = 2000

FH = open(OUT / "thoroughness_log.txt", "w")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {msg}"
    print(line, flush=True)
    FH.write(line + "\n")
    FH.flush()


def subgroup_ap(y, p, min_pos=30, min_n=200):
    """AP only when the subgroup can support it; else None + reason."""
    n = len(y)
    npos = int(y.sum())
    if n < min_n or npos < min_pos:
        return None, f"too few for stable AP (n={n}, conversions={npos})"
    return round(ap_fast(y, p), 4), None


def main():
    t0 = time.time()
    metrics = json.loads((OUT / "metrics_final.json").read_text())
    log("thoroughness checks start; metrics_final.json loaded")

    # ---- Re-draw seed 530 sample + splits (same seed -> same sample)
    df530, scanned, _, _ = m2.load_sample(DATA, 500_000, seed=530)
    parts, bounds = m2.chronological_parts(df530)
    y = {k: v["Sale"].astype(int).to_numpy() for k, v in parts.items()}
    test = parts["test"].reset_index(drop=True)
    y_test = y["test"]
    log(f"seed 530 re-drawn: {len(df530):,} rows; test={len(test):,}")

    # Load saved test scores; verify row order matches test rows.
    scores = {}
    for name in ("B_logistic", "D_logistic", "D_gbm"):
        s = pd.read_csv(OUT / f"test_scores_seed530_{name}.csv")
        assert len(s) == len(test), f"{name} score rows mismatch"
        assert (s["Sale"].to_numpy() == y_test).all(), f"{name} Sale mismatch"
        scores[name] = s["p"].to_numpy()
    log("saved seed-530 test scores verified against test rows")

    th = {}

    # ---- 9. Duplicate sensitivity (do first: cheap, uses test rows)
    dup_full = int(df530.duplicated().sum())
    dup_test = int(test.duplicated().sum())
    keep = ~test.duplicated(keep="first").to_numpy()
    ap_main = m2.score(y_test, scores["D_logistic"])["AP"]
    ap_dedup = m2.score(y_test[keep], scores["D_logistic"][keep])["AP"]
    th["duplicate_sensitivity"] = {
        "exact_duplicate_rows_in_seed530_sample": dup_full,
        "exact_duplicate_rows_in_test_set": dup_test,
        "test_rows_after_dedup": int(keep.sum()),
        "D_logistic_test_AP_main": ap_main,
        "D_logistic_test_AP_dedup_test": ap_dedup,
        "change_AP_dedup_minus_main": round(ap_dedup - ap_main, 6)}
    log(f"duplicates: sample={dup_full} test={dup_test}; "
        f"D-log AP main={ap_main:.4f} dedup={ap_dedup:.4f}")

    # ---- 7. Subgroup / temporal stability (seed 530 test)
    sub = {}
    # Weekly bins over the test period (7-day bins from test start).
    tmin, tmax = test["_click_time"].min(), test["_click_time"].max()
    edges = pd.date_range(tmin.floor("D"), tmax.ceil("D") + pd.Timedelta(days=1),
                          freq="7D")
    bins = pd.cut(test["_click_time"], bins=edges)
    weekly = []
    for b, idx in test.groupby(bins, observed=True).groups.items():
        ii = np.array(sorted(idx))
        ap, why = subgroup_ap(y_test[ii], scores["D_logistic"][ii])
        ap_g, why_g = subgroup_ap(y_test[ii], scores["D_gbm"][ii])
        weekly.append({"bin_start_utc": str(b.left), "bin_end_utc": str(b.right),
                       "n": int(len(ii)),
                       "prevalence": round(float(y_test[ii].mean()), 4),
                       "conversions": int(y_test[ii].sum()),
                       "D_logistic_AP": ap, "D_logistic_AP_note": why,
                       "D_gbm_AP": ap_g, "D_gbm_AP_note": why_g})
    sub["by_week_of_test"] = weekly
    log(f"weekly subgroups: {len(weekly)} bins")
    # device_type: all values present in test.
    dev = []
    for val, idx in test.groupby("device_type").groups.items():
        ii = np.array(sorted(idx))
        ap, why = subgroup_ap(y_test[ii], scores["D_logistic"][ii])
        ap_g, why_g = subgroup_ap(y_test[ii], scores["D_gbm"][ii])
        dev.append({"device_type": str(val), "n": int(len(ii)),
                    "prevalence": round(float(y_test[ii].mean()), 4),
                    "conversions": int(y_test[ii].sum()),
                    "D_logistic_AP": ap, "D_logistic_AP_note": why,
                    "D_gbm_AP": ap_g, "D_gbm_AP_note": why_g})
    dev.sort(key=lambda r: -r["n"])
    sub["by_device_type"] = dev
    sub["by_device_type_note"] = (
        f"{len(dev)} distinct device_type values in test; AP reported only "
        "where n>=200 and conversions>=30, otherwise n/prevalence only.")
    log(f"device_type subgroups: {len(dev)} values")
    # product_category1: top 5 by test n + all-others.
    cat = []
    counts = test["product_category1"].astype(str).value_counts()
    top5 = list(counts.head(5).index)
    for val in top5:
        ii = (test["product_category1"].astype(str) == val).to_numpy()
        ap, why = subgroup_ap(y_test[ii], scores["D_logistic"][ii])
        ap_g, why_g = subgroup_ap(y_test[ii], scores["D_gbm"][ii])
        cat.append({"product_category1": val, "n": int(ii.sum()),
                    "prevalence": round(float(y_test[ii].mean()), 4),
                    "conversions": int(y_test[ii].sum()),
                    "D_logistic_AP": ap, "D_logistic_AP_note": why,
                    "D_gbm_AP": ap_g, "D_gbm_AP_note": why_g})
    ii = (~test["product_category1"].astype(str).isin(top5)).to_numpy()
    ap, why = subgroup_ap(y_test[ii], scores["D_logistic"][ii])
    ap_g, why_g = subgroup_ap(y_test[ii], scores["D_gbm"][ii])
    cat.append({"product_category1": "__ALL_OTHERS__", "n": int(ii.sum()),
                "prevalence": round(float(y_test[ii].mean()), 4),
                "conversions": int(y_test[ii].sum()),
                "D_logistic_AP": ap, "D_logistic_AP_note": why,
                "D_gbm_AP": ap_g, "D_gbm_AP_note": why_g})
    sub["by_product_category1_top5_plus_others"] = cat
    th["subgroup_temporal_stability_seed530_test"] = sub
    log("subgroup tables done")

    # ---- 11. nb_clicks_1week timing audit (full seed-530 sample)
    nb = pd.to_numeric(df530["nb_clicks_1week"], errors="coerce")
    y_all = df530["Sale"].astype(int).to_numpy()
    audit_nb = {"sentinel_minus1_rate_by_Sale": {},
                "distribution": {}, "mean_by_Sale": {}}
    for label in (0, 1):
        sub_nb = nb[y_all == label]
        audit_nb["sentinel_minus1_rate_by_Sale"][str(label)] = round(
            100 * float(sub_nb.eq(-1).mean()), 3)
        audit_nb["mean_by_Sale"][str(label)] = round(float(sub_nb.mean()), 3)
    valid = nb[nb.ne(-1) & nb.notna()]
    audit_nb["distribution"] = {
        "n_valid": int(len(valid)), "n_minus1": int(nb.eq(-1).sum()),
        "n_missing": int(nb.isna().sum()),
        "mean": round(float(valid.mean()), 3),
        "median": float(valid.median()),
        "q25": float(valid.quantile(0.25)), "q75": float(valid.quantile(0.75)),
        "q99": float(valid.quantile(0.99)), "max": float(valid.max()),
        "pct_eq_0": round(100 * float(valid.eq(0).mean()), 2),
        "distinct_values": int(valid.nunique())}
    audit_nb["evidence_statement"] = (
        "nb_clicks_1week has no timestamp of its own in the log, so the data "
        "alone cannot prove it was known at click time. The check is "
        "therefore indirect: outcome-derived fields in this log show extreme "
        "label-dependence (product_price is 0.0 for 100% of non-conversions; "
        "SalesAmountInEuro/time_delay are -1 for 100% of non-conversions). "
        "nb_clicks_1week does NOT show that pattern: its -1 sentinel rate "
        f"is {audit_nb['sentinel_minus1_rate_by_Sale']['0']}% for "
        f"non-conversions vs {audit_nb['sentinel_minus1_rate_by_Sale']['1']}% "
        "for conversions, and its mean is "
        f"{audit_nb['mean_by_Sale']['0']} vs {audit_nb['mean_by_Sale']['1']}. "
        "That is consistent with, but does not prove, click-time "
        "availability; the timing remains uncertain and the feature is "
        "retained in arm D only with this caveat, as in Milestone 2.")
    th["nb_clicks_timing_audit_seed530"] = audit_nb
    log("nb_clicks audit done")

    # ---- 8. Operating point: threshold maximising F1 on validation only
    op = {}
    for label, (num, cat) in [("D_logistic", (m2.D_NUMERIC, m2.D_CATEGORICAL)),
                              ("D_gbm", (m2.D_NUMERIC, m2.D_CATEGORICAL))]:
        if label == "D_logistic":
            X = {k: m2.make_logistic_xy(v, num, cat) for k, v in parts.items()}
            mod = m2.fit_logistic(X["train"], y["train"], num, cat)
            p_val = mod.predict_proba(X["validation"])[:, 1]
            p_test = scores["D_logistic"]
        else:
            bundle = m2.fit_gbm(parts["train"], y["train"], num, cat)
            p_val = m2.gbm_predict(bundle, parts["validation"])
            p_test = scores["D_gbm"]
        from sklearn.metrics import precision_recall_curve
        prec, rec, thr = precision_recall_curve(y["validation"], p_val)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        i = int(np.argmax(f1))
        threshold = float(thr[min(i, len(thr) - 1)])
        pred = (p_test >= threshold).astype(int)
        tp = int(((pred == 1) & (y_test == 1)).sum())
        fp = int(((pred == 1) & (y_test == 0)).sum())
        tn = int(((pred == 0) & (y_test == 0)).sum())
        fn = int(((pred == 0) & (y_test == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        op[label] = {
            "rule": "threshold maximising F1 on the validation set only",
            "threshold": threshold,
            "validation_F1_at_threshold": round(float(f1[i]), 4),
            "validation_rows": int(len(y["validation"])),
            "test_confusion_matrix": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
            "test_precision": round(precision, 4),
            "test_recall": round(recall, 4),
            "test_F1": round(2 * precision * recall / (precision + recall)
                             if precision + recall else 0.0, 4),
            "test_specificity": round(tn / (tn + fp) if tn + fp else 0.0, 4),
            "test_predicted_positive_rate": round(float(pred.mean()), 4)}
        log(f"operating point {label}: thr={threshold:.4f} "
            f"test F1={op[label]['test_F1']:.4f}")
    th["operating_point_validation_F1_threshold"] = op
    del parts, y
    gc.collect()

    # ---- 10. Second-sample overlap (seed 530 vs seed 531)
    df531, _, _, _ = m2.load_sample(DATA, 500_000, seed=531)
    h530 = set(pd.util.hash_pandas_object(df530, index=False).tolist())
    h531 = set(pd.util.hash_pandas_object(df531, index=False).tolist())
    shared_hash = len(h530 & h531)
    key530 = set(zip(df530["click_timestamp"].astype(str),
                     df530["user_id"].astype(str),
                     df530["product_id"].astype(str)))
    key531 = set(zip(df531["click_timestamp"].astype(str),
                     df531["user_id"].astype(str),
                     df531["product_id"].astype(str)))
    shared_key = len(key530 & key531)
    th["second_sample_overlap"] = {
        "seed530_rows": int(len(df530)), "seed531_rows": int(len(df531)),
        "shared_rows_exact_all23_columns_hash": shared_hash,
        "shared_pct_of_500k_hash": round(100 * shared_hash / 500_000, 3),
        "shared_rows_timestamp_user_product_key": shared_key,
        "shared_pct_of_500k_key": round(100 * shared_key / 500_000, 3),
        "note": "Row hashes use pd.util.hash_pandas_object over all 23 "
                "columns; the key check is an independent cross-check. "
                "Two independent uniform 500k samples from 15,995,634 rows "
                "are expected to share ~500k^2/16M = ~15,625 rows (~3.1%) "
                "by chance."}
    log(f"overlap: hash={shared_hash} ({100 * shared_hash / 500_000:.2f}%), "
        f"key={shared_key}")
    del df530, df531
    gc.collect()

    # ---- 12. Bootstrap CIs for precision@10% / recall@10% (D-log, seed 530)
    y_test = pd.read_csv(OUT / "test_scores_seed530_D_logistic.csv")["Sale"].to_numpy()
    p_test = pd.read_csv(OUT / "test_scores_seed530_D_logistic.csv")["p"].to_numpy()
    rng = np.random.default_rng(42)
    n = len(y_test)
    precs, recs = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yb, pb = y_test[idx], p_test[idx]
        k = int(round(0.10 * n))
        order = np.argsort(-pb, kind="stable")
        top = yb[order[:k]]
        precs[b] = top.mean()
        recs[b] = top.sum() / yb.sum()
    point = precision_at_k(y_test, p_test)[1]  # 10% row
    th["bootstrap_practical_value_D_logistic_seed530"] = {
        "n_boot": N_BOOT, "rng_seed": 42,
        "precision_at_10pct": {"point": point["precision"],
                               "ci95": [float(np.percentile(precs, 2.5)),
                                        float(np.percentile(precs, 97.5))]},
        "recall_at_10pct": {"point": point["recall"],
                            "ci95": [float(np.percentile(recs, 2.5)),
                                     float(np.percentile(recs, 97.5))]}}
    log(f"bootstrap P@10% CI={th['bootstrap_practical_value_D_logistic_seed530']['precision_at_10pct']['ci95']}")

    metrics["thoroughness"] = th
    metrics["reproduction"]["thoroughness_runtime_seconds"] = round(
        time.time() - t0, 1)
    (OUT / "metrics_final.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    log(f"DONE thoroughness in {time.time() - t0:.1f}s")
    FH.close()
    print(json.dumps(th, indent=2, default=str))


if __name__ == "__main__":
    main()
