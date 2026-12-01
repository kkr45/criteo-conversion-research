#!/usr/bin/env python3
"""ANLY 530 KA1/KA2 Week 13 strengthening experiments (final submission).

Reuses the Milestone 2 pipeline (~/workspace/anly530/ka1-milestone2/
milestone2_run.py) by import -- no pipeline rewrite. Runs on the real
Criteo Sponsored Search Conversion Log.

Experiments, in order:
  1. Second seed 531: 500k sample, chronological 60/20/20, B-logistic,
     D-logistic, D-GBM; test scores saved.
  2. Seed 530 re-draw + same three models; test scores saved (for
     bootstrapping). Point APs must match Milestone 2 (outputs_final):
     B-log 0.9553, D-log 0.1810, D-GBM 0.1866.
  3. Bootstrap CIs (2000 resamples, rng 42) for all 6 model/seed combos
     on the test set + paired differences (D-GBM - D-log AP;
     B-log - D-log AP) per seed.
  4. Temporal validation on seed 530: (a) rolling windows W1/W2 for
     D-logistic; (b) embargo redesign: train < 2020-09-03, 30-day gap,
     test >= 2020-10-03, for D-logistic and B-logistic.
  5. Practical value on seed 530 test: precision@k / recall@k / lift at
     top 5/10/20% for D-logistic and D-GBM; top-decile conversion rate
     vs overall prevalence; calibration (10-bin, ECE, slope, intercept).
  6. Single-feature logistic diagnostics on seed 530 train/test:
     product_price, nb_clicks_1week, SalesAmountInEuro,
     time_delay_for_conversion.

Outputs (aggregates + test-score CSVs, local only -- NOT pushed to GitHub):
  outputs/metrics_final.json, outputs/run_log.txt,
  outputs/test_scores_seed{530,531}_<model>.csv,
  outputs/fig4_ap_ci.png, outputs/fig5_precision_at_k.png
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

DATA = Path(os.environ.get("CRITEO_DATA", "data/CriteoSearchData"))
OUT = Path(os.environ.get("FINAL_OUT", "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
BOOT_SEED = 42

FH = open(OUT / "run_log.txt", "w")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {msg}"
    print(line, flush=True)
    FH.write(line + "\n")
    FH.flush()


# ---------------------------------------------------------------- fast metrics
def ap_fast(y, p):
    """Non-interpolated AP, tie-grouped exactly like sklearn's
    average_precision_score. (A per-rank formula is WRONG here: predicted
    probabilities tie heavily because many rows share identical one-hot
    feature patterns, and sklearn computes precision/recall over each
    whole tied group at once. The per-rank version gave 0.9617 vs
    sklearn's 0.9553 for seed-530 B-logistic on 2026-12-01 and crashed
    the first run at the verification assert; this version must agree
    with sklearn to <1e-6.)"""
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


def auc_fast(y, p):
    from scipy.stats import rankdata
    r = rankdata(p)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ll_brier_fast(y, p):
    pc = np.clip(p, 1e-15, 1 - 1e-15)
    ll = float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
    br = float(np.mean((p - y) ** 2))
    return ll, br


def bootstrap_seed(y, probs, rng):
    """2000 resamples, same indices for all models in this seed (paired).

    probs: dict model -> p array (test set). Returns per-model arrays of
    (AP, AUC, logloss, Brier) and paired AP differences.
    """
    n = len(y)
    names = list(probs)
    acc = {k: np.empty((N_BOOT, 4)) for k in names}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        for k in names:
            pb = probs[k][idx]
            acc[k][b] = (ap_fast(yb, pb), auc_fast(yb, pb),
                         *ll_brier_fast(yb, pb))
        if b % 500 == 0:
            log(f"  bootstrap {b}/{N_BOOT}")
    out = {}
    for k in names:
        out[k] = {
            m: {"point": None, "ci95": [float(np.percentile(acc[k][:, j], 2.5)),
                                        float(np.percentile(acc[k][:, j], 97.5))]}
            for j, m in enumerate(["AP", "ROC_AUC", "log_loss", "Brier"])}
    diffs = {
        "D_GBM_minus_D_logistic_AP": acc["D_gbm"][:, 0] - acc["D_logistic"][:, 0],
        "B_logistic_minus_D_logistic_AP": acc["B_logistic"][:, 0] - acc["D_logistic"][:, 0],
    }
    out["paired_differences_AP"] = {
        k: {"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            "mean": float(v.mean())}
        for k, v in diffs.items()}
    return out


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


def fit_single_feature_logistic(Xtr_num, ytr):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    model = Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=500,
                                                 solver="liblinear",
                                                 random_state=m2.SEED))])
    model.fit(Xtr_num, ytr)
    return model


def run_seed(seed):
    """Load sample, chronological split, train B-log / D-log / D-GBM.

    Returns dict with splits, test scores, and fitted-model test probs.
    """
    t0 = time.time()
    df, scanned, delim, header = m2.load_sample(DATA, 500_000, seed=seed)
    log(f"seed {seed}: scanned={scanned:,} retained={len(df):,} "
        f"({time.time() - t0:.1f}s)")
    parts, bounds = m2.chronological_parts(df)
    log(f"seed {seed} splits: {json.dumps(bounds)}")
    y = {k: v["Sale"].astype(int).to_numpy() for k, v in parts.items()}
    res, probs = {}, {}
    # B logistic
    X = {k: m2.make_logistic_xy(v, m2.B_NUMERIC, m2.B_CATEGORICAL)
         for k, v in parts.items()}
    m = m2.fit_logistic(X["train"], y["train"], m2.B_NUMERIC, m2.B_CATEGORICAL)
    p = m.predict_proba(X["test"])[:, 1]
    probs["B_logistic"] = p
    res["B_logistic"] = {"test": m2.score(y["test"], p),
                         "validation": m2.score(
                             y["validation"],
                             m.predict_proba(X["validation"])[:, 1])}
    log(f"seed {seed} B_logistic test AP={res['B_logistic']['test']['AP']:.4f}")
    del X, m
    # D logistic
    X = {k: m2.make_logistic_xy(v, m2.D_NUMERIC, m2.D_CATEGORICAL)
         for k, v in parts.items()}
    m = m2.fit_logistic(X["train"], y["train"], m2.D_NUMERIC, m2.D_CATEGORICAL)
    p = m.predict_proba(X["test"])[:, 1]
    probs["D_logistic"] = p
    res["D_logistic"] = {"test": m2.score(y["test"], p),
                         "validation": m2.score(
                             y["validation"],
                             m.predict_proba(X["validation"])[:, 1])}
    log(f"seed {seed} D_logistic test AP={res['D_logistic']['test']['AP']:.4f}")
    del X, m
    # D GBM
    bundle = m2.fit_gbm(parts["train"], y["train"], m2.D_NUMERIC,
                        m2.D_CATEGORICAL)
    p = m2.gbm_predict(bundle, parts["test"])
    probs["D_gbm"] = p
    res["D_gbm"] = {"test": m2.score(y["test"], p),
                    "validation": m2.score(
                        y["validation"],
                        m2.gbm_predict(bundle, parts["validation"]))}
    log(f"seed {seed} D_gbm test AP={res['D_gbm']['test']['AP']:.4f}")
    # Save test scores (local only)
    for name, p_ in probs.items():
        pd.DataFrame({"Sale": y["test"], "p": p_}).to_csv(
            OUT / f"test_scores_seed{seed}_{name}.csv", index=False)
    log(f"seed {seed} test scores saved ({time.time() - t0:.1f}s total)")
    return {"splits": bounds, "scanned": scanned, "results": res,
            "y_test": y["test"], "probs": probs,
            "parts": parts, "y": y, "df": df}


def main():
    import platform
    import sklearn
    import matplotlib
    t_start = time.time()
    log(f"python={platform.python_version()} pandas={pd.__version__} "
        f"numpy={np.__version__} sklearn={sklearn.__version__} "
        f"matplotlib={matplotlib.__version__}")
    log(f"DATA={DATA}")
    metrics = {"reproduction": {
        "data_path": str(DATA), "sample_rows": 500_000,
        "bootstrap_n": N_BOOT, "bootstrap_rng_seed": BOOT_SEED,
        "milestone2_reference": {
            "B_logistic_test_AP": 0.9553, "D_logistic_test_AP": 0.1810,
            "D_gbm_test_AP_outputs_dir": 0.1856,
            "D_gbm_test_AP_outputs_final_dir": 0.1866,
            "note": "Milestone 2's two output dirs disagree on D-GBM "
                    "(0.1856 vs 0.1866); this rerun is compared to both."},
        "versions": {"python": platform.python_version(),
                     "pandas": pd.__version__, "numpy": np.__version__,
                     "sklearn": sklearn.__version__,
                     "matplotlib": matplotlib.__version__}}}

    # ---- 2. Seed 530 first (needed for temporal / practical / single-feature)
    s530 = run_seed(530)
    metrics["seed530"] = {"splits": s530["splits"],
                          "scanned": s530["scanned"],
                          "results": s530["results"]}
    # Divergence check vs Milestone 2 (both output dirs for D-GBM)
    for name, refs in [("B_logistic", [0.9553]), ("D_logistic", [0.1810]),
                       ("D_gbm", [0.1856, 0.1866])]:
        got = s530["results"][name]["test"]["AP"]
        for ref in refs:
            flag = "MATCH" if abs(got - ref) < 0.0005 else "DIVERGES"
            log(f"seed530 {name} test AP={got:.4f} vs M2 {ref}: {flag}")
        metrics["seed530"][f"{name}_vs_milestone2"] = {
            "milestone2_APs": refs, "rerun_AP": got,
            "status": "MATCH" if any(abs(got - r) < 0.0005 for r in refs)
                    else "DIVERGES"}

    parts, y, df = s530["parts"], s530["y"], s530["df"]
    ordered = pd.concat([parts["train"], parts["validation"], parts["test"]])
    n_ord = len(ordered)

    # ---- 6. Single-feature diagnostics (seed 530 train/test)
    single = {}
    for feat in ["product_price", "nb_clicks_1week", "SalesAmountInEuro",
                 "time_delay_for_conversion"]:
        def num_col(part):
            v = pd.to_numeric(part[feat], errors="coerce")
            return v.mask(v.eq(-1) | ~np.isfinite(v)).to_numpy().reshape(-1, 1)
        mod = fit_single_feature_logistic(num_col(parts["train"]), y["train"])
        p = mod.predict_proba(num_col(parts["test"]))[:, 1]
        single[feat] = m2.score(y["test"], p)
        log(f"single-feature {feat}: test AP={single[feat]['AP']:.4f}")
    metrics["single_feature_logistic_seed530"] = single

    # ---- 4a. Rolling windows, D-logistic
    windows = {}
    for wname, (tr_s, tr_e, te_s, te_e) in {
            "W1_train_first40_test_last20": (0.0, 0.4, 0.8, 1.0),
            "W2_train_20to60_test_last20": (0.2, 0.6, 0.8, 1.0)}.items():
        tr = ordered.iloc[int(n_ord * tr_s):int(n_ord * tr_e)]
        te = ordered.iloc[int(n_ord * te_s):int(n_ord * te_e)]
        Xtr = m2.make_logistic_xy(tr, m2.D_NUMERIC, m2.D_CATEGORICAL)
        Xte = m2.make_logistic_xy(te, m2.D_NUMERIC, m2.D_CATEGORICAL)
        mod = m2.fit_logistic(Xtr, tr["Sale"].astype(int).to_numpy(),
                              m2.D_NUMERIC, m2.D_CATEGORICAL)
        p = mod.predict_proba(Xte)[:, 1]
        windows[wname] = {
            "train_rows": int(len(tr)), "test_rows": int(len(te)),
            "train_range": f"{tr['_click_time'].min()} .. {tr['_click_time'].max()}",
            "test_range": f"{te['_click_time'].min()} .. {te['_click_time'].max()}",
            **m2.score(te["Sale"].astype(int).to_numpy(), p)}
        log(f"rolling D {wname}: test AP={windows[wname]['AP']:.4f}")
    metrics["rolling_windows_D_logistic_seed530"] = windows

    # ---- 4b. Embargo redesign: train < 2020-09-03, gap 30d, test >= 2020-10-03
    embargo = {}
    train_end = pd.Timestamp("2020-09-03", tz="UTC")
    test_start = pd.Timestamp("2020-10-03", tz="UTC")
    tr = ordered.loc[ordered["_click_time"] < train_end]
    gap = ordered.loc[(ordered["_click_time"] >= train_end)
                      & (ordered["_click_time"] < test_start)]
    te = ordered.loc[ordered["_click_time"] >= test_start]
    embargo["design"] = {
        "train_before": "2020-09-03 00:00 UTC",
        "gap_excluded": "2020-09-03 to 2020-10-02 (30 days)",
        "test_from": "2020-10-03 00:00 UTC",
        "train_rows": int(len(tr)), "gap_rows_excluded": int(len(gap)),
        "test_rows": int(len(te)),
        "train_range": f"{tr['_click_time'].min()} .. {tr['_click_time'].max()}",
        "test_range": f"{te['_click_time'].min()} .. {te['_click_time'].max()}",
        "train_prevalence": float(tr["Sale"].mean()),
        "test_prevalence": float(te["Sale"].mean())}
    for label, (num, cat) in [("D_logistic", (m2.D_NUMERIC, m2.D_CATEGORICAL)),
                              ("B_logistic", (m2.B_NUMERIC, m2.B_CATEGORICAL))]:
        Xtr = m2.make_logistic_xy(tr, num, cat)
        Xte = m2.make_logistic_xy(te, num, cat)
        mod = m2.fit_logistic(Xtr, tr["Sale"].astype(int).to_numpy(), num, cat)
        p = mod.predict_proba(Xte)[:, 1]
        embargo[label] = m2.score(te["Sale"].astype(int).to_numpy(), p)
        log(f"embargo {label}: test AP={embargo[label]['AP']:.4f} "
            f"(train={len(tr):,} test={len(te):,})")
    metrics["embargo_redesign_seed530"] = embargo

    # ---- 5. Practical value + calibration (seed 530 test)
    practical, calib = {}, {}
    for label, p in [("D_logistic", s530["probs"]["D_logistic"]),
                     ("D_gbm", s530["probs"]["D_gbm"])]:
        practical[label] = precision_at_k(s530["y_test"], p)
        rows, ece, slope, intercept = m2.calibration_table(s530["y_test"], p)
        calib[label] = {"bins": rows, "ECE": round(ece, 4),
                        "slope": round(slope, 3),
                        "intercept": round(intercept, 3)}
        log(f"practical {label}: P@10%={practical[label][1]['precision']:.4f} "
            f"R@10%={practical[label][1]['recall']:.4f} ECE={ece:.4f}")
    metrics["practical_value_seed530_test"] = {
        "test_prevalence": float(s530["y_test"].mean()),
        "test_rows": int(len(s530["y_test"])),
        "precision_recall_at_k": practical,
        "tie_note": "Predicted probabilities tie heavily (identical one-hot "
                    "feature patterns). precision@k ranks by descending p "
                    "with ties broken by stable sort, i.e. chronological "
                    "order within a tie; P@k at a tied boundary is therefore "
                    "order-dependent and is reported under that rule."}
    metrics["calibration_seed530_test_D"] = calib
    del parts, y, df, ordered
    del s530["parts"], s530["y"], s530["df"]  # free the 500k-row frame
    gc.collect()

    # ---- 1. Second seed 531
    s531 = run_seed(531)
    metrics["seed531"] = {"splits": s531["splits"],
                          "scanned": s531["scanned"],
                          "results": s531["results"]}
    del s531["parts"], s531["y"], s531["df"]
    gc.collect()

    # ---- 3. Bootstrap CIs (verify fast metrics vs sklearn first)
    from sklearn.metrics import average_precision_score, roc_auc_score
    for seed_label, s in [("seed530", s530), ("seed531", s531)]:
        y_test = s["y_test"]
        for name, p in s["probs"].items():
            ap_s = average_precision_score(y_test, p)
            ap_f = ap_fast(y_test, p)
            au_s = roc_auc_score(y_test, p)
            au_f = auc_fast(y_test, p)
            log(f"verify {seed_label} {name}: AP sklearn={ap_s:.6f} fast={ap_f:.6f} "
                f"| AUC sklearn={au_s:.6f} fast={au_f:.6f}")
            assert abs(ap_s - ap_f) < 1e-6 and abs(au_s - au_f) < 1e-6
    boot = {}
    for seed_label, s in [("seed530", s530), ("seed531", s531)]:
        rng = np.random.default_rng(BOOT_SEED)
        b = bootstrap_seed(s["y_test"], s["probs"], rng)
        for name in s["probs"]:
            for met in ["AP", "ROC_AUC", "log_loss", "Brier"]:
                b[name][met]["point"] = s["results"][name]["test"][met]
        for k, v in b["paired_differences_AP"].items():
            # point = difference of point APs
            if k == "D_GBM_minus_D_logistic_AP":
                v["point"] = (s["results"]["D_gbm"]["test"]["AP"]
                              - s["results"]["D_logistic"]["test"]["AP"])
            else:
                v["point"] = (s["results"]["B_logistic"]["test"]["AP"]
                              - s["results"]["D_logistic"]["test"]["AP"])
        boot[seed_label] = b
        log(f"bootstrap {seed_label} done: D_log AP CI="
            f"{b['D_logistic']['AP']['ci95']}, D_gbm AP CI="
            f"{b['D_gbm']['AP']['ci95']}")
    metrics["bootstrap_95CI_2000"] = boot

    # ---- Figures
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 150})
    # Fig 4: test AP with 95% bootstrap CI, B vs D, both seeds, log + GBM
    labels, vals, lo, hi = [], [], [], []
    for seed_label in ("seed530", "seed531"):
        for name, lab in [("B_logistic", "B logistic"),
                          ("D_logistic", "D logistic"),
                          ("D_gbm", "D GBM")]:
            ci = boot[seed_label][name]["AP"]["ci95"]
            labels.append(f"{seed_label[-3:]}\n{lab}")
            vals.append(boot[seed_label][name]["AP"]["point"])
            lo.append(vals[-1] - ci[0])
            hi.append(ci[1] - vals[-1])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=[lo, hi], capsize=4, color=["#c0392b", "#2980b9",
         "#27ae60"] * 2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test average precision (95% bootstrap CI, n=2000)")
    ax.set_title("Test AP by model and seed — leakage vs defensible baseline")
    ax.set_ylim(0, max(vals) * 1.12 + 0.05)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_ap_ci.png")
    plt.close(fig)
    # Fig 5: precision@k / recall@k for D (seed 530 test)
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, marker in [("D_logistic", "o"), ("D_gbm", "s")]:
        rows = practical[label]
        fr = [r["fraction"] * 100 for r in rows]
        ax.plot(fr, [r["precision"] for r in rows], marker=marker,
                label=f"{label} precision@k")
        ax.plot(fr, [r["recall"] for r in rows], marker=marker, linestyle="--",
                label=f"{label} recall@k")
    ax.axhline(float(s530["y_test"].mean()), color="k", linestyle=":",
               label="Test prevalence (0.099)")
    ax.set_xlabel("Top fraction of scored clicks (%)")
    ax.set_ylabel("Precision / recall")
    ax.set_title("Precision@k and recall@k, seed 530 test (D models)")
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_precision_at_k.png")
    plt.close(fig)
    log("figures saved: fig4_ap_ci.png, fig5_precision_at_k.png")

    metrics["reproduction"]["runtime_seconds"] = round(time.time() - t_start, 1)
    (OUT / "metrics_final.json").write_text(
        json.dumps(metrics, indent=2, default=str))
    log(f"DONE in {time.time() - t_start:.1f}s")
    FH.close()
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "bootstrap_95CI_2000"}, indent=2, default=str))
    print("BOOTSTRAP:", json.dumps(boot, indent=2))


if __name__ == "__main__":
    main()
