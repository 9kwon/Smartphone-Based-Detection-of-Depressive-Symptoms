"""
Supplementary analyses for the combined-feature elastic net model.

Uses the same data loading, feature construction, classifiers, seed, and repeated
stratified 3-fold x 20 resampling as src/main_analysis.py (imported as a module).

Outputs (PNG and LZW-compressed TIFF at --dpi, default 400, plus CSV):
  FigureS1_permutation        permutation-test null distribution (1,000 label permutations)
  FigureS2_calibration        reliability diagram (10 quantile bins) and Brier score
  FigureS3_effect_size        Cohen's d on out-of-fold probabilities by modality
  FigureS4_shap               SHAP summary for the combined-feature elastic net
  FigureS5_three_class        three-class (healthy / mild / depressive-symptom) analysis
  supplementary_summary.csv   all numbers reported from these analyses
  three_class_summary.csv     three-class performance by classifier
"""
import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold

import main_analysis as m

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.unicode_minus": False})


# ----------------------------------------------------------------------------- helpers
def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def save_fig(fig, out_dir, stem, dpi):
    png = out_dir / f"{stem}.png"
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(png).convert("RGB").save(out_dir / f"{stem}.tif", dpi=(dpi, dpi), compression="tiff_lzw")
    print(f"[saved] {png.name} / {stem}.tif")


def make_cfg(seed):
    return m.EvalConfig(
        phq_healthy_max_exclusive=4, phq_depress_min_exclusive=10,
        outer_splits=m.OUTER_SPLITS, outer_repeats=m.OUTER_REPEATS,
        inner_splits_thr=m.INNER_SPLITS_THR, threshold_mode=m.THR_MODE,
        sens_target=m.SENS_TARGET, seed=seed, dpi=m.DPI,
        day_agg=m.DAY_AGG, prt_agg=m.PRT_AGG,
        add_acoustic_std=m.ADD_ACOUSTIC_STD, add_lexical_std=m.ADD_LEXICAL_STD,
    )


def pick(fsets, prefix):
    return [k for k in fsets if k.lower().startswith(prefix)][0]


def simple_oof(X, y, clf, seed, n_classes=2):
    """Out-of-fold probabilities averaged over the repeated stratified folds."""
    tot = np.zeros((len(y), n_classes))
    cnt = np.zeros(len(y))
    rskf = RepeatedStratifiedKFold(n_splits=m.OUTER_SPLITS, n_repeats=m.OUTER_REPEATS, random_state=seed)
    for tr, te in rskf.split(X, y):
        mdl = clone(clf).fit(X[tr], y[tr])
        tot[te] += mdl.predict_proba(X[te])
        cnt[te] += 1
    return tot / cnt[:, None]


def macro_auc(y_true, prob):
    return roc_auc_score(y_true, prob, multi_class="ovr", average="macro", labels=[0, 1, 2])


def target_with_mild(df_survey, cfg):
    """Same as main_analysis.build_target_table, but keeps the mild range (PHQ-9 5-9) as a third group."""
    col = cfg.phq9_col or "phq9_1st"
    keep = [c for c in ["prt", col, "pss_1st", "gad7_1st", "gender", "age"] if c in df_survey.columns]
    t = df_survey[keep].rename(columns={col: "phq9", "pss_1st": "pss", "gad7_1st": "gad7"})
    t["phq9"] = pd.to_numeric(t["phq9"], errors="coerce")
    t = t.dropna(subset=["phq9"]).copy()
    t["group"] = "mild"
    t.loc[t["phq9"] <= cfg.phq_healthy_max_exclusive, "group"] = "healthy"
    t.loc[t["phq9"] >= cfg.phq_depress_min_exclusive, "group"] = "depression"
    return t


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Supplementary analyses (permutation, calibration, effect size, SHAP, three-class).")
    ap.add_argument("--diary-csv", required=True)
    ap.add_argument("--vocab-csv", required=True)
    ap.add_argument("--survey-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=m.SEED)
    ap.add_argument("--n-permutations", type=int, default=1000)
    ap.add_argument("--dpi", type=int, default=400)
    ap.add_argument("--skip-permutation", action="store_true")
    ap.add_argument("--skip-shap", action="store_true")
    ap.add_argument("--skip-three-class", action="store_true")
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed, dpi = a.seed, a.dpi
    cfg = make_cfg(seed)
    paths = m.Paths(diary_csv=a.diary_csv, vocab_csv=a.vocab_csv, survey_csv=a.survey_csv)
    rows = []

    # ---- data and feature sets, exactly as in the primary analysis
    df_main, ac, lex = quiet(m.load_and_build_day_level, paths, cfg)
    df_prt = quiet(m.aggregate_participants, df_main, ac, lex, cfg)
    clf_models, reg_models = m.build_models(seed)
    fsets = m.build_feature_sets(ac, lex, cfg, stable_features=None)
    k_ac, k_lex, k_comb = pick(fsets, "acoustic"), pick(fsets, "lexical"), pick(fsets, "combined")
    df_hd = df_prt[df_prt["group"].isin(["healthy", "depression"])].reset_index(drop=True)
    y = (df_hd["group"].values == "depression").astype(int)
    prt_ids = df_hd["prt"].values
    print(f"N = {len(y)} (healthy {int((y == 0).sum())}, depressive-symptom {int((y == 1).sum())}); "
          f"features: acoustic {len(fsets[k_ac])}, lexical {len(fsets[k_lex])}, combined {len(fsets[k_comb])}")

    # ---- out-of-fold probabilities (elastic net) per modality
    prob = {}
    for name, key in [("Acoustic", k_ac), ("Lexical", k_lex), ("Combined", k_comb)]:
        r = quiet(m.evaluate_hd_oof, df_prt, fsets[key], clf_models["ElasticNet"], reg_models["ElasticNet"], cfg,
                  compute_bootstrap_ci_flag=False, model_name="ElasticNet")
        p = np.asarray(r["oof_prob"])
        prob[name] = p
        d = m.cohens_d(p[y == 1], p[y == 0])
        auc = m.safe_auc(y, p)
        rows += [(f"AUROC_{name}", auc), (f"CohenD_{name}", d)]
        print(f"  {name:9s} AUROC = {auc:.3f} | Cohen's d = {d:.3f}")
    for hi, lo in [("Combined", "Acoustic"), ("Combined", "Lexical"), ("Lexical", "Acoustic")]:
        dl, ci_lo, ci_hi = m.auroc_diff_bootstrap_ci(y, prob[hi], prob[lo], prt_ids=prt_ids, n_bootstrap=2000, seed=seed)
        rows += [(f"dAUROC_{hi}_minus_{lo}", dl), (f"dAUROC_{hi}_minus_{lo}_lo", ci_lo), (f"dAUROC_{hi}_minus_{lo}_hi", ci_hi)]
        print(f"  dAUROC {hi} - {lo}: {dl:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    p_comb = prob["Combined"]
    obs = m.safe_auc(y, p_comb)

    # ---- Figure S3: effect size by modality
    labels = ["Acoustic", "Lexical", "Combined"]
    vals = [m.cohens_d(prob[k][y == 1], prob[k][y == 0]) for k in labels]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, vals, color=["#66A8FF", "#58CFA6", "#F5677E"], edgecolor="black", height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.02, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontweight="bold", fontsize=13)
    ax.axvline(0.8, color="gray", ls="--", alpha=0.5, label="Large (d=0.8)")
    ax.axvline(0.5, color="gray", ls=":", alpha=0.5, label="Medium (d=0.5)")
    ax.set_xlabel("Cohen's d")
    ax.set_title("Effect Size by Modality\n(Cohen's d on P(Depression))", fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    save_fig(fig, out, "FigureS3_effect_size", dpi)

    # ---- Figure S2: calibration (Brier score and reliability diagram, 10 quantile bins)
    brier = float(brier_score_loss(y, p_comb))
    rows.append(("Brier_Combined", brier))
    frac, mean_pred = calibration_curve(y, p_comb, n_bins=10, strategy="quantile")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5))
    a1.plot([0, 1], [0, 1], "--", color="gray", alpha=0.7, label="Perfect calibration")
    a1.plot(mean_pred, frac, "o-", lw=2, ms=6, label="Model")
    a1.set_xlabel("Mean predicted probability")
    a1.set_ylabel("Observed frequency")
    a1.set_title("Reliability Diagram")
    a1.set_xlim(-0.02, 1.02)
    a1.set_ylim(-0.02, 1.02)
    a1.legend(fontsize=9)
    a1.grid(alpha=0.2)
    a2.hist(p_comb[y == 0], bins=20, alpha=0.6, label="Healthy", color="#2ca02c")
    a2.hist(p_comb[y == 1], bins=20, alpha=0.6, label="Depression", color="#d62728")
    a2.set_xlabel("Predicted P(Depression)")
    a2.set_ylabel("Count")
    a2.set_title(f"Probability Distribution\nBrier = {brier:.3f}")
    a2.legend(fontsize=9)
    a2.grid(alpha=0.2)
    fig.suptitle("Calibration | Combined features + ElasticNet", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, out, "FigureS2_calibration", dpi)
    print(f"  Brier score = {brier:.3f}")

    feats = m.filter_existing_features(df_hd, fsets[k_comb])
    X = df_hd[feats].to_numpy()

    # ---- Figure S1: permutation test (labels shuffled, same resampling scheme)
    if not a.skip_permutation:
        rng = np.random.RandomState(seed)
        null = []
        for i in range(a.n_permutations):
            y_perm = rng.permutation(y)
            null.append(m.safe_auc(y_perm, simple_oof(X, y_perm, clf_models["ElasticNet"], seed)[:, 1]))
            if (i + 1) % 100 == 0:
                print(f"  permutation {i + 1}/{a.n_permutations} | null mean = {np.mean(null):.3f}")
        null = np.asarray(null)
        np.save(out / "permutation_null.npy", null)
        pval = max(float(np.mean(null >= obs)), 1.0 / (len(null) + 1))
        rows += [("Perm_null_mean", null.mean()), ("Perm_null_sd", null.std()), ("Perm_p", pval)]
        print(f"  observed = {obs:.3f} | null mean = {null.mean():.3f}, SD = {null.std():.3f} | p = {pval:.4f}")
        fig, ax = plt.subplots(figsize=(8, 4.6))
        ax.hist(null, bins=40, color="#4C8FC4", edgecolor="black", linewidth=0.5, label="Null distribution")
        ax.axvline(obs, color="red", lw=3, label=f"Observed ({obs:.3f})")
        ax.set_xlabel("AUROC")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")
        ax.set_title(f"Permutation Test | Combined features + ElasticNet\np = {pval:.3f}", fontweight="bold")
        save_fig(fig, out, "FigureS1_permutation", dpi)

    # ---- Figure S4: SHAP for the combined-feature elastic net fitted on the primary-analysis sample
    if not a.skip_shap:
        import shap
        pipe = clone(clf_models["ElasticNet"]).fit(X, y)
        Xt = pipe[:-1].transform(X)
        sv = shap.LinearExplainer(pipe[-1], Xt).shap_values(Xt)
        names = [f.replace("pitch_slope_st_per_s", "pitch_slope") for f in feats]
        pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False).to_csv(
            out / "FigureS4_shap_mean_abs.csv", header=["mean_abs_shap"])
        plt.figure()
        shap.summary_plot(sv, Xt, feature_names=names, max_display=20, show=False)
        save_fig(plt.gcf(), out, "FigureS4_shap", dpi)

    # ---- Figure S5 / Table S1: three-class analysis (healthy <= 4, mild 5-9, depressive-symptom >= 10)
    if not a.skip_three_class:
        original = m.build_target_table
        m.build_target_table = target_with_mild
        try:
            df_main3, ac3, lex3 = quiet(m.load_and_build_day_level, paths, cfg)
            df3 = quiet(m.aggregate_participants, df_main3, ac3, lex3, cfg)
        finally:
            m.build_target_table = original
        classes = ["healthy", "mild", "depression"]
        f3 = m.filter_existing_features(df3, fsets[k_comb])
        X3 = df3[f3].to_numpy()
        y3 = df3["group"].map({c: i for i, c in enumerate(classes)}).to_numpy()
        print(f"  three-class N = {len(y3)} " + str({c: int((y3 == i).sum()) for i, c in enumerate(classes)}))
        res, prob3 = [], {}
        for name in ["ElasticNet", "SVM(linear)", "RandomForest", "SVM(rbf)"]:
            P = simple_oof(X3, y3, clf_models[name], seed, n_classes=3)
            prob3[name] = P
            pred = P.argmax(1)
            rng = np.random.RandomState(42)
            bs = []
            for _ in range(1000):
                idx = rng.choice(len(y3), len(y3), replace=True)
                if len(np.unique(y3[idx])) == 3:
                    bs.append(macro_auc(y3[idx], P[idx]))
            res.append({"Model": name, "MacroAUROC": macro_auc(y3, P),
                        "CI_lo": np.percentile(bs, 2.5), "CI_hi": np.percentile(bs, 97.5),
                        "MacroF1": f1_score(y3, pred, average="macro"), "Accuracy": accuracy_score(y3, pred),
                        "BalancedAccuracy": balanced_accuracy_score(y3, pred)})
        df_res = pd.DataFrame(res)
        df_res.to_csv(out / "three_class_summary.csv", index=False)
        print(df_res.round(3).to_string(index=False))

        pred = prob3["ElasticNet"].argmax(1)
        cm = confusion_matrix(y3, pred, labels=[0, 1, 2])
        rn = cm / cm.sum(1, keepdims=True)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4))
        a1.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a1.text(j, i, f"{cm[i, j]}\n({rn[i, j]:.2f})", ha="center", va="center", fontweight="bold",
                        fontsize=14, color="white" if rn[i, j] > 0.5 else "black")
        a1.set_xticks(range(3))
        a1.set_yticks(range(3))
        a1.set_xticklabels(classes)
        a1.set_yticklabels(classes)
        a1.set_xlabel("Predicted")
        a1.set_ylabel("True")
        colors = {"ElasticNet": "#3B82F6", "SVM(linear)": "#10A37F", "RandomForest": "#F59E0B", "SVM(rbf)": "#F43F6E"}
        onehot = np.eye(3)[y3]
        for name, c in colors.items():
            fpr, tpr, _ = roc_curve(onehot.ravel(), prob3[name].ravel())
            a2.plot(fpr, tpr, color=c, lw=2.5, label=f"{name} ({macro_auc(y3, prob3[name]):.2f})")
        a2.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        a2.set_xlim(0, 1)
        a2.set_ylim(0, 1.02)
        a2.set_xlabel("False Positive Rate")
        a2.set_ylabel("True Positive Rate")
        a2.grid(alpha=0.2)
        a2.legend(loc="lower right")
        fig.tight_layout()
        save_fig(fig, out, "FigureS5_three_class", dpi)

    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(out / "supplementary_summary.csv", index=False)
    print(f"[done] outputs in {out}")


if __name__ == "__main__":
    main()
