"""Train, tune, cross-validate and explain the solubility models.

Outputs: results.csv, tuning_results.csv, cv_results.csv, cv_summary.csv, model.joblib,
         predicted_vs_measured.png, cv_scores.png, feature_importance.png, shap_summary.png
Usage:   python train.py [--quick]      (--quick = fewer search iterations / seeds, for testing)
"""
import argparse
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import solubility as sol

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
N_ITER = 8 if args.quick else 20          # random-search candidates
N_INNER = 3                               # inner scaffold folds used for tuning
CV_SEEDS = [0] if args.quick else [0, 1]  # repeated scaffold K-fold with different shuffles
N_OUTER = 5
SEED = 0

PARAM_DIST = {
    "n_estimators": randint(200, 700),
    "max_depth": [None, 10, 15, 20, 30],
    "min_samples_leaf": randint(1, 6),
    "min_samples_split": randint(2, 10),
    "max_features": [0.1, 0.2, 0.33, 0.5, "sqrt", 1.0],
    "max_samples": [None, 0.7, 0.85],
}


def rf(**kw):
    return RandomForestRegressor(random_state=SEED, n_jobs=-1, **kw)


def metrics(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p))


def tune_rf(X, y, groups, seed=SEED):
    """Random search for RF hyperparameters. The inner CV is scaffold-grouped, and only ever sees the
    data it is handed, so the outer test data never influences the choice."""
    inner = list(sol.scaffold_kfold(groups, N_INNER, seed))
    search = RandomizedSearchCV(rf(), PARAM_DIST, n_iter=N_ITER, cv=inner, scoring="neg_root_mean_squared_error",
                                random_state=seed, n_jobs=1, refit=True)
    search.fit(X, y)
    return search


t0 = time.time()
df = sol.load_data()
mols, y = list(df.mol), df.logS.values
Xd, Xf, Xc = sol.featurize(mols)
groups = sol.scaffold_groups(mols)
print(f"{len(df)} molecules, {len(set(groups))} scaffolds")

# ---------------------------------------------------------------- 1. baseline on the original split
train, test = sol.scaffold_split(groups)
print(f"original scaffold split: train {len(train)} | test {len(test)}")
base_cols = [1, 0, 5, 7]
experiments = {
    "Ridge on 4 simple descriptors": (Ridge(1.0), Xd[:, base_cols]),
    "Ridge on 8 descriptors": (make_pipeline(StandardScaler(), Ridge(1.0)), Xd),
    "Random forest, fingerprints only": (rf(n_estimators=300), Xf),
    "Random forest, descriptors only": (rf(n_estimators=300), Xd),
    "Random forest, descriptors + fingerprints": (rf(n_estimators=300), Xc),
}
rows, preds = [], {}
for name, (model, X) in experiments.items():
    p = model.fit(X[train], y[train]).predict(X[test])
    preds[name] = p
    rows.append(dict(model=name, **metrics(y[test], p)))

# ---------------------------------------------------------------- 2. hyperparameter tuning (train only)
print(f"\ntuning random forest ({N_ITER} candidates x {N_INNER} scaffold folds, train set only)...")
search = tune_rf(Xc[train], y[train], groups[train])
tuned = search.best_estimator_
print("best params:", search.best_params_, "| inner-CV RMSE: %.3f" % -search.best_score_)
p_tuned = tuned.predict(Xc[test])
preds["Random forest, descriptors + fingerprints (tuned)"] = p_tuned
rows.append(dict(model="Random forest, descriptors + fingerprints (tuned)", **metrics(y[test], p_tuned)))
res = pd.DataFrame(rows).set_index("model")
print("\nHeld-out scaffold test set:\n", res.round(3))
res.to_csv("results.csv")
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").drop(columns=["params"]).to_csv(
    "tuning_results.csv", index=False)

# ---------------------------------------------------------------- 3. nested scaffold cross-validation
print(f"\nnested scaffold CV: {N_OUTER} folds x {len(CV_SEEDS)} seed(s), tuning inside every fold...")
cv_rows = []
for seed in CV_SEEDS:
    for fold, (tr, te) in enumerate(sol.scaffold_kfold(groups, N_OUTER, seed)):
        models = {
            "Ridge, 8 descriptors": (make_pipeline(StandardScaler(), Ridge(1.0)), Xd),
            "RF descriptors, default": (rf(n_estimators=300), Xd),
            "RF desc+fingerprints, default": (rf(n_estimators=300), Xc),
        }
        for name, (m, X) in models.items():
            cv_rows.append(dict(seed=seed, fold=fold, model=name, **metrics(y[te], m.fit(X[tr], y[tr]).predict(X[te]))))
        best = tune_rf(Xc[tr], y[tr], groups[tr], seed).best_estimator_
        cv_rows.append(dict(seed=seed, fold=fold, model="RF desc+fingerprints, tuned",
                            **metrics(y[te], best.predict(Xc[te]))))
        print(f"  seed {seed} fold {fold} done ({time.time() - t0:.0f}s)")
cv = pd.DataFrame(cv_rows)
cv.to_csv("cv_results.csv", index=False)
order = ["Ridge, 8 descriptors", "RF descriptors, default", "RF desc+fingerprints, default",
         "RF desc+fingerprints, tuned"]
summary = cv.groupby("model")[["R2", "RMSE", "MAE"]].agg(["mean", "std"]).loc[order]
summary.to_csv("cv_summary.csv")
print("\nNested scaffold CV (mean, std over all folds):\n", summary.round(3))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for ax, metric in zip(axes, ["R2", "RMSE"]):
    ax.boxplot([cv[cv.model == m][metric] for m in order], tick_labels=["Ridge\n8 desc", "RF\ndesc", "RF desc+FP\ndefault",
                                                                        "RF desc+FP\ntuned"])
    ax.set_title(f"{metric} across scaffold folds", fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.savefig("cv_scores.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- 4. final model on all data
print("\ntuning final model on all data...")
final_search = tune_rf(Xc, y, groups)
final = final_search.best_estimator_
print("final params:", final_search.best_params_)
train_fps = [sol._morgan.GetFingerprint(m) for m in mols]
joblib.dump(dict(model=final, params=final_search.best_params_, train_fps=train_fps,
                 train_smiles=list(df.smiles), train_logS=y,
                 held_out_metrics=res.loc["Random forest, descriptors + fingerprints (tuned)"].to_dict(),
                 cv_summary={m: summary.loc[m].to_dict() for m in order}), sol.MODEL_PATH, compress=3)

# ---------------------------------------------------------------- 5. plots + explainability
best_name = res.R2.idxmax()
plt.figure(figsize=(5, 5))
plt.scatter(y[test], preds[best_name], s=10, alpha=0.6)
lim = [y.min() - 0.5, y.max() + 0.5]
plt.plot(lim, lim, "k--", lw=1)
plt.xlabel("measured logS"); plt.ylabel("predicted logS")
plt.title(f"Scaffold-split test: {best_name}", fontsize=8)
plt.tight_layout(); plt.savefig("predicted_vs_measured.png", dpi=150); plt.close()

# impurity importance of the tuned descriptors+fingerprints model
imp = pd.Series(tuned.feature_importances_, index=sol.FEATURE_NAMES).sort_values().tail(12)
plt.figure(figsize=(5.5, 4)); imp.plot.barh(); plt.xlabel("impurity importance")
plt.title("Random forest feature importance (top 12)", fontsize=9)
plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150); plt.close()

# SHAP on the held-out test molecules, explaining the tuned model
import shap
explainer = shap.TreeExplainer(tuned)
sv = explainer.shap_values(Xc[test])
plt.figure()
shap.summary_plot(sv, Xc[test], feature_names=sol.FEATURE_NAMES, max_display=12, show=False)
plt.tight_layout(); plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
mean_abs = pd.Series(np.abs(sv).mean(0), index=sol.FEATURE_NAMES).sort_values(ascending=False)
desc_share = mean_abs[sol.DESC_NAMES].sum() / mean_abs.sum()
print("\nTop SHAP features (mean |SHAP|, logS units):\n", mean_abs.head(10).round(3).to_string())
print(f"descriptors account for {desc_share:.0%} of total mean |SHAP|")
print(f"\nDone in {time.time() - t0:.0f}s")
