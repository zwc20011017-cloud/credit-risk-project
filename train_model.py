"""Script export of train_model.ipynb. Rerunning replaces saved training outputs."""
from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parent
os.chdir(PROJECT_DIR)
(PROJECT_DIR / "charts").mkdir(exist_ok=True)
(PROJECT_DIR / "model").mkdir(exist_ok=True)

# Notebook code cell 1
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import credit_utils as cu

warnings.filterwarnings("ignore")
SEED = 42
sns.set_theme(style="whitegrid", palette="deep")
PAL = {0: "#2a9d8f", 1: "#e76f51"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"charts/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)




# Notebook code cell 2
raw = pd.read_csv("data/Credit_Risk_Benchmark_Dataset.csv")
print("Raw shape:", raw.shape)
report = {"raw_rows": int(len(raw)), "raw_cols": int(raw.shape[1]),
          "null_cells": int(raw.isnull().sum().sum()),
          "duplicate_rows": int(raw.duplicated().sum())}

df = cu.basic_clean(raw)
report["clean_rows"] = int(len(df))
report["special_code_rows"] = int(raw["late_30_59"].isin(cu.LATE_ERROR_CODES).sum())
report["zero_income_rows"] = int((raw["monthly_inc"] <= 0).sum())
report["rev_util_gt_1_5_rows"] = int((raw["rev_util"] > 1.5).sum())
report["class_counts"] = {int(k): int(v) for k, v in df[cu.TARGET].value_counts().items()}
print(report)



# Notebook code cell 3
# 2a. Class balance
fig, ax = plt.subplots(figsize=(5, 4))
counts = df[cu.TARGET].value_counts().sort_index()
ax.bar(["No default (0)", "Default (1)"], counts.values, color=[PAL[0], PAL[1]])
for i, v in enumerate(counts.values):
    ax.text(i, v + 80, f"{v:,}", ha="center", fontweight="bold")
ax.set_title("Target distribution (balanced benchmark data)")
ax.set_ylabel("Customers")
save(fig, "01_class_balance")

# 2b. Distributions of raw (cleaned) features by class
eng = cu.engineer_features(df[cu.RAW_FEATURES])
eng[cu.TARGET] = df[cu.TARGET].values
num_plot = ["rev_util", "age", "debt_ratio", "monthly_inc", "open_credit", "dependents"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, c in zip(axes.ravel(), num_plot):
    sns.histplot(data=eng, x=c, hue=cu.TARGET, bins=30, stat="density", common_norm=False,
                 palette=PAL, element="step", ax=ax)
    ax.set_title(cu.LABELS[c])
    ax.set_xlabel("")
fig.suptitle("Feature distributions by outcome (after outlier capping)", y=1.02, fontsize=14)
save(fig, "02_feature_distributions")

# 2c. Default rate by late-payment counts and by age band
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, c in zip(axes[:2], ["late_30_59", "late_90"]):
    g = eng.assign(b=eng[c].clip(upper=5)).groupby("b")[cu.TARGET].mean() * 100
    ax.bar(g.index.astype(int).astype(str).str.replace("5", "5+"), g.values, color="#e76f51")
    ax.set_title(f"Default rate by {cu.LABELS[c].lower()}")
    ax.set_ylabel("Default rate (%)")
    ax.set_ylim(0, 100)
age_g = eng.groupby(pd.cut(eng.age, [17, 30, 40, 50, 60, 70, 110],
                           labels=["18-30", "31-40", "41-50", "51-60", "61-70", "70+"]))[cu.TARGET].mean() * 100
axes[2].bar(age_g.index.astype(str), age_g.values, color="#264653")
axes[2].set_title("Default rate by age band")
axes[2].set_ylabel("Default rate (%)")
axes[2].set_ylim(0, 100)
save(fig, "03_default_rate_drivers")

# 2d. Correlation heatmap
corr_cols = [c for c in eng.columns]
fig, ax = plt.subplots(figsize=(11, 8.5))
cm = eng[corr_cols].rename(columns=cu.LABELS | {cu.TARGET: "DEFAULT (target)"}).corr()
sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, linewidths=.5,
            annot_kws={"size": 8}, ax=ax, cbar_kws={"shrink": .8})
ax.set_title("Correlation heatmap (engineered features + target)")
save(fig, "04_correlation_heatmap")

# 2e. Box plots for outliers (raw vs capped)
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, c in zip(axes, ["rev_util", "debt_ratio", "monthly_inc"]):
    sns.boxplot(data=pd.DataFrame({"Raw": np.log10(df[c] + 1e-3 if c != "monthly_inc" else df[c] + 1),
                                   "Capped": np.log10(eng[c] + 1e-3 if c != "monthly_inc" else eng[c] + 1)}),
                ax=ax, palette=["#999", "#2a9d8f"])
    ax.set_title(f"{cu.LABELS[c]} (log10 scale)")
fig.suptitle("Effect of outlier capping", y=1.03, fontsize=13)
save(fig, "05_outlier_capping")



# Notebook code cell 4
X = df[cu.RAW_FEATURES]
y = df[cu.TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_pipe(model, scale=False):
    steps = [("features", FunctionTransformer(cu.engineer_features, validate=False))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


models = {
    "Logistic Regression": make_pipe(LogisticRegression(max_iter=2000, C=1.0), scale=True),
    "K-Nearest Neighbors": make_pipe(KNeighborsClassifier(n_neighbors=25), scale=True),
    "Decision Tree": make_pipe(DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=SEED)),
    "Random Forest": make_pipe(RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                                      n_jobs=1, random_state=SEED)),
    "Extra Trees": make_pipe(ExtraTreesClassifier(n_estimators=150, min_samples_leaf=3,
                                                  n_jobs=1, random_state=SEED)),
    "Gradient Boosting": make_pipe(GradientBoostingClassifier(random_state=SEED)),
    "Hist Gradient Boosting": make_pipe(HistGradientBoostingClassifier(random_state=SEED)),
}



# Notebook code cell 5
rows, fitted, probas = [], {}, {}
for name, pipe in models.items():
    t0 = time.time()
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=1)
    pipe.fit(X_tr, y_tr)
    p = pipe.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    rows.append({
        "Model": name,
        "CV AUC (mean)": cv_auc.mean(), "CV AUC (std)": cv_auc.std(),
        "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, p), "Train time (s)": time.time() - t0,
    })
    fitted[name], probas[name] = pipe, p
    print(f"{name:25s} AUC={rows[-1]['ROC-AUC']:.4f}  F1={rows[-1]['F1']:.4f}")



# Notebook code cell 6
print("\nTuning Hist Gradient Boosting and Random Forest ...")
tune_specs = {
    "Hist Gradient Boosting (tuned)": (
        make_pipe(HistGradientBoostingClassifier(random_state=SEED)),
        {"model__learning_rate": [0.03, 0.05, 0.08, 0.1], "model__max_depth": [3, 4, 5, 6, None],
         "model__max_leaf_nodes": [15, 31, 63], "model__min_samples_leaf": [10, 20, 40, 80],
         "model__l2_regularization": [0, 0.1, 1.0], "model__max_iter": [150, 250, 400]}),
    "Random Forest (tuned)": (
        make_pipe(RandomForestClassifier(n_jobs=1, random_state=SEED)),
        {"model__n_estimators": [200, 300], "model__max_depth": [8, 12, 16, None],
         "model__min_samples_leaf": [1, 3, 5, 10], "model__max_features": ["sqrt", 0.5, 0.7]}),
}
best_params = {}
for name, (pipe, grid) in tune_specs.items():
    t0 = time.time()
    rs = RandomizedSearchCV(pipe, grid, n_iter=8, scoring="roc_auc", cv=cv, random_state=SEED, n_jobs=1)
    rs.fit(X_tr, y_tr)
    best = rs.best_estimator_
    p = best.predict_proba(X_te)[:, 1]
    pred = (p >= 0.5).astype(int)
    rows.append({
        "Model": name, "CV AUC (mean)": rs.best_score_,
        "CV AUC (std)": np.std(rs.cv_results_[f"split{0}_test_score"]) if False else rs.cv_results_["std_test_score"][rs.best_index_],
        "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, p), "Train time (s)": time.time() - t0})
    fitted[name], probas[name] = best, p
    best_params[name] = {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item())
                         for k, v in rs.best_params_.items()}
    print(f"{name:32s} AUC={rows[-1]['ROC-AUC']:.4f}  params={best_params[name]}")

res = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
res.to_csv("model/model_comparison.csv", index=False)
print("\n", res.round(4).to_string())

best_name = res.loc[0, "Model"]
best_model = fitted[best_name]
print("\nBEST MODEL:", best_name)



# Notebook code cell 7
# 6a. Bar chart of metrics
fig, ax = plt.subplots(figsize=(12, 5.5))
m = res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
m.plot(kind="bar", ax=ax, width=0.8, colormap="viridis")
ax.set_ylim(0.5, 1.0)
ax.set_title("Model comparison on hold-out test set")
ax.set_ylabel("Score")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.32))
save(fig, "06_model_comparison_bar")

# 6b. Heatmap of metrics
fig, ax = plt.subplots(figsize=(8.5, 5.5))
sns.heatmap(m, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, cbar_kws={"shrink": .8})
ax.set_title("Model x metric heatmap")
ax.set_ylabel("")
save(fig, "07_model_metric_heatmap")

# 6c. ROC curves
fig, ax = plt.subplots(figsize=(7.5, 6))
for name in res["Model"]:
    fpr, tpr, _ = roc_curve(y_te, probas[name])
    ax.plot(fpr, tpr, lw=2.4 if name == best_name else 1.3,
            label=f"{name} (AUC={roc_auc_score(y_te, probas[name]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("ROC curves")
ax.legend(fontsize=8, loc="lower right")
save(fig, "08_roc_curves")

# 6d. Confusion matrix of best
fig, ax = plt.subplots(figsize=(5.2, 4.6))
ConfusionMatrixDisplay(confusion_matrix(y_te, (probas[best_name] >= .5).astype(int)),
                       display_labels=["No default", "Default"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion matrix – {best_name}")
ax.grid(False)
save(fig, "09_confusion_matrix")

# 6e. Cross-validation AUC with error bars
fig, ax = plt.subplots(figsize=(8, 5))
r2 = res.sort_values("CV AUC (mean)")
ax.barh(r2["Model"], r2["CV AUC (mean)"], xerr=r2["CV AUC (std)"], color="#457b9d", capsize=4)
ax.set_xlim(0.6, 0.9)
ax.set_xlabel("5-fold CV ROC-AUC (mean ± std)")
ax.set_title("Cross-validated AUC (stability check)")
save(fig, "10_cv_auc")



# Notebook code cell 8
pi = permutation_importance(best_model, X_te, y_te, scoring="roc_auc", n_repeats=10,
                            random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=cu.RAW_FEATURES).sort_values()
imp_std = pd.Series(pi.importances_std, index=cu.RAW_FEATURES)[imp.index]
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh([cu.LABELS[i] for i in imp.index], imp.values, xerr=imp_std.values, color="#e76f51", capsize=3)
ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
ax.set_title(f"Permutation importance – {best_name}")
save(fig, "11_feature_importance")
imp.sort_values(ascending=False).to_csv("model/feature_importance.csv", header=["auc_drop"])

# Ablation: was dropping real_estate harmless?  (uses best model class defaults)
cu_drop_backup = list(cu.DROP_COLS)
cu.DROP_COLS.clear()
abl = make_pipe(HistGradientBoostingClassifier(random_state=SEED)).fit(X_tr, y_tr)
auc_with = roc_auc_score(y_te, abl.predict_proba(X_te)[:, 1])
cu.DROP_COLS.extend(cu_drop_backup)
auc_without = roc_auc_score(y_te, fitted["Hist Gradient Boosting"].predict_proba(X_te)[:, 1])
report["ablation_real_estate"] = {"auc_with": float(auc_with), "auc_without": float(auc_without)}
print("Ablation real_estate:", report["ablation_real_estate"])



# Notebook code cell 9
ths = np.linspace(0.1, 0.9, 33)
pb = probas[best_name]
prec = [precision_score(y_te, pb >= t) for t in ths]
rec = [recall_score(y_te, pb >= t) for t in ths]
f1s = [f1_score(y_te, pb >= t) for t in ths]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(ths, prec, label="Precision")
ax.plot(ths, rec, label="Recall")
ax.plot(ths, f1s, label="F1", lw=2.5)
ax.axvline(0.5, color="k", ls="--", lw=1)
ax.set_xlabel("Decision threshold")
ax.set_title("Precision / recall trade-off by threshold")
ax.legend()
save(fig, "12_threshold_tradeoff")

# Risk-bucket calibration
tmp = pd.DataFrame({"p": pb, "y": y_te.values})
tmp["bucket"] = pd.cut(tmp.p, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
cal = tmp.groupby("bucket", observed=True).agg(n=("y", "size"), actual=("y", "mean"), avg_pred=("p", "mean"))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(cal.index.astype(str), cal.actual * 100, color="#264653")
ax.set_ylabel("Actual default rate (%)")
ax.set_xlabel("Predicted probability bucket")
ax.set_title("Predicted risk vs actual default rate")
save(fig, "13_risk_buckets")
cal.to_csv("model/risk_buckets.csv")



# Notebook code cell 10
b = res.iloc[0]
report.update({
    "best_model": best_name,
    "best_metrics": {k: float(b[k]) for k in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV AUC (mean)"]},
    "best_params": best_params.get(best_name, {}),
    "train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
    "dropped_columns": cu.DROP_COLS,
    "feature_importance": {k: float(v) for k, v in imp.sort_values(ascending=False).items()},
    "tn_fp_fn_tp": [int(v) for v in confusion_matrix(y_te, (pb >= .5).astype(int)).ravel()],
    "default_rate_by_age": {str(k): float(v) for k, v in age_g.items()},
})
# Portfolio stats for the app
report["feature_ranges"] = {c: [float(X[c].quantile(.01)), float(X[c].median()), float(X[c].quantile(.99))]
                            for c in cu.RAW_FEATURES}
joblib.dump(best_model, "model/credit_model.joblib")
with open("model/metrics.json", "w") as f:
    json.dump(report, f, indent=2)
print("\nSaved model + metrics + charts.")
