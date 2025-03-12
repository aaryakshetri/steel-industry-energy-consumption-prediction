# =============================================================================
# Steel Energy Consumption Prediction
# Target : Usage_kWh (regression)
# Models : Linear Regression, ElasticNet, SVR, MLP, Gradient Boosting,
#          Random Forest, XGBoost, LightGBM, CatBoost, Cubist
# Metrics: RMSE, MAE, CV%, 5-Fold Cross-Validation
# =============================================================================

# ── Installs (run once) ───────────────────────────────────────────────────────
# pip install pandas numpy matplotlib seaborn scikit-learn
# pip install xgboost lightgbm catboost cubist

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model    import LinearRegression, ElasticNet
from sklearn.svm             import SVR
from sklearn.neural_network  import MLPRegressor
from sklearn.ensemble        import (RandomForestRegressor,
                                     GradientBoostingRegressor)
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.metrics         import mean_squared_error, mean_absolute_error

import xgboost as xgb

# ── Optional installs (graceful fallback if missing) ─────────────────────────
try:
    import lightgbm as lgb
    LGBM_OK = True
except ImportError:
    LGBM_OK = False
    print("⚠  lightgbm not found — pip install lightgbm")

try:
    from catboost import CatBoostRegressor
    CATBOOST_OK = True
except ImportError:
    CATBOOST_OK = False
    print("⚠  catboost not found — pip install catboost")

try:
    from cubist import Cubist
    CUBIST_OK = True
except ImportError:
    CUBIST_OK = False
    print("⚠  cubist not found — pip install cubist")

print()


# =============================================================================
# 1. LOAD DATA
# =============================================================================

CSV_PATH = "Steel_industry_data.csv"   # file path

df = pd.read_csv(CSV_PATH)

print("=" * 65)
print("DATASET OVERVIEW")
print("=" * 65)
print(f"Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"\nDtypes:\n{df.dtypes}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDescriptive stats:\n{df.describe().round(3)}")


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

df["date"]       = pd.to_datetime(df["date"], dayfirst=True)
df["hour"]       = df["date"].dt.hour
df["month"]      = df["date"].dt.month
df["year"]       = df["date"].dt.year
df["quarter"]    = df["date"].dt.quarter
df["is_weekend"] = (df["date"].dt.dayofweek >= 5).astype(int)

# Label-encode categoricals
le_day  = LabelEncoder()
le_load = LabelEncoder()

df["WeekStatus_enc"]  = df["WeekStatus"].map({"Weekday": 1, "Weekend": 0})
df["Day_of_week_enc"] = le_day.fit_transform(df["Day_of_week"])
df["Load_Type_enc"]   = le_load.fit_transform(df["Load_Type"])

# Build modelling frame
DROP     = ["date", "WeekStatus", "Day_of_week", "Load_Type"]
df_model = df.drop(columns=DROP)

TARGET   = "Usage_kWh"
FEATURES = [c for c in df_model.columns if c != TARGET]

X = df_model[FEATURES].astype(float)
y = df_model[TARGET].astype(float)

print(f"\nFeatures ({len(FEATURES)}): {FEATURES}")
print(f"Target — mean: {y.mean():.3f}  std: {y.std():.3f}  "
      f"min: {y.min():.3f}  max: {y.max():.3f}")


# =============================================================================
# 3. EDA — DISTRIBUTIONS & RELATIONSHIPS
# =============================================================================

print("\n[EDA] Generating plots …")

RAW_NUM = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
]

# ── 3a. Feature distributions ────────────────────────────────────────────────
n_cols = 4
n_rows = int(np.ceil(len(RAW_NUM) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, n_rows * 3.6))
axes = axes.flatten()

for i, col in enumerate(RAW_NUM):
    axes[i].hist(df[col], bins=45, color="#4C72B0",
                 edgecolor="white", alpha=0.88)
    axes[i].set_title(col, fontsize=9, fontweight="bold")
    axes[i].set_ylabel("Count", fontsize=8)
    axes[i].tick_params(labelsize=7)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Feature Distributions — Steel Energy Dataset",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → eda_distributions.png")

# ── 3b. Correlation heatmap ──────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 11))
corr = df_model.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.4, ax=ax, annot_kws={"size": 7},
            vmin=-1, vmax=1, center=0)
ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("eda_correlation.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → eda_correlation.png")

# ── 3c. Target by categoricals ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

sns.boxplot(data=df, x="WeekStatus", y=TARGET, palette="Set2", ax=axes[0])
axes[0].set_title("Usage_kWh  ×  WeekStatus", fontweight="bold")

sns.boxplot(data=df, x="Load_Type", y=TARGET, palette="Set3", ax=axes[1])
axes[1].set_title("Usage_kWh  ×  Load Type", fontweight="bold")
axes[1].tick_params(axis="x", rotation=12)

DAY_ORDER = ["Sunday","Monday","Tuesday","Wednesday",
             "Thursday","Friday","Saturday"]
existing_days = [d for d in DAY_ORDER if d in df["Day_of_week"].unique()]
sns.boxplot(data=df, x="Day_of_week", y=TARGET,
            palette="Pastel1", ax=axes[2], order=existing_days)
axes[2].set_title("Usage_kWh  ×  Day of Week", fontweight="bold")
axes[2].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("eda_categorical.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → eda_categorical.png")

# ── 3d. Hourly consumption profile ───────────────────────────────────────────
hourly = df.groupby("hour")[TARGET].mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(hourly.index, hourly.values, marker="o", color="#4C72B0", lw=2)
ax.fill_between(hourly.index, hourly.values, alpha=0.15, color="#4C72B0")
ax.set_title("Average Usage_kWh by Hour of Day", fontweight="bold")
ax.set_xlabel("Hour"); ax.set_ylabel("Mean kWh")
ax.set_xticks(range(0, 24))
plt.tight_layout()
plt.savefig("eda_hourly_profile.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → eda_hourly_profile.png")


# =============================================================================
# 4. TRAIN / TEST SPLIT
# =============================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTrain : {X_train.shape[0]:,} rows")
print(f"Test  : {X_test.shape[0]:,} rows")


# =============================================================================
# 5. METRIC HELPERS
# =============================================================================

def compute_metrics(y_true, y_pred):
    """Returns (RMSE, MAE, CV%) for a set of predictions."""
    r = np.sqrt(mean_squared_error(y_true, y_pred))
    m = mean_absolute_error(y_true, y_pred)
    c = (r / np.mean(y_true)) * 100
    return r, m, c


# =============================================================================
# 6. MODEL REGISTRY
# =============================================================================
# Models that need feature scaling are wrapped in a sklearn Pipeline.
# Tree / boosting models do not need scaling.

MODELS = {
    # ── Linear family ─────────────────────────────────────────────────────────
    "Linear Regression": Pipeline([
        ("sc", StandardScaler()),
        ("m",  LinearRegression())
    ]),
    "ElasticNet": Pipeline([
        ("sc", StandardScaler()),
        ("m",  ElasticNet(alpha=0.1, l1_ratio=0.5,
                          max_iter=5000, random_state=42))
    ]),

    # ── Kernel / Neural ───────────────────────────────────────────────────────
    "SVR (RBF)": Pipeline([
        ("sc", StandardScaler()),
        ("m",  SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.1))
    ]),
    "MLP Regressor": Pipeline([
        ("sc", StandardScaler()),
        ("m",  MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                            activation="relu",
                            max_iter=500,
                            early_stopping=True,
                            random_state=42))
    ]),

    # ── Ensembles ─────────────────────────────────────────────────────────────
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=5, subsample=0.8, random_state=42
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_features="sqrt",
        min_samples_leaf=3, random_state=42, n_jobs=-1
    ),
    "XGBoost": xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05,
        max_depth=6, subsample=0.8,
        colsample_bytree=0.8,
        random_state=42, verbosity=0
    ),
}

if LGBM_OK:
    MODELS["LightGBM"] = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05,
        num_leaves=63, subsample=0.8,
        colsample_bytree=0.8,
        random_state=42, verbose=-1
    )

if CATBOOST_OK:
    MODELS["CatBoost"] = CatBoostRegressor(
        iterations=300, learning_rate=0.05,
        depth=6, random_seed=42, verbose=0
    )

if CUBIST_OK:
    MODELS["Cubist"] = Cubist(n_committees=20, random_state=42)


# =============================================================================
# 7. TRAINING & EVALUATION LOOP
# =============================================================================

CV_FOLDS = 5
kf       = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

results = {}   # name → metric dict
trained = {}   # name → fitted model

print("\n" + "=" * 65)
print(f"TRAINING & EVALUATION  ({CV_FOLDS}-fold CV + hold-out test)")
print("=" * 65)

for name, model in MODELS.items():
    print(f"\n▶  {name} …", flush=True)

    # 5-fold CV RMSE on training set
    cv_scores = cross_val_score(
        model, X_train, y_train,
        scoring="neg_root_mean_squared_error",
        cv=kf, n_jobs=-1
    )
    cv_rmse = -cv_scores
    cv_mean = cv_rmse.mean()
    cv_std  = cv_rmse.std()

    # Fit on full train, evaluate on held-out test
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    test_rmse, test_mae, test_cv = compute_metrics(y_test, y_pred)
    trained[name] = model

    results[name] = {
        "CV RMSE μ": round(cv_mean, 4),
        "CV RMSE σ": round(cv_std, 4),
        "Test RMSE": round(test_rmse, 4),
        "Test MAE":  round(test_mae, 4),
        "CV %":      round(test_cv, 2),
    }

    print(f"   CV RMSE   : {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"   Test RMSE : {test_rmse:.4f}")
    print(f"   Test MAE  : {test_mae:.4f}")
    print(f"   CV %      : {test_cv:.2f}%")


# =============================================================================
# 8. RESULTS TABLE & WINNER
# =============================================================================

results_df = (pd.DataFrame(results).T
                .sort_values("Test RMSE")
                .reset_index()
                .rename(columns={"index": "Model"}))

print("\n" + "=" * 65)
print("FINAL RANKINGS  (sorted by Test RMSE — lower is better)")
print("=" * 65)
print(results_df.to_string(index=False))

results_df.to_csv("model_results.csv", index=False)
print("\n   → model_results.csv")

best     = results_df.iloc[0]
best_name = best["Model"]
best_rmse = best["Test RMSE"]
best_cv   = best["CV %"]

print(f"\n🏆  BEST MODEL : {best_name}")
print(f"    Test RMSE  : {best_rmse:.4f} kWh")
print(f"    CV %       : {best_cv:.2f}%")
if   best_cv < 10: print("    Fit quality : ✅ Excellent  (CV% < 10)")
elif best_cv < 20: print("    Fit quality : ⚠  Acceptable (CV% 10–20)")
else:              print("    Fit quality : ❌ Poor — revisit features (CV% > 20)")


# =============================================================================
# 9. VISUALISATIONS
# =============================================================================

model_order = results_df["Model"].tolist()   # best → worst

# ── 9a. Side-by-side metric bars ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(19, 6))

cfg = [
    ("Test RMSE",  "Test RMSE (kWh)",              "#4C72B0"),
    ("Test MAE",   "Test MAE (kWh)",                "#DD8452"),
    ("CV %",       "Coefficient of Variation (%)",  "#55A868"),
]

for ax, (col, label, color) in zip(axes, cfg):
    vals = results_df.set_index("Model").loc[model_order, col]
    bars = ax.barh(model_order[::-1], vals[model_order[::-1]],
                   color=color, edgecolor="white", alpha=0.88)
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8)
    ax.set_title(label, fontweight="bold", fontsize=10)
    ax.set_xlabel(label, fontsize=9)
    ax.tick_params(labelsize=9)

plt.suptitle("All-Model Comparison — Steel Energy Consumption (Usage_kWh)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("model_comparison_bars.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → model_comparison_bars.png")

# ── 9b. CV RMSE with error bars ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
cv_means = results_df.set_index("Model")["CV RMSE μ"]
cv_stds  = results_df.set_index("Model")["CV RMSE σ"]
y_pos    = np.arange(len(model_order))

ax.barh(y_pos,
        [cv_means[m] for m in model_order[::-1]],
        xerr=[cv_stds[m] for m in model_order[::-1]],
        color="#4C72B0", edgecolor="white", alpha=0.85,
        error_kw=dict(ecolor="black", capsize=4, lw=1.4))
ax.set_yticks(y_pos)
ax.set_yticklabels(model_order[::-1], fontsize=9)
ax.set_xlabel("CV RMSE (kWh)", fontsize=10)
ax.set_title(f"{CV_FOLDS}-Fold CV RMSE  (mean ± std)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("model_cv_errorbars.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → model_cv_errorbars.png")

# ── 9c. Actual vs Predicted — top 3 models ───────────────────────────────────
top3 = results_df.head(3)["Model"].tolist()
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for ax, name in zip(axes, top3):
    y_pred = trained[name].predict(X_test)
    ax.scatter(y_test, y_pred, alpha=0.25, s=12,
               color="#4C72B0", edgecolors="none")
    lim = [min(y_test.min(), y_pred.min()) * 0.97,
           max(y_test.max(), y_pred.max()) * 1.03]
    ax.plot(lim, lim, "r--", lw=1.5, label="Perfect fit")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual (kWh)", fontsize=9)
    ax.set_ylabel("Predicted (kWh)", fontsize=9)
    r, m, c = compute_metrics(y_test, pd.Series(y_pred))
    ax.set_title(f"{name}\nRMSE={r:.3f}  MAE={m:.3f}  CV={c:.1f}%",
                 fontsize=9, fontweight="bold")
    ax.legend(fontsize=8)

plt.suptitle("Actual vs Predicted — Top 3 Models",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("model_actual_vs_pred.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → model_actual_vs_pred.png")

# ── 9d. Feature importance — tree-based models ───────────────────────────────
IMP_CANDIDATES = ["Random Forest", "XGBoost", "Gradient Boosting",
                  "LightGBM", "CatBoost"]
imp_rows = [(n, trained[n]) for n in IMP_CANDIDATES if n in trained]

if imp_rows:
    fig, axes = plt.subplots(1, len(imp_rows),
                             figsize=(5 * len(imp_rows), 6))
    if len(imp_rows) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, imp_rows):
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        else:
            continue

        imp_df = (pd.DataFrame({"Feature": FEATURES, "Importance": imp})
                    .sort_values("Importance", ascending=True)
                    .tail(12))

        ax.barh(imp_df["Feature"], imp_df["Importance"],
                color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.set_title(name, fontweight="bold", fontsize=9)
        ax.set_xlabel("Importance", fontsize=8)
        ax.tick_params(labelsize=7)

    plt.suptitle("Feature Importance — Tree-Based Models",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("model_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("   → model_feature_importance.png")

# ── 9e. Ranked leaderboard heatmap ───────────────────────────────────────────
rank_cols  = ["Test RMSE", "Test MAE", "CV %", "CV RMSE μ"]
heat_df    = results_df.set_index("Model")[rank_cols]
heat_norm  = (heat_df - heat_df.min()) / (heat_df.max() - heat_df.min())

fig, ax = plt.subplots(figsize=(9, 0.55 * len(model_order) + 2))
sns.heatmap(heat_norm.loc[model_order], annot=heat_df.loc[model_order],
            fmt=".3f", cmap="RdYlGn_r", linewidths=0.5,
            ax=ax, annot_kws={"size": 8},
            cbar_kws={"label": "Normalised score (lower = better)"})
ax.set_title("Model Leaderboard Heatmap\n(green = best, red = worst per metric)",
             fontweight="bold", fontsize=11)
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("model_leaderboard_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("   → model_leaderboard_heatmap.png")

print("\n  Pipeline complete.")
print(f"    Best model : {best_name}")
print(f"    Test RMSE  : {best_rmse:.4f} kWh")
print(f"    CV %       : {best_cv:.2f}%")
