"""
Grey Wolf Optimizer (GWO) for Feature Selection - Heart Disease Prediction
Classifier: KNN | Dataset: UCI Heart Disease (Cleveland)

Run:  python gwo_heart_disease.py
Needs: numpy pandas scikit-learn matplotlib
"""

import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except ImportError:                      # plotting is optional
    plt = None
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ------------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------------
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
UCI_URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "heart-disease/processed.cleveland.data")


def load_data():
    """Load from local heart.csv if present, else download from UCI."""
    try:
        df = pd.read_csv("heart.csv")          # optional local copy (Kaggle format)
        if "target" not in df.columns:
            df.columns = COLUMNS
        print("Loaded local heart.csv")
    except FileNotFoundError:
        print("Downloading UCI Cleveland dataset...")
        df = pd.read_csv(UCI_URL, header=None, names=COLUMNS, na_values="?")
    df = df.dropna()
    df["target"] = (df["target"] > 0).astype(int)   # 0 = healthy, 1 = disease
    X = df.drop(columns="target")
    y = df["target"]
    return X, y


X, y = load_data()
feature_names = list(X.columns)
n_features = X.shape[1]
print(f"Samples: {X.shape[0]} | Features: {n_features}")

X_train, X_test, y_train, y_test = train_test_split(
    X.values, y.values, test_size=0.2, stratify=y, random_state=RANDOM_STATE)


# ------------------------------------------------------------------
# 2. FITNESS FUNCTION
#    fitness = 0.99 * error_rate + 0.01 * (selected / total)   (minimize)
# ------------------------------------------------------------------
ALPHA_W, BETA_W = 0.99, 0.01


def make_model():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))


def fitness(position):
    mask = position > 0.5                      # threshold -> binary feature mask
    if mask.sum() == 0:                        # no feature selected = invalid
        return 1.0
    acc = cross_val_score(make_model(), X_train[:, mask], y_train,
                          cv=5, scoring="accuracy").mean()
    error = 1 - acc
    return ALPHA_W * error + BETA_W * (mask.sum() / n_features)


# ------------------------------------------------------------------
# 3. GREY WOLF OPTIMIZER
# ------------------------------------------------------------------
def gwo(n_wolves=20, max_iter=50, dim=n_features):
    # Initialize population (positions in [0, 1])
    wolves = np.random.rand(n_wolves, dim)
    fit = np.array([fitness(w) for w in wolves])

    order = np.argsort(fit)
    alpha, beta, delta = (wolves[order[i]].copy() for i in range(3))
    f_alpha, f_beta, f_delta = fit[order[0]], fit[order[1]], fit[order[2]]

    history = [f_alpha]

    for t in range(max_iter):
        a = 2 - 2 * t / max_iter               # decreases linearly 2 -> 0

        for i in range(n_wolves):
            new_pos = np.zeros(dim)
            for leader in (alpha, beta, delta):
                r1, r2 = np.random.rand(dim), np.random.rand(dim)
                A = 2 * a * r1 - a
                C = 2 * r2
                D = np.abs(C * leader - wolves[i])
                new_pos += leader - A * D
            wolves[i] = np.clip(new_pos / 3, 0, 1)

        # Evaluate and update alpha, beta, delta
        fit = np.array([fitness(w) for w in wolves])
        for i in range(n_wolves):
            if fit[i] < f_alpha:
                f_delta, delta = f_beta, beta.copy()
                f_beta, beta = f_alpha, alpha.copy()
                f_alpha, alpha = fit[i], wolves[i].copy()
            elif fit[i] < f_beta:
                f_delta, delta = f_beta, beta.copy()
                f_beta, beta = fit[i], wolves[i].copy()
            elif fit[i] < f_delta:
                f_delta, delta = fit[i], wolves[i].copy()

        history.append(f_alpha)
        print(f"Iteration {t + 1:3d}/{max_iter} | best fitness = {f_alpha:.4f} "
              f"| features = {(alpha > 0.5).sum()}")

    return alpha, f_alpha, history


# ------------------------------------------------------------------
# 4. RUN GWO
# ------------------------------------------------------------------
best_pos, best_fit, history = gwo(n_wolves=20, max_iter=50)
best_mask = best_pos > 0.5
selected = [f for f, m in zip(feature_names, best_mask) if m]

# ------------------------------------------------------------------
# 5. COMPARE: ALL FEATURES vs GWO-SELECTED FEATURES (on unseen test set)
# ------------------------------------------------------------------
model_all = make_model().fit(X_train, y_train)
acc_all = accuracy_score(y_test, model_all.predict(X_test))

model_gwo = make_model().fit(X_train[:, best_mask], y_train)
pred_gwo = model_gwo.predict(X_test[:, best_mask])
acc_gwo = accuracy_score(y_test, pred_gwo)

print("\n" + "=" * 55)
print("RESULTS")
print("=" * 55)
print(f"All features    : {n_features} features | test accuracy = {acc_all:.4f}")
print(f"GWO-selected    : {len(selected)} features | test accuracy = {acc_gwo:.4f}")
print(f"Selected features: {selected}")
print(f"Feature reduction: {100 * (1 - len(selected) / n_features):.1f}%")
print("\nClassification report (GWO-selected features):")
print(classification_report(y_test, pred_gwo, target_names=["Healthy", "Disease"]))

# ------------------------------------------------------------------
# 6. PLOTS
# ------------------------------------------------------------------
if plt is None:
    print("matplotlib not installed - skipping plots.")
    print("Best fitness per iteration:", [round(h, 4) for h in history])
else:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))

    ax[0].plot(history, marker="o", ms=3)
    ax[0].set_title("GWO Convergence Curve")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("Best fitness (lower is better)")
    ax[0].grid(alpha=0.3)

    bars = ax[1].bar(["All features", "GWO-selected"], [acc_all, acc_gwo],
                     color=["#8d99ae", "#2a9d8f"])
    ax[1].set_ylim(0.5, 1.0)
    ax[1].set_title("Test Accuracy Comparison")
    ax[1].set_ylabel("Accuracy")
    for b, v, n in zip(bars, [acc_all, acc_gwo], [n_features, len(selected)]):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 0.01,
                   f"{v:.3f}\n({n} feats)", ha="center")

    plt.tight_layout()
    plt.savefig("gwo_results.png", dpi=150)
    print("Saved plot: gwo_results.png")
