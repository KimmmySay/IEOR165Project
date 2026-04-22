# IEOR 165 project - house price prediction
# OLS, Ridge, Nadaraya-Watson on the housing dataset

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold

# config
SEED = 42
TEST_FRAC = 0.20
CV_FOLDS = 5

DATA_PATH = Path("project_dataset_housing.csv")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

np.random.seed(SEED)

# load + preprocess
print("loading data...")

df = pd.read_csv(DATA_PATH)
print(f"shape: {df.shape}")
print(df.head(3))
print("missing values:")
print(df.isnull().sum().to_string())

# yes/no -> 1/0
binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating",
               "airconditioning", "prefarea"]
for c in binary_cols:
    df[c] = (df[c] == "yes").astype(int)

# one-hot the furnishing column, drop "furnished" as the reference
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)

print("columns after encoding:", list(df.columns))

y = df["price"].values.astype(float)
X_raw = df.drop(columns=["price"]).values.astype(float)
feature_names = df.drop(columns=["price"]).columns.tolist()
print(f"features ({len(feature_names)}):", feature_names)

# train / test split
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=TEST_FRAC, random_state=SEED,
)
print(f"train: {X_train_raw.shape[0]}, test: {X_test_raw.shape[0]}")

# standardize using training stats only (don't peek at the test set)
x_mean = X_train_raw.mean(axis=0)
x_std = X_train_raw.std(axis=0, ddof=0)
X_train = (X_train_raw - x_mean) / x_std
X_test = (X_test_raw - x_mean) / x_std

# center y so we can drop the intercept inside ridge
y_mean = y_train.mean()
y_train_c = y_train - y_mean

# OLS uses an intercept column
X_train_int = np.column_stack([np.ones(X_train.shape[0]), X_train])
X_test_int = np.column_stack([np.ones(X_test.shape[0]), X_test])

n_train, p = X_train.shape
print(f"p = {p}")


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


# Model 1: OLS  -- beta = (X^T X)^-1 X^T y
print("\n--- OLS ---")
XtX = X_train_int.T @ X_train_int
XtY = X_train_int.T @ y_train
beta_ols = np.linalg.solve(XtX, XtY)   # solve is more stable than inv
y_pred_train_ols = X_train_int @ beta_ols
y_pred_test_ols = X_test_int @ beta_ols

mse_train_ols = mse(y_train, y_pred_train_ols)
mse_test_ols = mse(y_test, y_pred_test_ols)

print(f"train MSE: {mse_train_ols:.4e}")
print(f"test  MSE: {mse_test_ols:.4e}")
print(f"intercept: {beta_ols[0]:.4f}")
for name, coef in zip(feature_names, beta_ols[1:]):
    print(f"  {name:28s}  {coef: .4f}")


# Model 2: Ridge with 5-fold CV to pick lambda
# beta(lam) = (X^T X + lam I)^-1 X^T y_centered
print("\n--- Ridge ---")

def ridge_fit(X, y_c, lam):
    p = X.shape[1]
    A = X.T @ X + lam * np.eye(p)
    return np.linalg.solve(A, X.T @ y_c)


lambdas = np.logspace(-3, 6, 60)   # 1e-3 to 1e6
kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

cv_mse_ridge = np.zeros(len(lambdas))
for i, lam in enumerate(lambdas):
    fold_mses = []
    for tr_idx, va_idx in kf.split(X_train):
        X_tr, X_va = X_train[tr_idx], X_train[va_idx]
        y_tr, y_va = y_train[tr_idx], y_train[va_idx]
        # re-center y inside the fold
        y_tr_mean = y_tr.mean()
        y_tr_c = y_tr - y_tr_mean
        beta = ridge_fit(X_tr, y_tr_c, lam)
        y_pred_va = y_tr_mean + X_va @ beta
        fold_mses.append(mse(y_va, y_pred_va))
    cv_mse_ridge[i] = np.mean(fold_mses)

best_idx = int(np.argmin(cv_mse_ridge))
best_lambda = float(lambdas[best_idx])
print(f"best lambda: {best_lambda:.4f}")
print(f"CV MSE at best lambda: {cv_mse_ridge[best_idx]:.4e}")

# refit on full training set
beta_ridge = ridge_fit(X_train, y_train_c, best_lambda)
y_pred_train_ridge = y_mean + X_train @ beta_ridge
y_pred_test_ridge = y_mean + X_test @ beta_ridge
mse_train_ridge = mse(y_train, y_pred_train_ridge)
mse_test_ridge = mse(y_test, y_pred_test_ridge)
print(f"train MSE: {mse_train_ridge:.4e}")
print(f"test  MSE: {mse_test_ridge:.4e}")
for name, coef in zip(feature_names, beta_ridge):
    print(f"  {name:28s}  {coef: .4f}")

# ridge CV plot
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(lambdas, cv_mse_ridge, "o-", markersize=4, linewidth=1.2)
ax.axvline(best_lambda, color="red", linestyle="--", linewidth=1,
           label=f"best $\\lambda$ = {best_lambda:.3g}")
ax.set_xlabel(r"Regularization multiplier $\lambda$ (log scale)")
ax.set_ylabel("5-fold CV MSE")
ax.set_title("Ridge Regression: CV MSE vs. $\\lambda$")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "ridge_cv.png", dpi=150)
plt.close()
print(f"saved {OUT_DIR/'ridge_cv.png'}")


# Model 3: Nadaraya-Watson on a single feature
# K(u) = (1/sqrt(2*pi)) * exp(-u^2/2)
# y_hat(x) = sum_i K((x-x_i)/h)*y_i / sum_i K((x-x_i)/h)
print("\n--- Nadaraya-Watson ---")

# pick the feature most correlated with price (training data only)
train_df = pd.DataFrame(X_train_raw, columns=feature_names)
train_df["price"] = y_train
corrs = train_df.corr()["price"].drop("price").abs().sort_values(ascending=False)
print("|r| with price:")
print(corrs.to_string())
kernel_feature = "area"
j = feature_names.index(kernel_feature)
print(f"using feature: {kernel_feature}")

x_train_k = X_train_raw[:, j]
x_test_k = X_test_raw[:, j]


def gaussian_kernel(u):
    return np.exp(-0.5 * u * u) / np.sqrt(2 * np.pi)


def nw_predict(x_query, x_fit, y_fit, h):
    # vectorized NW estimator
    x_query = np.atleast_1d(x_query).astype(float)
    u = (x_query[:, None] - x_fit[None, :]) / h
    K = gaussian_kernel(u)
    W = K.sum(axis=1)
    # if a query point is far from everything the weights underflow to 0,
    # in that case fall back to the training mean
    safe = W > 0
    preds = np.empty_like(x_query, dtype=float)
    preds[safe] = (K[safe] @ y_fit) / W[safe]
    preds[~safe] = y_fit.mean()
    return preds


# area is roughly 1700-16200 so try h from 50 to 15000
bandwidths = np.logspace(np.log10(50), np.log10(15000), 50)

cv_mse_nw = np.zeros(len(bandwidths))
for i, h in enumerate(bandwidths):
    fold_mses = []
    for tr_idx, va_idx in kf.split(x_train_k):
        x_tr = x_train_k[tr_idx]; y_tr = y_train[tr_idx]
        x_va = x_train_k[va_idx]; y_va = y_train[va_idx]
        y_pred_va = nw_predict(x_va, x_tr, y_tr, h)
        fold_mses.append(mse(y_va, y_pred_va))
    cv_mse_nw[i] = np.mean(fold_mses)

best_idx_nw = int(np.argmin(cv_mse_nw))
best_h = float(bandwidths[best_idx_nw])
print(f"best h: {best_h:.4f}")
print(f"CV MSE at best h: {cv_mse_nw[best_idx_nw]:.4e}")

# evaluate using the full training set
y_pred_train_nw = nw_predict(x_train_k, x_train_k, y_train, best_h)
y_pred_test_nw = nw_predict(x_test_k, x_train_k, y_train, best_h)
mse_train_nw = mse(y_train, y_pred_train_nw)
mse_test_nw = mse(y_test, y_pred_test_nw)
print(f"train MSE: {mse_train_nw:.4e}")
print(f"test  MSE: {mse_test_nw:.4e}")

# CV plot
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogx(bandwidths, cv_mse_nw, "o-", markersize=4, linewidth=1.2)
ax.axvline(best_h, color="red", linestyle="--", linewidth=1,
           label=f"best $h$ = {best_h:.1f}")
ax.set_xlabel("Bandwidth $h$ (log scale)")
ax.set_ylabel("5-fold CV MSE")
ax.set_title("Nadaraya-Watson on 'area': CV MSE vs. bandwidth")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "nw_cv.png", dpi=150)
plt.close()
print(f"saved {OUT_DIR/'nw_cv.png'}")

# fit curve plot
xs = np.linspace(x_train_k.min(), x_train_k.max(), 400)
ys = nw_predict(xs, x_train_k, y_train, best_h)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(x_train_k, y_train, alpha=0.35, s=18, label="train data")
ax.plot(xs, ys, color="red", linewidth=2, label=f"NW fit (h={best_h:.1f})")
ax.set_xlabel("area (sq ft)")
ax.set_ylabel("price")
ax.set_title("Nadaraya-Watson fit of price on area")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "nw_fit.png", dpi=150)
plt.close()


# summary
print("\n--- summary (test MSE) ---")
print(f"{'Model':<45s} {'Test MSE':>14s}")
print("-" * 60)
print(f"{'OLS':<45s} {mse_test_ols:>14.4e}")
print(f"{'Ridge (lambda='+f'{best_lambda:.3g}'+')':<45s} {mse_test_ridge:>14.4e}")
print(f"{'NW on area (h='+f'{best_h:.1f}'+')':<45s} {mse_test_nw:>14.4e}")

# dump everything to JSON for the report
results = {
    "n_train": int(X_train.shape[0]),
    "n_test":  int(X_test.shape[0]),
    "feature_names": feature_names,
    "feature_means_train": x_mean.tolist(),
    "feature_stds_train":  x_std.tolist(),
    "y_mean_train": float(y_mean),
    "ols": {
        "beta0_on_std":  float(beta_ols[0]),
        "beta_on_std":   beta_ols[1:].tolist(),
        "train_mse":     mse_train_ols,
        "test_mse":      mse_test_ols,
    },
    "ridge": {
        "best_lambda":   best_lambda,
        "cv_mse_best":   float(cv_mse_ridge[best_idx]),
        "beta_on_std":   beta_ridge.tolist(),
        "train_mse":     mse_train_ridge,
        "test_mse":      mse_test_ridge,
        "lambdas_grid":  lambdas.tolist(),
        "cv_mses":       cv_mse_ridge.tolist(),
    },
    "nw": {
        "feature":       kernel_feature,
        "best_h":        best_h,
        "cv_mse_best":   float(cv_mse_nw[best_idx_nw]),
        "train_mse":     mse_train_nw,
        "test_mse":      mse_test_nw,
        "bandwidths":    bandwidths.tolist(),
        "cv_mses":       cv_mse_nw.tolist(),
    },
}

with open(OUT_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"saved {OUT_DIR/'results.json'}")
print("done")
