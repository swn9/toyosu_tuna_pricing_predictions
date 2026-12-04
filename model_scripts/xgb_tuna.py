import os
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_pinball_loss, mean_absolute_error

# run from the project folder (one level up) 
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

QUANTILES = [0.1, 0.5, 0.9]  # lower bound, median (expected), upper bound

# load the splits made in eda notebook
train, val, test = pd.read_csv("train_val_test_data/train.csv"), pd.read_csv("train_val_test_data/val.csv"), pd.read_csv("train_val_test_data/test.csv")

# features = everything except the date and target
features = [c for c in train.columns if c not in ["date", "target", "high", "low"]]
categoricals = ["product", "origin", "series"]

# same data prep as the NN for consistency -> one hot encode, fill blanks with the training median
columns = pd.get_dummies(train[features], columns=categoricals).columns
# prep function ensures identical input columns for each of train, val, test
def prep(df):
    X = pd.get_dummies(df[features], columns=categoricals, dtype=float)
    return X.reindex(columns=columns, fill_value=0)


X_train, y_train = prep(train), train["target"]
X_val, y_val = prep(val), val["target"]
X_test, y_test = prep(test), test["target"]

# tuning: try every combination, keep the one with the lowest pinball loss on validation
grid = ParameterGrid({"max_depth": [2, 3, 4, 6],
                      "learning_rate": [0.01, 0.05, 0.1],
                      "min_child_weight": [1, 5, 20],
                      "subsample": [0.7, 1.0]})


# tune a separate model for each quantile
preds = {}
for q in QUANTILES:
    best_loss, best_model = None, None
    for params in grid:
        model = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                                 n_estimators=2000, early_stopping_rounds=50,
                                 tree_method="hist", **params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        loss = mean_pinball_loss(y_val, model.predict(X_val), alpha=q)

        if best_loss is None or loss < best_loss:
            best_loss, best_model, best_params = loss, model, params

    print(f"q={q} best params:", best_params, "| trees:", best_model.best_iteration + 1)
    preds[q] = best_model.predict(X_test)
    if q == 0.5:
        median_model = best_model  # keep for feature importance


# ------------------------- Results / Scoring -------------------------
# results for tuned model 
pred = preds[0.5]
right = (pred > 0) == (y_test > 0)  # did it call up vs. not-up correctly
print(f"\ntest: n = {len(y_test)}")
print(f"  MAE   {mean_absolute_error(y_test, pred):.4f}")
print(f"  RMSE  {((pred - y_test) ** 2).mean() ** 0.5:.4f}")
print(f"  direction (all days)          {right.mean():.1%}")
print(f"  direction (only when moved)   {right[y_test != 0].mean():.1%}")

# interval check should be about 80% of actual moves should land between the 0.1 and 0.9 predictions
inside = (y_test >= preds[0.1]) & (y_test <= preds[0.9])
print(f"  80% interval coverage         {inside.mean():.1%}")
print(f"  avg interval width            {(preds[0.9] - preds[0.1]).mean():.4f}")
for q in QUANTILES:
    print(f"  pinball loss q={q}           {mean_pinball_loss(y_test, preds[q], alpha=q):.4f}")


# save test data with predictions for backtesting later
test["xgb_q10"] = preds[0.1]
test["xgb_pred"] = pred  # median = expected move, used in the backtest
test["xgb_q90"] = preds[0.9]
test.to_csv("prediction_results/test_xgb_preds.csv", index=False)

# top 10 most important features
importance = pd.Series(median_model.feature_importances_, index=columns).sort_values(ascending=False)
print("\nTop features:\n", importance.head(10).round(3))


# plot: actual move vs expected move with the 0.1-0.9 band, for the 4 biggest series
fig, axes = plt.subplots(4, 1, figsize=(12, 12))
for ax, s in zip(axes, test["series"].value_counts().index[:4]):
    d = test[test["series"] == s]
    dates = pd.to_datetime(d["date"])
    ax.fill_between(dates, d["xgb_q10"], d["xgb_q90"], alpha=0.3, label="0.1 - 0.9 band")
    ax.plot(dates, d["xgb_pred"], label="expected (0.5)")
    ax.plot(dates, d["target"], "k.", markersize=3, label="actual")
    ax.set_title(s)
axes[0].legend()
plt.tight_layout()
plt.savefig("figures/xgb_quantiles.png")
plt.show()
