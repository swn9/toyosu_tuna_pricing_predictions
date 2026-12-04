import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_pinball_loss, mean_absolute_error

# run from the project folder so the data paths work
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

QUANTILES = [0.1, 0.5, 0.9]  # lower bound, median (expected), upper bound

# load the splits made in eda notebook
train, val, test = pd.read_csv("train_val_test_data/train.csv"), pd.read_csv("train_val_test_data/val.csv"), pd.read_csv("train_val_test_data/test.csv")

# features = everything except the date and target
features = [c for c in train.columns if c not in ["date", "target",  "high", "low"]]
categoricals = ["product", "origin", "series"]

# --------- Data Prep for NN ---------
# one hot encode
columns = pd.get_dummies(train[features], columns=categoricals).columns

def prep(df):
    X = pd.get_dummies(df[features], columns=categoricals, dtype=float)
    return X.reindex(columns=columns, fill_value=0)

scaler = StandardScaler().fit(prep(train))
X_train, y_train = scaler.transform(prep(train)), train["target"]
X_val, y_val = scaler.transform(prep(val)), val["target"]
X_test, y_test = scaler.transform(prep(test)), test["target"]


# pinball loss, same as the xgb model - have to define because isn't set in keras
# make_pinball(q) returns the loss function for quantile q
def make_pinball(q):
  def pinball(y_true, y_pred):
    e = y_true - y_pred
    return tf.reduce_mean(tf.maximum(q * e, (q - 1) * e))
  return pinball


def create_model(my_inputs, my_outputs, my_learning_rate, q):
  model = tf.keras.Model(inputs=my_inputs, outputs=my_outputs)

  model.compile(optimizer=tf.keras.optimizers.Adam(
      learning_rate=my_learning_rate), # Set learning rate
      loss=make_pinball(q)) # Set loss function

  return model


def train_model(model, features, label, epochs, batch_size):
  # early stopping at 20 epochs
  stop = tf.keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)
  # fit model 
  model.fit(x=features, y=label, batch_size=batch_size,
            epochs=epochs, shuffle=True, validation_data=(X_val, y_val),
            callbacks=[stop], verbose=0)

  return stop.best_epoch + 1


def build_model(params, q):
  # Input layer, then hidden layers, then one output
  inputs = tf.keras.Input(shape=(X_train.shape[1],))
  x = inputs
  for n in range(params["layers"]):
    x = tf.keras.layers.Dense(params["units"], activation="relu")(x)
    x = tf.keras.layers.Dropout(params["dropout"])(x)
  outputs = tf.keras.layers.Dense(1)(x)

  return create_model(inputs, outputs, params["learning_rate"], q)


# tuning: try every combination, keep the one with the lowest pinball loss on validation
grid = ParameterGrid({"layers": [1, 2, 3],
                      "units": [32, 64, 128],
                      "dropout": [0.0, 0.2],
                      "learning_rate": [0.001, 0.0003]})

# tune a separate network for each quantile
preds = {}
for q in QUANTILES:
  best_loss = None
  for params in grid:
    model = build_model(params, q)
    n_epochs = train_model(model, X_train, y_train, epochs=500, batch_size=64)

    loss = mean_pinball_loss(y_val, model.predict(X_val, verbose=0).ravel(), alpha=q)

    if best_loss is None or loss < best_loss:
      best_loss, best_params = loss, params
      best_epochs = n_epochs

  print(f"q={q} best params:", best_params, "| epochs:", best_epochs)

  # seed averaging - retrain the best settings with 5 different random starts then average
  # one network's result can be luck, the average is more stable
  seed_preds = []
  for seed in [1, 2, 3, 4, 5]:
    tf.keras.utils.set_random_seed(seed)
    model = build_model(best_params, q)
    train_model(model, X_train, y_train, epochs=500, batch_size=64)
    seed_preds.append(model.predict(X_test, verbose=0).ravel())
  preds[q] = np.mean(seed_preds, axis=0)


# ------------------------- Results / Scoring -------------------------
# results for tuned median model (average of the 5 seeds)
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
test["nn_q10"] = preds[0.1]
test["nn_pred"] = pred  # median = expected move, used in the backtest
test["nn_q90"] = preds[0.9]
test.to_csv("prediction_results/test_nn_preds.csv", index=False)


# plot: actual move vs expected move with the 0.1-0.9 band, for the 4 biggest series
fig, axes = plt.subplots(4, 1, figsize=(12, 12))
for ax, s in zip(axes, test["series"].value_counts().index[:4]):
    d = test[test["series"] == s]
    dates = pd.to_datetime(d["date"])
    ax.fill_between(dates, d["nn_q10"], d["nn_q90"], alpha=0.3, label="0.1 - 0.9 band")
    ax.plot(dates, d["nn_pred"], label="expected (0.5)")
    ax.plot(dates, d["target"], "k.", markersize=3, label="actual")
    ax.set_title(s)
axes[0].legend()
plt.tight_layout()
plt.savefig("figures/nn_quantiles.png")
plt.show()
