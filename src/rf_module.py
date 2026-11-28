"""MODULE 3 - Random Forest green-light recommendation.
NOTE: the Kaggle data has NO green durations. The target below is a SIMULATED, rule-based label (prototype)."""
import joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from config import CONFIG, OUT, SEED
from lstm_module import metrics

GMIN, GMAX = CONFIG["GREEN_MIN"], CONFIG["GREEN_MAX"]
RF_PKL = OUT / "random_forest_green.pkl"
RF_FEATURES = ["current_vehicles", "predicted_vehicles", "hour", "day_of_week",
               "junction", "density", "trend", "is_weekend"]


def simulate_green_time(current, next_actual, p95, rng):
    """demand = 0.4*current + 0.6*actual_next ; ratio = clip(demand/p95, 0, 1)
       green  = GMIN + (GMAX-GMIN)*ratio + N(0, 2s), clipped to [GMIN, GMAX]."""
    demand = 0.4 * np.asarray(current) + 0.6 * np.asarray(next_actual)
    ratio = np.clip(demand / np.asarray(p95), 0, 1)
    g = GMIN + (GMAX - GMIN) * ratio + rng.normal(0, 2.0, size=len(ratio))
    return np.clip(g, GMIN, GMAX)


def make_rf_features(D, current, predicted, hour, dow, junction):
    cur, pred = np.asarray(current, float), np.asarray(predicted, float)
    p95 = np.array([D.P95[int(j)] for j in np.atleast_1d(junction)])
    return pd.DataFrame({"current_vehicles": cur, "predicted_vehicles": pred,
                         "hour": hour, "day_of_week": dow, "junction": junction,
                         "density": cur / p95,          # load relative to the junction's p95
                         "trend": pred - cur,           # expected change in demand
                         "is_weekend": (np.asarray(dow) >= 5).astype(int)})[RF_FEATURES]


class GreenTimeRF:
    def __init__(self, D):
        self.D = D
        self.model = RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_leaf=5,
                                           n_jobs=-1, random_state=SEED)

    def save(self):
        joblib.dump(self.model, RF_PKL)

    def load(self):
        """Load a saved Random Forest if it exists and expects the same features; else return False."""
        if not RF_PKL.exists():
            return False
        try:
            m = joblib.load(RF_PKL)
        except Exception as exc:
            print("Could not load saved Random Forest; retraining.", repr(exc)[:200]); return False
        names = getattr(m, "feature_names_in_", None)
        if getattr(m, "n_features_in_", None) != len(RF_FEATURES) or (names is not None and list(names) != RF_FEATURES):
            print("Saved Random Forest uses different features; retraining."); return False
        self.model = m
        return True

    def train(self, plot=True):
        """Requires D.meta_test['predicted'] (call LSTMPredictor.evaluate() first)."""
        D = self.D; mt = D.meta_test
        if "predicted" not in mt:
            raise RuntimeError("Run the LSTM first: LSTMPredictor.evaluate() fills meta_test['predicted'].")
        ts = pd.to_datetime(mt.timestamp)
        df = make_rf_features(D, mt.prev.values, mt.predicted.values, ts.dt.hour.values,
                              ts.dt.dayofweek.values, mt.junction.values)
        df.insert(0, "timestamp", ts.values)
        df["green_time_sim"] = simulate_green_time(mt.prev.values, mt.actual.values,
                                                   [D.P95[j] for j in mt.junction], np.random.default_rng(SEED))
        df = df.sort_values(["junction", "timestamp"]).reset_index(drop=True)
        pos = df.groupby("junction").cumcount(); size = df.groupby("junction")["junction"].transform("size")
        is_train = pos < CONFIG["RF_TRAIN_FRAC"] * size            # chronological split per junction
        tr, te = df[is_train], df[~is_train]
        self.model.fit(tr[RF_FEATURES], tr.green_time_sim)
        self.save()
        pred = np.clip(self.model.predict(te[RF_FEATURES]), GMIN, GMAX)
        m = metrics(te.green_time_sim, pred)
        print("Random Forest vs SIMULATED target (s):", {k: round(v, 3) for k, v in m.items()},
              f"| train={len(tr)} test={len(te)}")
        pd.DataFrame([m]).round(3).to_csv(OUT / "rf_metrics.csv", index=False)
        te.assign(rf_prediction=pred).to_csv(OUT / "rf_predictions_test.csv", index=False)
        if plot:
            imp = pd.Series(self.model.feature_importances_, index=RF_FEATURES).sort_values()
            fig, ax = plt.subplots(1, 2, figsize=(13, 4))
            imp.plot.barh(ax=ax[0]); ax[0].set_title("Random Forest feature importance")
            ax[1].scatter(te.green_time_sim, pred, s=4, alpha=.4); ax[1].plot([GMIN, GMAX], [GMIN, GMAX], "r--")
            ax[1].set_xlabel("simulated green time (s)"); ax[1].set_ylabel("RF prediction (s)"); ax[1].set_title("RF test set")
            plt.tight_layout(); plt.savefig(OUT / "rf_importance_and_fit.png", dpi=120); plt.show()
        return m

    def predict(self, features_df):
        g = float(self.model.predict(features_df[RF_FEATURES])[0])
        return {"recommended_green_time": int(round(min(max(g, GMIN), GMAX)))}   # enforce safety limits


if __name__ == "__main__":
    from data_prep import prepare_data
    from lstm_module import LSTMPredictor
    D = prepare_data()
    lstm = LSTMPredictor(D); lstm.train(); lstm.evaluate()
    rf = GreenTimeRF(D); rf.train()
    f = make_rf_features(D, [60], [75], [18], [4], [1])
    print(f); print(rf.predict(f))
