"""MODULE 2 - LSTM short-term traffic prediction (PyTorch).
Input: previous 24 hourly observations (+ time features). Output: next-hour vehicle volume."""
import time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import CONFIG, OUT, SEED


def metrics(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))


class LSTMPredictor:
    def __init__(self, D):
        self.D = D
        self.model = None
        self.history = {"train": [], "val": []}

    # ---------------- torch-specific parts ----------------
    @staticmethod
    def _build_net(n_feat, hidden):
        import torch.nn as nn

        class LSTMNet(nn.Module):
            def __init__(s):
                super().__init__()
                L = CONFIG["LSTM_LAYERS"]
                s.lstm = nn.LSTM(n_feat, hidden, num_layers=L, dropout=0.2 if L > 1 else 0.0, batch_first=True)
                s.head = nn.Sequential(nn.Linear(hidden, 16), nn.ReLU(), nn.Linear(16, 1))
            def forward(s, x):
                o, _ = s.lstm(x)
                return s.head(o[:, -1]).squeeze(-1)
        return LSTMNet()

    def _fit(self, Xtr, ytr, Xva, yva):
        import torch, torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        torch.manual_seed(SEED)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self._build_net(Xtr.shape[2], CONFIG["LSTM_HIDDEN"]).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=CONFIG["LSTM_LR"])
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                            batch_size=CONFIG["LSTM_BATCH"], shuffle=True)
        best, best_state = float("inf"), None
        t0 = time.time()
        for ep in range(CONFIG["LSTM_EPOCHS"]):
            self.model.train(); tl = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad(); loss = loss_fn(self.model(xb), yb); loss.backward(); opt.step()
                tl += loss.item() * len(xb)
            tl /= len(Xtr)
            vl = float(np.mean((self._predict_scaled(Xva) - yva) ** 2))
            self.history["train"].append(tl); self.history["val"].append(vl)
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in self.model.state_dict().items()}
            print(f"epoch {ep+1:02d}  train_mse={tl:.5f}  val_mse={vl:.5f}")
        self.model.load_state_dict(best_state)          # keep best validation epoch
        torch.save(best_state, OUT / "lstm_weights.pt")
        print(f"LSTM trained in {time.time()-t0:.0f}s on {self.device}")

    def _predict_scaled(self, X, batch=2048):
        import torch
        self.model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                out.append(self.model(torch.tensor(np.asarray(X[i:i+batch])).to(self.device)).cpu().numpy())
        return np.concatenate(out)

    def load_weights(self):
        import torch
        path = OUT / "lstm_weights.pt"
        if not path.exists():
            return False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self._build_net(self.D.Xtr.shape[2], CONFIG["LSTM_HIDDEN"]).to(self.device)
        try:
            self.model.load_state_dict(torch.load(path, map_location=self.device))
        except (RuntimeError, KeyError) as exc:
            print("Saved LSTM weights are incompatible with the current architecture; retraining.", exc)
            self.model = None
            return False
        self.model.eval()
        return True

    # ---------------- framework-independent parts ----------------
    def train(self, force=False):
        D = self.D
        if not force and self.load_weights():
            print("Loaded saved LSTM weights from", OUT / "lstm_weights.pt"); return
        self._fit(D.Xtr, D.ytr, D.Xva, D.yva)

    def to_vehicles(self, scaled, junctions):
        D = self.D; out = np.empty(len(scaled), dtype=float)
        for j in D.JUNCTIONS:
            m = np.asarray(junctions) == j; mn, mx = D.SCALER[j]
            out[m] = scaled[m] * (mx - mn + 1e-9) + mn
        return np.clip(out, 0, None)

    def evaluate(self, plot=True):
        D = self.D; mt = D.meta_test
        mt["predicted"] = self.to_vehicles(self._predict_scaled(D.Xte), mt["junction"].values)
        rows = []
        for j in D.JUNCTIONS + ["ALL"]:
            m = mt if j == "ALL" else mt[mt.junction == j]
            a, b = metrics(m.actual, m.predicted), metrics(m.actual, m.prev)
            rows.append({"junction": j, "n_test": len(m), **{f"LSTM_{k}": v for k, v in a.items()},
                         **{f"Naive_{k}": v for k, v in b.items()}})
        table = pd.DataFrame(rows).round(3)       # Naive = persistence baseline (next hour = last hour)
        print(table.to_string(index=False))
        table.to_csv(OUT / "lstm_metrics.csv", index=False)
        mt.to_csv(OUT / "lstm_predictions_test.csv", index=False)
        if plot:
            fig, ax = plt.subplots(len(D.JUNCTIONS) + 1, 1, figsize=(12, 3 * (len(D.JUNCTIONS) + 1)))
            if self.history["train"]:
                ax[0].plot(self.history["train"], label="train"); ax[0].plot(self.history["val"], label="validation")
            ax[0].set_title("LSTM loss (scaled MSE)"); ax[0].legend()
            for a_, j in zip(ax[1:], D.JUNCTIONS):
                m = mt[mt.junction == j].head(7 * 24)
                a_.plot(m.timestamp, m.actual, label="actual"); a_.plot(m.timestamp, m.predicted, label="LSTM prediction")
                a_.set_title(f"Junction {j} - first 7 test days"); a_.set_ylabel("vehicles/h"); a_.legend()
            plt.tight_layout(); plt.savefig(OUT / "lstm_actual_vs_predicted.png", dpi=120); plt.show()
        return table

    def predict(self, junction, as_of_ts):
        """Predict volume of the hour starting at as_of_ts using ONLY the W hours before it."""
        D = self.D; j = int(junction); i = D.SERIES[j].index.get_loc(as_of_ts)
        assert i >= D.W, "not enough history"
        x = D.FEAT[j][i-D.W:i][None]
        v = float(self.to_vehicles(self._predict_scaled(x), [j])[0])
        return {"junction": j, "predicted_vehicles": int(round(v))}


if __name__ == "__main__":
    from data_prep import prepare_data
    D = prepare_data()
    lstm = LSTMPredictor(D); lstm.train(); lstm.evaluate()
    print(lstm.predict(1, D.SERIES[1].index[D.SPLIT[1] + 100]))
