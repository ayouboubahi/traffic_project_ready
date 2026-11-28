"""Dataset loading + preprocessing shared by the LSTM and Random Forest modules.
One hourly series per junction, chronological split, train-only scaling, sliding windows."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from config import CONFIG


def find_traffic_csv():
    """Find the traffic CSV in local, Kaggle, or Colab-mounted input folders."""
    candidates = [Path("traffic.csv"), Path("/content/traffic.csv")]
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        candidates.extend(kaggle_input.rglob("*.csv"))
    for p in candidates:
        if p.exists() and p.is_file():
            try:
                cols = set(pd.read_csv(p, nrows=2).columns.str.strip())
                if {"DateTime", "Junction", "Vehicles"}.issubset(cols):
                    print("Using traffic dataset:", p)
                    return p
            except Exception:
                continue
    try:  # optional KaggleHub fallback when internet is enabled
        import kagglehub
        d = Path(kagglehub.dataset_download("fedesoriano/traffic-prediction-dataset"))
        for p in d.rglob("*.csv"):
            try:
                cols = set(pd.read_csv(p, nrows=2).columns.str.strip())
                if {"DateTime", "Junction", "Vehicles"}.issubset(cols):
                    return p
            except Exception:
                continue
    except Exception as e:
        print("Automatic dataset download unavailable:", repr(e)[:200])
    raise FileNotFoundError(
        "Could not find a CSV containing DateTime, Junction, Vehicles. "
        "Attach the Kaggle Traffic Prediction Dataset or upload its CSV in the Gradio interface."
    )


def prepare_data(csv_path=None):
    W = CONFIG["WINDOW"]
    csv_path = csv_path or find_traffic_csv()
    raw = pd.read_csv(csv_path)
    raw.columns = [c.strip() for c in raw.columns]
    raw["DateTime"] = pd.to_datetime(raw["DateTime"])
    raw = raw.sort_values(["Junction", "DateTime"]).reset_index(drop=True)
    print(csv_path, raw.shape)

    JUNCTIONS = sorted(raw["Junction"].unique().tolist())
    SERIES, SPLIT, SCALER, P95, HIST_MEDIAN, FEAT = {}, {}, {}, {}, {}, {}
    for k, j in enumerate(JUNCTIONS):
        s = raw[raw.Junction == j].drop_duplicates("DateTime").set_index("DateTime")["Vehicles"].astype(float)
        full = pd.date_range(s.index.min(), s.index.max(), freq="h")
        n_missing = len(full) - len(s)
        s = s.reindex(full).ffill()                      # causal gap filling
        SERIES[j] = s
        n = len(s); sp = int(n * CONFIG["TRAIN_FRAC"]); SPLIT[j] = sp
        tr = s.iloc[:sp]                                 # TRAIN-ONLY statistics (no leakage)
        mn, mx = float(tr.min()), float(tr.max()); SCALER[j] = (mn, mx)
        P95[j] = float(tr.quantile(0.95))
        HIST_MEDIAN[j] = tr.groupby(tr.index.hour).median().to_dict()
        h, d = s.index.hour.values, s.index.dayofweek.values
        onehot = np.zeros((n, len(JUNCTIONS)), dtype="float32"); onehot[:, k] = 1
        FEAT[j] = np.column_stack([
            (s.values - mn) / (mx - mn + 1e-9),
            np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
            np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7), onehot]).astype("float32")
        print(f"Junction {j}: {n} hourly steps ({s.index.min()} -> {s.index.max()}), "
              f"filled gaps={n_missing}, train<{sp}, p95(train)={P95[j]:.0f}")

    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}
    meta_rows = []
    for j in JUNCTIONS:
        idx = np.arange(W, len(SERIES[j]))
        X = np.stack([FEAT[j][i-W:i] for i in idx]); y = FEAT[j][idx, 0]
        sp = SPLIT[j]; vsp = int(sp * 0.9)               # last 10 % of train = validation
        masks = {"train": idx < vsp, "val": (idx >= vsp) & (idx < sp), "test": idx >= sp}
        for name, m in masks.items():
            parts[name][0].append(X[m]); parts[name][1].append(y[m])
        te = idx[masks["test"]]
        meta_rows.append(pd.DataFrame({"timestamp": SERIES[j].index[te], "junction": j,
                                       "actual": SERIES[j].values[te], "prev": SERIES[j].values[te-1]}))
    Xtr, ytr = [np.concatenate(v) for v in parts["train"]]
    Xva, yva = [np.concatenate(v) for v in parts["val"]]
    Xte, yte = [np.concatenate(v) for v in parts["test"]]
    meta_test = pd.concat(meta_rows, ignore_index=True)
    print("windows train/val/test:", Xtr.shape, Xva.shape, Xte.shape)
    return SimpleNamespace(W=W, JUNCTIONS=JUNCTIONS, SERIES=SERIES, SPLIT=SPLIT, SCALER=SCALER, P95=P95,
                           HIST_MEDIAN=HIST_MEDIAN, FEAT=FEAT, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva,
                           Xte=Xte, yte=yte, meta_test=meta_test, raw=raw)


if __name__ == "__main__":
    D = prepare_data()
    print(D.raw.head())
