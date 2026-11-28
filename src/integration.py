"""INTEGRATION - smart_traffic_control(): CNN count + LSTM forecast -> one feature vector -> Random Forest -> green time.

Reconciling video and hourly CSV (calibrate_video_to_hourly):
  1. flow/hour = line_crossings * 3600 / video_duration  (fallback: unique_vehicles if < MIN_CROSSINGS crossings)
  2. utilisation u = min(1, flow / (LANES_IN_VIEW * SAT_FLOW_PER_LANE))
  3. hourly-scale current volume = u * p95(junction training volume)
  Fallback (no/unreadable/too-short video): historical median of that junction & hour, flagged in the output."""
import numpy as np, pandas as pd
from config import CONFIG
from data_prep import prepare_data
from lstm_module import LSTMPredictor
from rf_module import GreenTimeRF, make_rf_features, GMIN, GMAX
from cnn_module import run_cnn, PLURAL


class SmartTrafficSystem:
    def __init__(self, D, lstm, rf):
        self.D, self.lstm, self.rf = D, lstm, rf

    def calibrate_video_to_hourly(self, cnn, junction, hour):
        D = self.D
        if cnn is None or cnn["duration_s"] < 5:
            med = D.HIST_MEDIAN[junction].get(hour, np.median(list(D.HIST_MEDIAN[junction].values())))
            return int(round(med)), "fallback_historical_median"
        if cnn["line_crossings"] >= CONFIG["MIN_CROSSINGS"]:
            flow, method = cnn["line_crossings"] * 3600 / cnn["duration_s"], "line_crossing_flow"
        else:
            flow, method = cnn["unique_vehicles"] * 3600 / cnn["duration_s"], "unique_count_flow (few crossings, less reliable)"
        u = min(1.0, flow / (CONFIG["LANES_IN_VIEW"] * CONFIG["SAT_FLOW_PER_LANE"]))
        return int(round(u * D.P95[junction])), method + f" | video_flow={flow:.0f} veh/h, utilisation={u:.2f}"

    def pick_reference_timestamp(self, junction, hour):
        """The dataset is historical, so 'now' is replayed: latest test-period moment of this junction at this hour."""
        D = self.D; ts = D.SERIES[junction].index
        idx = np.arange(max(D.SPLIT[junction], D.W), len(ts)); sel = idx[ts[idx].hour == hour]
        if len(sel) == 0: raise ValueError(f"no test-period observation at hour {hour} for junction {junction}")
        return ts[sel[-1]]

    def control(self, video_path, junction, hour, as_of=None, verbose=True):
        D = self.D; junction, hour = int(junction), int(hour)
        if junction not in D.JUNCTIONS: raise ValueError(f"junction must be in {D.JUNCTIONS}")
        if not 0 <= hour <= 23: raise ValueError("hour must be 0-23")
        ts = pd.Timestamp(as_of) if as_of is not None else self.pick_reference_timestamp(junction, hour)
        notes = []

        # 1) CNN: current vehicle information
        cnn = None
        if video_path is None: notes.append("no video given -> fallback")
        else:
            try: cnn = run_cnn(video_path)
            except Exception as e: notes.append(f"CNN failed ({type(e).__name__}: {e}) -> fallback")
        current_hourly, method = self.calibrate_video_to_hourly(cnn, junction, hour)

        # 2) LSTM: forecast from historical CSV (only data BEFORE ts)
        pred = self.lstm.predict(junction, ts)

        # 3) combine -> 4) Random Forest -> 5) recommendation
        feats = make_rf_features(D, [current_hourly], [pred["predicted_vehicles"]], [hour], [ts.dayofweek], [junction])
        green = self.rf.predict(feats)["recommended_green_time"]
        assert GMIN <= green <= GMAX

        result = {"junction": junction, "hour": hour, "reference_time": str(ts),
                  "cnn_current_vehicles_in_view": None if cnn is None else cnn["current_vehicles"],
                  "cnn_unique_vehicles": None if cnn is None else cnn["unique_vehicles"],
                  "cnn_line_crossings": None if cnn is None else cnn["line_crossings"],
                  "cnn_class_counts": None if cnn is None else {k: cnn[k] for k in PLURAL.values()},
                  "current_vehicles_hourly_est": current_hourly, "current_source": method,
                  "predicted_vehicles": pred["predicted_vehicles"],
                  "rf_features": feats.iloc[0].round(3).to_dict(),
                  "recommended_green_time": green, "notes": notes}
        if verbose:
            print("=" * 64); print(f" SMART TRAFFIC CONTROL - junction {junction}, hour {hour:02d}:00 (replay of {ts})"); print("=" * 64)
            if cnn: print(f" CNN   : {cnn['current_vehicles']} vehicles in view now | {cnn['unique_vehicles']} unique | "
                          f"{cnn['line_crossings']} crossed line | by class {result['cnn_class_counts']}")
            else:   print(" CNN   : not available")
            print(f" CALIB : current hourly-scale volume = {current_hourly} veh/h  [{method}]")
            print(f" LSTM  : predicted volume next hour  = {pred['predicted_vehicles']} veh/h")
            print(f" RF    : RECOMMENDED GREEN TIME      = {green} s   (limits {GMIN}-{GMAX} s)")
            for n in notes: print(" NOTE  :", n)
        return result


SYSTEM = None

def build_system(csv_path=None, force_retrain=False):
    """Load data, train/load the LSTM, evaluate it, train the Random Forest, return the connected system."""
    global SYSTEM
    D = prepare_data(csv_path)
    lstm = LSTMPredictor(D); lstm.train(force=force_retrain)
    rf = GreenTimeRF(D)
    if not force_retrain and rf.load():
        print("Loaded saved Random Forest from", "outputs/random_forest_green.pkl")
    else:
        lstm.evaluate()          # fills meta_test['predicted'] needed to train the RF
        rf.train()
    SYSTEM = SmartTrafficSystem(D, lstm, rf)
    return SYSTEM


def smart_traffic_control(video_path, junction, hour, **kw):
    """Public entry point. Call build_system() once first."""
    if SYSTEM is None: raise RuntimeError("call build_system() first")
    return SYSTEM.control(video_path, junction, hour, **kw)
