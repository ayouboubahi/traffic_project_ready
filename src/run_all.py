"""Run the COMPLETE project:  %run run_all.py   (in a Colab cell)."""
import shutil, json
import pandas as pd, matplotlib.pyplot as plt
from config import OUT
from cnn_module import get_video, run_cnn, show_video
from integration import build_system, smart_traffic_control
from rf_module import GMIN, GMAX

# --- Module 1: CNN on the video -------------------------------------------------
VIDEO_PATH = get_video("traffic_video.mp4")
cnn_out = run_cnn(VIDEO_PATH)
print(json.dumps(cnn_out, indent=2))
assert cnn_out["unique_vehicles"] > 0, "YOLO found no vehicles - check the video / lower CONFIG['CONF']"
try: show_video(cnn_out["annotated_video"])
except Exception: print("Open", cnn_out["annotated_video"], "from the Files panel")

# --- Modules 2 + 3: data, LSTM, Random Forest -----------------------------------
build_system()

# --- Integration scenarios -------------------------------------------------------
scenarios = [("1 rush hour", VIDEO_PATH, 1, 18),
             ("2 night / busy clip", VIDEO_PATH, 3, 3),
             ("3 no video (fallback)", None, 2, 8),
             ("4 bad path (fallback)", "missing.mp4", 4, 12)]
results = []
for name, vp, j, h in scenarios:
    print(f"\n##### Scenario {name}")
    r = smart_traffic_control(vp, j, h); r["scenario"] = name; results.append(r)

res_df = pd.DataFrame([{"scenario": r["scenario"], "junction": r["junction"], "hour": r["hour"],
        "cnn_current_in_view": r["cnn_current_vehicles_in_view"], "current_hourly_est": r["current_vehicles_hourly_est"],
        "predicted_vehicles": r["predicted_vehicles"], "recommended_green_time": r["recommended_green_time"],
        "current_source": r["current_source"].split(" |")[0]} for r in results])
print(res_df.to_string(index=False)); res_df.to_csv(OUT / "integration_results.csv", index=False)
assert res_df.recommended_green_time.between(GMIN, GMAX).all(), "green time outside limits"
assert res_df.recommended_green_time.nunique() > 1, "all scenarios identical - check the pipeline"
res_df.set_index("scenario")[["current_hourly_est", "predicted_vehicles", "recommended_green_time"]].plot.bar(figsize=(10, 4), rot=15)
plt.title("Current vs predicted vs recommended green time (s)"); plt.tight_layout()
plt.savefig(OUT / "integration_scenarios.png", dpi=120); plt.show()

shutil.make_archive("traffic_outputs", "zip", OUT)
print("Outputs:", sorted(p.name for p in OUT.iterdir()))
try:
    from google.colab import files; files.download("traffic_outputs.zip")
except Exception: pass
