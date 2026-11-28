---
title: Smart Traffic Management
sdk: gradio
app_file: app.py
python_version: "3.11"
---

# Smart Traffic Management — Kaggle / Colab

This project connects three modules:

1. **CNN:** YOLOv8n + ByteTrack detects and tracks vehicles in a short traffic video.
2. **RNN:** PyTorch LSTM predicts next-hour traffic from the hourly Traffic Prediction Dataset.
3. **Random Forest:** predicts a green-light duration from current and predicted traffic features.

`integration.py` connects CNN -> LSTM -> Random Forest. `app.py` provides a Gradio web interface.

## Kaggle setup

1. Create a Kaggle Notebook and attach the Traffic Prediction Dataset containing `DateTime`, `Junction`, `Vehicles`.
2. Enable GPU and Internet in Notebook Settings if available.
3. Upload and unzip this project archive in the notebook:

```python
!unzip -o traffic_project_kaggle.zip -d /kaggle/working/traffic_project
%cd /kaggle/working/traffic_project
!pip -q install ultralytics gradio opencv-python-headless scikit-learn pandas matplotlib kagglehub
```

4. Run the interface:

```python
!python app.py
```

Open the Gradio public URL printed in the output. Upload a short MP4 traffic video and, optionally, your traffic CSV. If the CSV input is left empty, the program searches `/kaggle/input` for a CSV with the required columns.

## Run without the interface

```python
from data_prep import prepare_data
from lstm_module import LSTMPredictor
from rf_module import GreenTimeRF
from integration import build_system, smart_traffic_control

system = build_system(csv_path='/kaggle/input/YOUR-DATASET/traffic.csv')
result = smart_traffic_control('/kaggle/input/YOUR-VIDEO/video.mp4', junction=1, hour=18)
print(result)
```

## Important scientific limitations

- The Kaggle traffic dataset is **hourly**. The LSTM forecasts the next hour, not 5 or 15 minutes.
- The traffic dataset does not contain real green-light durations. Random Forest is trained on simulated rule-based labels, not measured optimal timings.
- The CNN currently uses one horizontal counting line and produces an overall video traffic estimate. It does not yet calculate separate lane ROIs.
- `integration.py` calibrates the video count to the hourly dataset scale using configurable assumptions. Treat this as a proof-of-concept integration, not a validated real intersection controller.
- Green-time limits are set to 15–90 seconds to match the project specification. A real signal controller also needs yellow/all-red clearance intervals and conflict-safe phase sequencing.

## Files

- `cnn_module.py`: detection, ByteTrack, annotated video, frame/summary CSV.
- `data_prep.py`: hourly dataset preprocessing and sliding windows.
- `lstm_module.py`: LSTM training, evaluation, prediction.
- `rf_module.py`: simulated timing labels, Random Forest training and inference.
- `integration.py`: connection between the three phases.
- `app.py`: Gradio user interface.
- `config.py`: shared settings.

## Saved models (outputs/)

- `lstm_weights.pt`: LSTM weights (1 layer, hidden 32, 9 input features). Loaded automatically; if the architecture in `config.py` no longer matches, the LSTM is retrained.
- `random_forest_green.pkl`: Random Forest (green time). Loaded automatically by `build_system()`; it is retrained and re-saved only if the file is missing, uses other features, or `force_retrain=True`.
- YOLOv8n weights (`yolov8n.pt`) are downloaded automatically by ultralytics on first run.
- The traffic CSV (`DateTime, Junction, Vehicles`) is still required: it provides the history window, scalers and p95 per junction. Put it next to `app.py` as `traffic.csv` or upload it in the interface.

## Run locally / deploy

```bash
pip install -r requirements.txt
python app.py            # http://localhost:7860
```

Hugging Face Spaces: create a Gradio Space, upload all files (including `outputs/` and `traffic.csv`), and it starts from `app.py`.
