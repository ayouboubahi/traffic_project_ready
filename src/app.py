
"""
Smart Traffic Management System
Windows / VS Code / Gradio 6
CNN + LSTM + Random Forest
"""

from pathlib import Path
import os
import traceback

import gradio as gr

from config import OUT
from data_prep import find_traffic_csv
from integration import build_system, smart_traffic_control


# ==========================================
# GLOBAL SETTINGS
# ==========================================

SYSTEM_READY = False
CSV_KEY = None


# ==========================================
# FILE HANDLING
# ==========================================

def get_file_path(value):

    if value is None:
        return None

    if isinstance(value, dict):
        value = value.get("path") or value.get("name")

    if isinstance(value, str):
        return value

    return str(value)


# ==========================================
# LOAD MODELS
# ==========================================

def load_system(csv_path):

    global SYSTEM_READY, CSV_KEY

    key = str(Path(csv_path).resolve())

    if not SYSTEM_READY or CSV_KEY != key:

        build_system(
            csv_path=csv_path,
            force_retrain=False
        )

        SYSTEM_READY = True
        CSV_KEY = key


# ==========================================
# MAIN ANALYSIS
# ==========================================

def analyze_traffic(csv_file, video_file, junction, hour):

    try:

        # 1. CSV
        csv_path = get_file_path(csv_file)

        if not csv_path:
            csv_path = str(find_traffic_csv())

        if not Path(csv_path).is_file():
            raise FileNotFoundError(
                f"CSV file not found: {csv_path}"
            )

        # 2. VIDEO
        video_path = get_file_path(video_file)

        if video_path and not Path(video_path).is_file():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        # 3. LOAD SYSTEM
        load_system(csv_path)

        # 4. RUN PIPELINE
        result = smart_traffic_control(
            video_path=video_path,
            junction=int(junction),
            hour=int(hour),
            verbose=False
        )

        # ==================================
        # EXTRACT RESULTS
        # ==================================

        cnn_count = result.get(
            "cnn_current_vehicles_in_view"
        )

        unique = result.get(
            "cnn_unique_vehicles"
        )

        crossings = result.get(
            "cnn_line_crossings"
        )

        current = result.get(
            "current_vehicles_hourly_est"
        )

        predicted = result.get(
            "predicted_vehicles"
        )

        green = result.get(
            "recommended_green_time"
        )

        # ==================================
        # PHASE 1
        # ==================================

        phase1 = f"""
### Phase 1 — CNN / YOLOv8

| Metric | Result |
|---|---:|
| Vehicles detected | {cnn_count} |
| Unique tracked vehicles | {unique} |
| Line crossings | {crossings} |
| Current traffic estimate | {current} vehicles/hour |
| Data source | {result.get("current_source", "N/A")} |
"""

        # ==================================
        # PHASE 2
        # ==================================

        phase2 = f"""
### Phase 2 — LSTM Prediction

**Predicted traffic for next hour:**

# {predicted} vehicles/hour
"""

        # ==================================
        # PHASE 3
        # ==================================

        phase3 = f"""
### Phase 3 — Random Forest

**Recommended green-light duration:**

# {green} seconds

Safety range: 15–90 seconds.
"""

        # ==================================
        # GENERAL SUMMARY
        # ==================================

        summary = f"""
# Traffic Analysis Completed

**Junction:** {result.get("junction", junction)}

**Reference hour:** {int(hour):02d}:00

**Reference timestamp:** {result.get("reference_time", "N/A")}

---

{phase1}

---

{phase2}

---

{phase3}

---

### Pipeline

CNN Vehicle Detection → LSTM Prediction → Random Forest Decision
"""

        notes = result.get("notes") or []

        if notes:
            summary += "\n### Notes\n"
            summary += "\n".join(f"- {note}" for note in notes)

        # ==================================
        # JSON DETAILS
        # ==================================

        details = {
            "phase_1_CNN": {
                "vehicles_in_view": cnn_count,
                "unique_tracked_vehicles": unique,
                "line_crossings": crossings,
                "class_counts": result.get(
                    "cnn_class_counts"
                ),
                "current_hourly_estimate": current
            },

            "phase_2_LSTM": {
                "predicted_vehicles_next_hour": predicted
            },

            "phase_3_Random_Forest": {
                "recommended_green_seconds": green,
                "features": result.get("rf_features")
            },

            "notes": notes
        }

        # ==================================
        # ANNOTATED VIDEO
        # ==================================

        annotated = None

        if video_path:

            stem = Path(video_path).stem

            candidates = [
                OUT / f"{stem}_detected.mp4",
                OUT / f"{stem}_raw.mp4"
            ]

            for candidate in candidates:

                if candidate.is_file():
                    annotated = str(candidate.resolve())
                    break

        return summary, details, annotated

    except Exception as error:

        traceback.print_exc()

        error_message = f"""
# Analysis Failed

**Error:** `{type(error).__name__}`

```text
{str(error)}
```

Please check the terminal for the complete traceback.
"""

        return error_message, {
            "status": "error",
            "error_type": type(error).__name__,
            "error_message": str(error)
        }, None


# ==========================================
# INTERFACE DESIGN
# ==========================================

with gr.Blocks(
    title="Smart Traffic Management System"
) as demo:

    gr.Markdown("""
    # 🚦 SMART TRAFFIC MANAGEMENT

    ### Intelligent Urban Traffic Control System

    **CNN / YOLOv8 · LSTM · Random Forest**

    Upload your dataset and traffic video to analyze
    vehicle movement, predict traffic and optimize
    traffic-light duration.
    """)

    with gr.Row():

        # LEFT COLUMN
        with gr.Column(scale=1):

            gr.Markdown("## ⚙️ Input Configuration")

            csv_input = gr.File(
                label="Traffic Dataset (CSV)",
                file_types=[".csv"],
                type="filepath"
            )

            video_input = gr.Video(
                label="Traffic Camera Video",
                sources=["upload"]
            )

            junction_input = gr.Dropdown(
                choices=[1, 2, 3, 4],
                value=1,
                label="Select Junction"
            )

            hour_input = gr.Slider(
                minimum=0,
                maximum=23,
                step=1,
                value=18,
                label="Reference Hour"
            )

            run_button = gr.Button(
                "🚀 RUN TRAFFIC ANALYSIS",
                variant="primary"
            )

           

        # RIGHT COLUMN
        with gr.Column(scale=2):

            gr.Markdown("## 📊 Analysis Results")

            result_output = gr.Markdown(
                "Waiting for analysis..."
            )

    with gr.Accordion(
        "Detailed Model Outputs",
        open=False
    ):

        details_output = gr.JSON(
            label="CNN / LSTM / Random Forest Details"
        )

    gr.Markdown("## 🎥 Vehicle Detection Output")

    video_output = gr.Video(
        label="Processed Traffic Video"
    )

    run_button.click(
        fn=analyze_traffic,
        inputs=[
            csv_input,
            video_input,
            junction_input,
            hour_input
        ],
        outputs=[
            result_output,
            details_output,
            video_output
        ]
    )

    gr.Markdown("""
    ---

    **Smart Traffic Management System**

    University Project | Intelligent Transportation

    CNN → LSTM → Random Forest
    """)


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft()
    )
