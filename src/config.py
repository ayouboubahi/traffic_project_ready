"""Shared configuration. Edit values here (green-time limits, LSTM size, calibration constants...)."""
import random
from pathlib import Path
import numpy as np

SEED = 42
random.seed(SEED); np.random.seed(SEED)
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

CONFIG = dict(
    # LSTM
    WINDOW=24,            # hours of history fed to the LSTM
    TRAIN_FRAC=0.8,       # chronological split per junction
    LSTM_HIDDEN=32, LSTM_LAYERS=1, LSTM_EPOCHS=15, LSTM_BATCH=256, LSTM_LR=1e-3,
    # Random Forest
    RF_TRAIN_FRAC=0.7,    # chronological split inside the LSTM test period
    GREEN_MIN=15, GREEN_MAX=90,          # safety limits in seconds (configurable)
    # CNN
    CONF=0.30, COUNT_LINE_FRAC=0.60, MAX_VIDEO_SECONDS=30,
    # video -> hourly calibration
    LANES_IN_VIEW=2, SAT_FLOW_PER_LANE=1800, MIN_CROSSINGS=3,
)
