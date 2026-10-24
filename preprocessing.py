import pandas as pd
import numpy as np
from scipy.signal import savgol_filter

def smooth_data(data, window_length=12, polyorder=2):
    """Smooth the data using Savitzky-Golay filter."""
    if len(data) < window_length:
        raise ValueError("Data length must be greater than window length.")
    return savgol_filter(data, window_length=window_length, polyorder=polyorder)