"""
Shared utility functions used across the pipeline simulation codebase.
"""
import numpy as np
import base64
import json
from datetime import datetime


# --- From geo_kc_calibration.py ---

def encode_logo_to_base64(logo_path):
    try:
        with open(logo_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{encoded}"
    except Exception:
        return None


def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


# --- From GUI.py ---

def normalize_composition(comp_dict):
    """
    Normalize gas composition to mole fractions that sum to 1.

    Parameters
    ----------
    comp_dict : dict
        Dictionary with component names as keys and mole fraction values as floats.

    Returns
    -------
    normalized : dict
        Dictionary of component names and normalized mole fractions (sum = 1.0).
    total_input : float
        Sum of input values before normalization.
    """
    # Compute total
    total_input = sum(comp_dict.values())
    
    if total_input == 0.0:
        raise ValueError("Cannot normalize composition with zero total")
    
    # Normalize to sum = 1.0
    normalized = {comp: (value / total_input) for comp, value in comp_dict.items() if value > 0}
    
    return normalized, total_input


class NumpyEncoder(json.JSONEncoder):
    """Special json encoder for numpy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, datetime):
            return obj.isoformat()
        return json.JSONEncoder.default(self, obj)
