"""Rider feature encoding shared by all baselines.

Ranker input = 7 soft-preference features only. Gate features (region, days,
distance, trip type) act in the filter stage; age/sex are excluded entirely.
"""
import numpy as np


def encode_riders(riders, cfg):
    """Encode riders as (n, 14): bike one-hot(5) + style one-hot(4) + 5 scaled numerics."""
    feats = cfg["features"]
    bike = np.eye(len(feats["bike_type"]["categories"]))[riders["bike"]]    # (n, 5)
    style = np.eye(len(feats["riding_style"]["categories"]))[riders["style"]]  # (n, 4)
    pace = (riders["pace"] - feats["pace"]["min"]) / (
        feats["pace"]["max"] - feats["pace"]["min"])
    miles = (riders["miles"] - feats["miles_per_day"]["min"]) / (
        feats["miles_per_day"]["max"] - feats["miles_per_day"]["min"])
    stops = (riders["stops"] - feats["stop_frequency"]["min"]) / (
        feats["stop_frequency"]["max"] - feats["stop_frequency"]["min"])
    exp = riders["experience"] / feats["experience"]["max_years"]
    weather = (riders["weather"] - feats["weather_tolerance"]["min"]) / (
        feats["weather_tolerance"]["max"] - feats["weather_tolerance"]["min"])
    numeric = np.stack([pace, miles, stops, exp, weather], axis=1)          # (n, 5)
    return np.concatenate([bike, style, numeric], axis=1)                   # (n, 14)


def standardize(encoded, train_idx):
    """Standardize with train-rider statistics only (no dev/test leakage)."""
    mu = encoded[train_idx].mean(axis=0)   # (14,)
    sd = encoded[train_idx].std(axis=0)    # (14,)
    sd = np.maximum(sd, 1e-8)              # guard constant columns
    return (encoded - mu) / sd
