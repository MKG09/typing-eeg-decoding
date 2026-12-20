"""Shared constants and feature extraction for the typing-EEG decoding analyses.

Reproduces the settings used in the paper. Every value here was fixed in advance
and not tuned.
"""
from __future__ import annotations

import numpy as np

# --- dataset -----------------------------------------------------------------
REPO_ID = "bcbl190626/SpanishBCBL"          # Hugging Face, CC BY-NC 4.0
PIDS = ["001", "002", "003", "006", "007", "011", "012", "013", "014", "022"]
# Participant 008 is excluded: its header names one session but points at another
# session's data. Participants 001 and 013 each have two recording IDs; the one
# covering both task files is used (10754 and 4359 respectively).

# --- preprocessing -----------------------------------------------------------
SFREQ = 250                 # after downsampling from 1000 Hz
BAND = (0.5, 40.0)          # band-pass, Hz
NOTCH = 50.0                # mains, Hz
REJECT_UV = 150e-6          # peak-to-peak epoch rejection
EPOCH = (-0.300, 0.500)     # seconds relative to the keystroke
ICA_N_COMPONENTS = 20
ICA_FIT_HIGHPASS = 1.0      # ICA is fitted on a 1 Hz high-passed copy
SENTENCE_GAP_S = 1.5        # a pause longer than this starts a new sentence

# --- labels ------------------------------------------------------------------
N_CLASSES = 15              # the 15 most frequent letters, chosen once
# Typing-hand labels are INFERRED from key position under standard touch-typing
# fingering. The dataset does not record which hand struck each key.
LEFT_HAND = set("QWERTASDFGZXCVB")
RIGHT_HAND = set("YUIOPHJKLNM")

# --- electrode sets ----------------------------------------------------------
MOTOR_20 = ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
            "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]

# Matched spatial contrast (revision). This montage has no PO9/PO10/P9/P10/Iz,
# so only 19 posterior electrodes exist; Cz is dropped from the motor set to
# equalise the count. Dropping a midline keeps both sets left-right symmetric.
MOTOR_19 = [c for c in MOTOR_20 if c != "Cz"]
POSTERIOR_19 = ["P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
                "PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2",
                "TP7", "TP8"]

# --- analysis windows (seconds relative to the keystroke) --------------------
LETTER_WINDOWS = {
    "A": (-0.200, 0.500),   # all 59 electrodes
    "C": (-0.300, 0.150),   # motor
    "D": (-0.150, 0.150),   # motor
    "E": (-0.150, 0.000),   # motor
    "F": (0.000, 0.150),    # motor
}
HAND_WINDOWS = [(-0.300, -0.150), (-0.200, -0.050), (-0.150, 0.000),
                (0.000, 0.150), (0.100, 0.250), (0.150, 0.350)]

# --- features ----------------------------------------------------------------
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

N_PERM = 1000               # label permutations for the chance level


def hand_of(letter: str) -> int:
    """0 = left hand, 1 = right hand, -1 = not a letter key."""
    c = str(letter).upper()
    if c in LEFT_HAND:
        return 0
    if c in RIGHT_HAND:
        return 1
    return -1


def features(X: np.ndarray, sfreq: float) -> np.ndarray:
    """Nine features per electrode: mean, SD, min, max, range, and delta,
    theta, alpha and beta band power.

    X: epochs x channels x times, in microvolts.
    Returns: epochs x (channels * 9), float32.
    """
    import mne

    td = np.concatenate(
        [X.mean(2), X.std(2), X.min(2), X.max(2), np.ptp(X, axis=2)], axis=1)
    psd, freqs = mne.time_frequency.psd_array_welch(
        X, sfreq, fmin=0.5, fmax=40, n_fft=256, n_per_seg=X.shape[2], verbose=False)
    for lo, hi in BANDS.values():
        if not ((freqs >= lo) & (freqs < hi)).any():
            raise ValueError(
                f"band {lo}-{hi} Hz has no frequency bins for a window of "
                f"{X.shape[2]} samples at {sfreq} Hz")
    fd = np.concatenate(
        [psd[:, :, (freqs >= lo) & (freqs < hi)].mean(2) for lo, hi in BANDS.values()],
        axis=1)
    out = np.concatenate([td, np.log10(fd + 1e-12)], axis=1).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("non-finite feature produced")
    return out


def permutation_chance(y_true, y_pred, labels, n_perm: int = N_PERM, seed: int = 0):
    """Chance level for macro-F1.

    The true labels are permuted and scored against the predictions the model
    actually produced, so the distribution reflects the class frequencies and
    the prediction behaviour of that specific model rather than 1/n_classes.
    """
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    scores = np.array([
        f1_score(rng.permutation(y_true), y_pred, labels=labels,
                 average="macro", zero_division=0)
        for _ in range(n_perm)])
    return scores.mean(), scores
