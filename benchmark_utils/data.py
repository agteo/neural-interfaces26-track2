"""Minimal local loader helpers for offline experiment scripts."""
import numpy as np
import torch


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def chs_info_from_names(ch_names):
    """Build the MNE channel descriptors expected by the task metadata."""
    import mne

    return mne.create_info(list(ch_names), sfreq=1.0, ch_types="eeg")["chs"]
