import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset

def load_clip(path, target_sr, target_length):
    """Load a file, mix to mono, resample to TARGET_SR, returns a 
    random 5s clip."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(audio.mean(axis=1))                 # mono
    if sr != target_sr:
        x = torchaudio.functional.resample(x, sr, target_sr)  # low-pass + resample

    n = int(target_length * target_sr)
    if len(x) <= n:
        return F.pad(x, (0, n - len(x)))

    start = np.random.randint(0, len(x) - n + 1)
    return x[start: start + n]


def cache_one(path, out_path, target_sr):
    if out_path.exists():
        return "skipped"
    try:
        

        
        return "ok"
    except Exception as e:
        return f"error: {e}"