"""
Linear probe: mel vs. linear spectrogram frontends (baseband, 44.1 kHz).

Pipeline
  1. Pick a subset of species from headers.csv (made by the audit notebook).
  2. For every recording: load audio -> mono -> resample to 44.1 kHz ->
     take the loudest CLIP_SECONDS window.
  3. Turn that one clip into BOTH a mel and a linear spectrogram
     (same clip for both, so the frontend is the only difference).
  4. Pass each spectrogram image through a FROZEN ImageNet EfficientNetV2-S
     and keep the 1280-d embedding. Embeddings are cached to disk.
  5. Train classifier heads on the Train embeddings, score on Validation:
       - logistic regression (deterministic)
       - small MLP (repeated over several seeds)
  6. Save results CSV + bar chart.

Run:  python scripts/probe.py --headers results/audit/headers.csv --out results/probe
Re-running skips step 2-4 if the embedding cache exists (use --recompute to redo).
"""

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

# ----------------------------------------------------------------------------
# Settings (change these, not the code below)
# ----------------------------------------------------------------------------
TARGET_SR = 44_100      # baseband: everything resampled to 44.1 kHz
CLIP_SECONDS = 5.0      # length of the clip fed to the model
N_FFT = 2048            # 1025 linear frequency bins; enough for 128 mel bands
HOP = 512               # ~11.6 ms per frame -> ~431 frames for 5 s
N_MELS = 128
TOP_DB = 80.0           # dynamic range kept in the dB image
IMG_SIZE = 384          # EfficientNetV2-S native resolution

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ----------------------------------------------------------------------------
# 1. Subset selection
# ----------------------------------------------------------------------------
def select_subset(headers, n_species, max_train_per_species, min_val, seed):
    """Choose n_species at random among species with at least min_val
    Validation recordings, then cap Train recordings per species."""
    df = headers[headers["error"].isna()].copy()
    df = df[df["subset"].isin(["Train", "Validation"])]

    val_counts = df[df["subset"] == "Validation"]["species_name"].value_counts()
    eligible = val_counts[val_counts >= min_val].index.to_numpy()
    rng = np.random.default_rng(seed)
    if n_species <= 0 or n_species >= len(eligible):
        chosen = np.sort(eligible)          # use every eligible species
    else:
        chosen = rng.choice(np.sort(eligible), size=n_species, replace=False)
    df = df[df["species_name"].isin(chosen)]

    # Cap train size per species so the run stays fast (validation untouched)
    # (shuffle, then keep the first N rows of each species)
    train = (df[df["subset"] == "Train"]
             .sample(frac=1, random_state=seed)
             .groupby("species_name")
             .head(max_train_per_species))
    val = df[df["subset"] == "Validation"]
    return pd.concat([train, val]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Audio -> clip
# ----------------------------------------------------------------------------
def load_clip(path):
    """Load a file, mix to mono, resample to TARGET_SR, return the loudest
    CLIP_SECONDS window as a 1-D float tensor (zero-padded if too short)."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(audio.mean(axis=1))                 # mono
    if sr != TARGET_SR:
        x = torchaudio.functional.resample(x, sr, TARGET_SR)  # low-pass + resample

    n = int(CLIP_SECONDS * TARGET_SR)
    if len(x) <= n:
        return F.pad(x, (0, n - len(x)))

    # Loudest window: RMS over 0.25 s steps, pick the start with most energy
    step = TARGET_SR // 4
    starts = np.arange(0, len(x) - n + 1, step)
    energy = torch.stack([(x[s:s + n] ** 2).mean() for s in starts])
    s = int(starts[int(energy.argmax())])
    return x[s:s + n]


# ----------------------------------------------------------------------------
# 3. Clip -> spectrogram images
# ----------------------------------------------------------------------------
LINEAR = torchaudio.transforms.Spectrogram(n_fft=N_FFT, hop_length=HOP, power=2.0)
MEL = torchaudio.transforms.MelSpectrogram(sample_rate=TARGET_SR, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS, power=2.0)


def to_image(power_spec):
    """Power spectrogram (freq, time) -> normalized 3x384x384 tensor."""
    db = 10 * torch.log10(power_spec + 1e-10)
    db = torch.clamp(db, min=db.max() - TOP_DB)               # keep TOP_DB of range
    img = (db - db.min()) / (db.max() - db.min() + 1e-8)      # scale to [0, 1]
    img = img.flip(0)                                         # low freqs at bottom
    img = F.interpolate(img[None, None], size=(IMG_SIZE, IMG_SIZE),
                        mode="bilinear", align_corners=False)[0]
    img = img.repeat(3, 1, 1)                                 # grey -> 3 channels
    return (img - IMAGENET_MEAN) / IMAGENET_STD


class ClipDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            clip = load_clip(self.paths[i])
            return to_image(MEL(clip)), to_image(LINEAR(clip)), True
        except Exception as e:  # one bad file shouldn't kill the run
            print(f"  ! failed {self.paths[i]}: {e}", flush=True)
            blank = torch.zeros(3, IMG_SIZE, IMG_SIZE)
            return blank, blank, False


# ----------------------------------------------------------------------------
# 4. Frozen encoder -> embeddings
# ----------------------------------------------------------------------------
def build_encoder(pretrained=True):
    from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
    weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
    model = efficientnet_v2_s(weights=weights)
    model.classifier = torch.nn.Identity()   # keep the 1280-d pooled features
    return model.eval()


@torch.no_grad()
def extract_embeddings(paths, batch_size, num_workers, pretrained=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    model = build_encoder(pretrained).to(device)

    loader = DataLoader(ClipDataset(paths), batch_size=batch_size,
                        num_workers=num_workers, shuffle=False)
    mel_out, lin_out, ok_out = [], [], []
    t0 = time.time()
    for b, (mel, lin, ok) in enumerate(loader):
        mel_out.append(model(mel.to(device)).cpu())
        lin_out.append(model(lin.to(device)).cpu())
        ok_out.append(ok)
        done = min((b + 1) * batch_size, len(paths))
        print(f"  {done}/{len(paths)} clips  ({time.time() - t0:.0f}s)", flush=True)
    return (torch.cat(mel_out).numpy(), torch.cat(lin_out).numpy(),
            torch.cat(ok_out).numpy())


# ----------------------------------------------------------------------------
# 5. Classifier heads
# ----------------------------------------------------------------------------
def evaluate_heads(X, y, is_train, frontend, mlp_seeds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr, Xva, yva = X[is_train], y[is_train], X[~is_train], y[~is_train]
    rows = []

    def score(head, seed, clf):
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xva)
        rows.append({"frontend": frontend, "head": head, "seed": seed,
                     "macro_f1": f1_score(yva, pred, average="macro"),
                     "accuracy": accuracy_score(yva, pred)})
        print(f"  {frontend:6s} {head:6s} seed={seed}  "
              f"macro-F1={rows[-1]['macro_f1']:.3f}  acc={rows[-1]['accuracy']:.3f}",
              flush=True)

    score("logreg", 0, make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)))
    for seed in mlp_seeds:
        score("mlp", seed, make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3,
                          early_stopping=True, validation_fraction=0.15,
                          max_iter=500, random_state=seed)))
    return rows


# ----------------------------------------------------------------------------
# 6. Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--headers", required=True, help="results/audit/headers.csv")
    p.add_argument("--out", required=True, help="output folder, e.g. results/probe")
    p.add_argument("--n-species", type=int, default=25)
    p.add_argument("--max-train-per-species", type=int, default=40)
    p.add_argument("--min-val", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="species-selection seed")
    p.add_argument("--mlp-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="debug: only N files")
    p.add_argument("--recompute", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="testing only")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "embeddings.npz"

    headers = pd.read_csv(args.headers)
    subset = select_subset(headers, args.n_species, args.max_train_per_species,
                           args.min_val, args.seed)
    if args.limit:
        subset = subset.sample(min(args.limit, len(subset)), random_state=0)
    subset.to_csv(out / "subset.csv", index=False)
    print(f"{len(subset)} recordings, {subset['species_name'].nunique()} species "
          f"({(subset['subset'] == 'Train').sum()} train / "
          f"{(subset['subset'] == 'Validation').sum()} val)", flush=True)

    if cache.exists() and not args.recompute:
        print(f"Loading cached embeddings from {cache}", flush=True)
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) != subset["path"].astype(str).tolist():
            raise ValueError("Cached embeddings are for a different subset. "
                             "Use another --out folder or pass --recompute.")
        mel, lin, ok = z["mel"], z["lin"], z["ok"]
    else:
        mel, lin, ok = extract_embeddings(subset["path"], args.batch_size,
                                          args.num_workers, not args.no_pretrained)
        np.savez(cache, mel=mel, lin=lin, ok=ok,
                 paths=np.array(subset["path"].astype(str).tolist()))

    keep = ok.astype(bool)
    print(f"{(~keep).sum()} files failed to load and are dropped", flush=True)
    y = subset["species_name"].to_numpy()[keep]
    is_train = (subset["subset"] == "Train").to_numpy()[keep]

    rows = []
    for name, X in [("mel", mel[keep]), ("linear", lin[keep])]:
        rows += evaluate_heads(X, y, is_train, name, args.mlp_seeds)
    results = pd.DataFrame(rows)
    results["n_species"] = len(np.unique(y))
    results["species_seed"] = args.seed
    results["n_train"] = int(is_train.sum())
    results["n_val"] = int((~is_train).sum())
    results.to_csv(out / "results.csv", index=False)

    summary = (results.groupby(["head", "frontend"])[["macro_f1", "accuracy"]]
               .agg(["mean", "std"]).round(3))
    summary.to_csv(out / "summary.csv")
    print("\n", summary, flush=True)
    print(f"\nChance level (1/{len(np.unique(y))} species): {1/len(np.unique(y)):.3f}")


if __name__ == "__main__":
    main()
