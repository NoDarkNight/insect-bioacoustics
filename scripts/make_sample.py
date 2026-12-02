import argparse, os, random, shutil, zipfile
import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)    # full dataset folder
p.add_argument("--out", required=True)     # where to write the sample
p.add_argument("--n-high", type=int, default=20)
p.add_argument("--n-low", type=int, default=20)
args = p.parse_args()

src = zipfile.ZipFile(os.path.join(args.data, "Validation.zip"))
names = [n for n in src.namelist() if not n.endswith("/")]
random.seed(0)
random.shuffle(names)

high, low = [], []
for n in names:
    if len(high) >= args.n_high and len(low) >= args.n_low:
        break
    with src.open(n) as f:
        sr = sf.info(f).samplerate
    if sr >= 96000 and len(high) < args.n_high:
        high.append(n)
    elif sr <= 48000 and len(low) < args.n_low:
        low.append(n)

os.makedirs(args.out, exist_ok=True)
with zipfile.ZipFile(os.path.join(args.out, "Validation.zip"), "w") as dst:
    for n in high + low:
        dst.writestr(n, src.read(n))

for f in ["InsectSet459_Train_Val_Test_Annotation.csv", "Train_Val_Test_README.txt"]:
    shutil.copy(os.path.join(args.data, f), args.out)
print(f"sample: {len(high)} high-SR + {len(low)} low-SR files -> {args.out}")
