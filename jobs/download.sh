#!/bin/bash
#SBATCH --job-name insectset459-dl
#SBATCH --partition short
#SBATCH --nodes 1
#SBATCH --cpus-per-task 1
#SBATCH --mem=2g
#SBATCH --time 0-12:00:00
#SBATCH --output dl_%j.out

set -euo pipefail
cd /scratch/$USER/insectset459
BASE=https://zenodo.org/records/18554693/files

for f in InsectSet459_Train_Val_Test_Annotation.csv Train_Val_Test_README.txt \
         Validation.zip Train.zip Test.zip; do
  wget -c --tries=10 --waitretry=30 -O "$f" "$BASE/$f?download=1"
done

# Verify nothing was corrupted (checksums from the Zenodo page)
cat > md5.txt <<'EOF'
f3cb378e2c3b8ba5704f37ee0bb6d8a6  InsectSet459_Train_Val_Test_Annotation.csv
3b7fbbb4b2e764a5020f76b7ce1ba9ae  Train_Val_Test_README.txt
0027a6ae81bd5b06526339efcfa285d5  Validation.zip
46f535ca43559bcd87b45d6fab189c5f  Train.zip
e2037e90f51b35eb89bb9cea516c0a6d  Test.zip
EOF
md5sum -c md5.txt
