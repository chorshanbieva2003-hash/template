PHASE 8 - HOW TO RUN

1) One-time setup: a separate Python environment for PyTorch (keep scenic-env-37 for Scenic/CARLA)
   In Anaconda PowerShell:
     conda create -n vae-env python=3.11 -y
     conda activate vae-env
     pip install torch --index-url https://download.pytorch.org/whl/cpu
     pip install numpy matplotlib
   Check:  python -c "import torch, numpy, matplotlib; print(torch.__version__)"

2) Put step10_vae.py in  C:\Users\chors\Desktop\template\phase8
   (train.csv and val.csv are read from ..\phase7; test.csv is NOT used in this phase)

3) Train the plain VAE (checklist item 2), then the conditional VAE (item 3):
     cd C:\Users\chors\Desktop\template\phase8
     python .\step10_vae.py --mode vae  --data-dir ..\phase7 --out runs\vae
     python .\step10_vae.py --mode cvae --data-dir ..\phase7 --out runs\cvae
   Each run takes about 1-3 minutes on a CPU.

4) Send back for each run (runs\vae and runs\cvae):
     - the console output (copy-paste)
     - losses.csv, summary.json, curves.png, generation_check.csv, config.json
   The .pt checkpoint files stay on your computer.
