# AI-Based Image Super-Resolution System

Work in progress.

## Setup (Windows, PowerShell)

```powershell
py -3.12 -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Check the data pipeline

Put 3-5 images (at least 200x200 px) in `data/sample`, then:

```powershell
python -m src.datasets.visualize --dir data/sample --scale 2 --patch 96
```

Open `results/patch_check.png`.
