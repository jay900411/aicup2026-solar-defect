# 套件清單（鎖版本）
- `remote-windows.txt`：5090（Windows 11、conda-forge Python 3.11.18、PyTorch 2.11.0+cu128）實際環境的 `pip freeze --all`（2026-11-06）。
  重建：`conda create --prefix <env> --override-channels -c conda-forge python=3.11 pip`，再
  `pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`，再 `pip install -r requirements/remote-windows.txt`。
- 官方 baseline 用另一個環境 `envs\py312`（其 requirements.txt），只用來產生對照預測，不在我們的模型流程中。
