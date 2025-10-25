import os
import sys
from pathlib import Path

from ultralytics import YOLO
import torch


def main():
    # Configurable paths
    data_dir = os.environ.get("FER2013_DIR", r"E:/JC/CLASS/AIwork/FER-2013")
    project = os.environ.get("ULY_PROJECT", r"runs/classify")
    name = os.environ.get("ULY_RUN_NAME", r"YOLOPRO")
    pretrained = os.environ.get("PRETRAINED", r"E:/JC/CLASS/AIwork/yolo11x-emo.pt")

    # Training hyperparameters (defaults tuned for FER-2013)
    epochs = int(os.environ.get("EPOCHS", "150"))
    imgsz = int(os.environ.get("IMGSZ", "224"))
    batch = int(os.environ.get("BATCH", "64"))
    workers = int(os.environ.get("WORKERS", "8"))
    lr0 = float(os.environ.get("LR0", "0.0015"))
    weight_decay = float(os.environ.get("WD", "0.01"))
    patience = int(os.environ.get("PATIENCE", "15"))
    optimizer = os.environ.get("OPTIMIZER", "AdamW")

    # Prefer GPU if supported, otherwise fallback to CPU
    device = "cpu"
    if torch.cuda.is_available():
        try:
            # Attempt a tiny CUDA op to catch unsupported architectures early
            x = torch.randn(1, device="cuda")
            device = 0  # use default GPU
            print("[info] CUDA available, using GPU device=0")
        except Exception as e:
            print(f"[warn] CUDA present but not usable, fallback to CPU: {e}")
            device = "cpu"
    else:
        print("[info] CUDA not available, using CPU")

    # Use YOLO11-x classification architecture, load your detection weights as pretrained if available
    model = YOLO(r"ultralytics/cfg/models/11/yolo11x-cls.yaml")

    # Verify pretrained path existence to avoid silent failures
    use_pretrained = None
    if isinstance(pretrained, str) and Path(pretrained).exists():
        use_pretrained = pretrained
        print(f"[info] Using local pretrained weights: {use_pretrained}")
    else:
        print(f"[warn] Pretrained weights not found at: {pretrained}. Training from scratch.")

    print("[info] Starting training...",
          f"data={data_dir}",
          f"epochs={epochs}",
          f"imgsz={imgsz}",
          f"batch={batch}",
          f"workers={workers}",
          f"device={device}",
          f"optimizer={optimizer}",
          f"name={name}",
          sep=" | ")

    results = model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        optimizer=optimizer,
        lr0=lr0,
        weight_decay=weight_decay,
        patience=patience,
        amp=False,
        project=project,
        name=name,
        pretrained=use_pretrained,
    )

    print("[done] Training finished.")
    print(results)


if __name__ == "__main__":
    sys.exit(main())