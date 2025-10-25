import os
import sys
from pathlib import Path

from ultralytics import YOLO
import torch


def main():
    # Configurable paths
    data_dir = os.environ.get("FER2013_DIR", r"E:/JC/CLASS/AIwork/FER-2013")
    project = os.environ.get("ULY_PROJECT", r"runs/classify")
    name = os.environ.get("ULY_RUN_NAME", r"fer2013_plus_optimized")

    # Training hyperparameters
    epochs = int(os.environ.get("EPOCHS", "60"))
    imgsz = int(os.environ.get("IMGSZ", "96"))
    batch = int(os.environ.get("BATCH", "128"))
    workers = int(os.environ.get("WORKERS", "8"))
    lr0 = float(os.environ.get("LR0", "0.0015"))
    weight_decay = float(os.environ.get("WD", "0.01"))
    patience = int(os.environ.get("PATIENCE", "8"))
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

    model = YOLO("yolov8n-cls.pt")

    print("[info] Starting training...",
          f"data={data_dir}",
          f"epochs={epochs}",
          f"imgsz={imgsz}",
          f"batch={batch}",
          f"workers={workers}",
          f"device={device}",
          f"optimizer={optimizer}",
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
        amp=(device != "cpu"),
        project=project,
        name=name,
    )

    print("[done] Training finished.")
    print(results)


if __name__ == "__main__":
    sys.exit(main())