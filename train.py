"""Train a small YOLO detector on a YOLO-format dataset.

Example:
    python train.py --data data/fishnet/data.yaml --epochs 30
"""
import argparse
from ultralytics import YOLO, settings
settings.update({"sync": False})  # no usage analytics

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="path to data.yaml (YOLO format)")
ap.add_argument("--model", default="yolo26n.pt", help="small model suited to edge devices")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16, help="lower to 8 if your GPU runs out of memory")
ap.add_argument("--device", default="0", help="'0' for the first GPU, 'cpu' for CPU")
ap.add_argument("--workers", type=int, default=2, help="each worker needs 1-2 GB of RAM on Windows")
ap.add_argument("--name", default="fish", help="run folder name, so runs do not overwrite each other")
ap.add_argument("--resume", help="last.pt of an interrupted run; continues it with the same settings")

if __name__ == "__main__":  # needed on Windows, where dataloader workers re-import this file
    a = ap.parse_args()
    model = YOLO(a.resume or a.model)
    if a.resume:
        model.train(resume=True, workers=a.workers)
    else:
        model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
                    project="runs", name=a.name, exist_ok=True, patience=15, seed=0, deterministic=True)
    print(f"\nBest weights: {model.trainer.save_dir}/weights/best.pt")
