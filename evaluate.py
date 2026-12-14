"""Score the trained detector on the official Fishnet TEST split.

Validation picks the best epoch, so test is the fairer final number. Results are also split by
whether the camera appears in the training subset, because a new vessel means a new camera view.

Example:
    python evaluate.py --weights <best.pt> --data data/fishnet/data.yaml --csv labels.csv
Outputs: results/test.md, results/test_per_class.md, results/test_confusion.png, results/test_pr_curve.png
"""
import argparse, csv, glob, os, shutil
import pandas as pd
import yaml
from ultralytics import YOLO, settings
settings.update({"sync": False})  # no usage analytics

if __name__ == "__main__":  # needed on Windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    cfg = yaml.safe_load(open(a.data)); root = cfg["path"]
    cam = {r["img_id"]: r["cam_id"] for r in csv.DictReader(open(a.csv, newline="", encoding="utf-8"))}
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    seen = {cam[stem(p)] for p in glob.glob(f"{root}/images/train/*.jpg")}
    test = sorted(os.path.abspath(p) for p in glob.glob(f"{root}/images/test/*.jpg"))
    groups = {"All test images": test,
              "Cameras seen in training": [p for p in test if cam[stem(p)] in seen],
              "Cameras never seen": [p for p in test if cam[stem(p)] not in seen]}

    model, rows = YOLO(a.weights), []
    for n, (name, files) in enumerate(groups.items()):
        lst, yml = f"{root}/test_{n}.txt", f"{root}/test_{n}.yaml"
        open(lst, "w").write("\n".join(files) + "\n")
        yaml.safe_dump({**cfg, "val": lst}, open(yml, "w"), sort_keys=False)
        r = model.val(data=yml, imgsz=a.imgsz, device=a.device, batch=8, workers=0, plots=n == 0, verbose=False)
        ap95 = {r.names[c]: r.box.maps[c] for c in r.names if r.nt_per_class[c]}
        fish = [v for k, v in ap95.items() if k != "Human"]
        rows.append({"Test images": name, "Images": len(files), "Cameras": len({cam[stem(p)] for p in files}),
                     "Precision": r.box.mp, "Recall": r.box.mr, "mAP50": r.box.map50, "mAP50-95": r.box.map,
                     "Human mAP50-95": ap95.get("Human"), "Fish classes mAP50-95": sum(fish) / len(fish)})
        if n == 0:
            per = pd.DataFrame([{"Class": r.names[c], "Test boxes": int(r.nt_per_class[c]), "Precision": r.box.p[k],
                                 "Recall": r.box.r[k], "AP50": r.box.ap50[k], "AP50-95": r.box.ap[k]}
                                for k, c in enumerate(r.box.ap_class_index)]).round(3)
            shutil.copy(glob.glob(f"{r.save_dir}/confusion_matrix_normalized.png")[0], "results/test_confusion.png")
            shutil.copy(glob.glob(f"{r.save_dir}/*PR_curve.png")[0], "results/test_pr_curve.png")
    df = pd.DataFrame(rows).round(3)
    open("results/test.md", "w").write(df.to_markdown(index=False))
    open("results/test_per_class.md", "w").write(per.to_markdown(index=False))
    print(df.to_string(index=False)); print(); print(per.to_string(index=False))
