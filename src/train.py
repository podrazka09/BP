from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model_subor = ROOT / "yolo26n.pt"
    if not model_subor.is_file():
        raise FileNotFoundError(f"Model neexistuje: {model_subor}")

    model = YOLO(str(model_subor))
    model.train(
        data=str(ROOT / "data/out.yaml"),
        epochs=10,
        imgsz=320,
        batch=4,
        fraction=1.0,
        device=0,
        workers=0,
        seed=42,
        patience=10,
        project=str(ROOT / "runs/detect"),
        name="yolo26n_full_10ep_320",
    )
    print("najlepsi model:", model.trainer.best)


if __name__ == "__main__":
    main()
