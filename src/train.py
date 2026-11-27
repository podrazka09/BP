from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model_subor = ROOT / "yolo26s.pt"

    model = YOLO(str(model_subor))
    model.train(
        data=str(ROOT / "data/out.yaml"),
        epochs=100,
        imgsz=960,
        batch=0.7,
        fraction=1.0,
        device=0,
        workers=2,
        cache=False,
        seed=42,
        patience=10,
        project=str(ROOT / "runs/detect"),
        name="yolo26s_full_100ep_960",
    )
    print("najlepsi model:", model.trainer.best)


if __name__ == "__main__":
    main()
