from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.train(
    data="data/out.yaml",
    epochs=1,
    imgsz=320,
    batch=4,
    fraction=0.05,
    device=0,
    workers=0,
    seed=42,
    name="baseline_gpu",
)

print("najlepsi model:", model.trainer.best)
