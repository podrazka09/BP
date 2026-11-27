from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "runs/detect/yolo26n_full_10ep_320-2/weights/best.pt"
TEST_IMAGES = ROOT / "data/out/images/test"
OUTPUT_DIR = ROOT / "results/predictions" / MODEL_PATH.parent.parent.name
CONFIDENCE = 0.25

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"model neexistuje: {MODEL_PATH}")
if not TEST_IMAGES.is_dir():
    raise FileNotFoundError(f"priecinok s obrazkami zle: {TEST_IMAGES}")

model = YOLO(str(MODEL_PATH))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
total_detections = Counter()
report_lines = []

for result in model.predict(
    source=str(TEST_IMAGES),
    imgsz=320,
    conf=CONFIDENCE,
    device=0,
    stream=True,
    verbose=False,
):
    image = result.orig_img.copy()
    image_counts = Counter()

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_name = result.names[class_id]

        image_counts[class_name] += 1
        total_detections[class_name] += 1

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{class_name}: {confidence:.2f}"
        position = (x1, y1 - 10)
        cv2.putText(image, text, position, cv2.FONT_HERSHEY_PLAIN,
                     1.2, (0, 255, 0), 2)

    output_path = OUTPUT_DIR / f"{Path(result.path).stem}_detected.jpg"
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"neulozil sa obraz: {output_path}")

    report_lines.append(f"obrazok: {Path(result.path).name}")
    report_lines.append(f"detekcie: {dict(image_counts)}")

report_lines.append("celkove detekcie:")
if not total_detections:
    report_lines.append("ziadne detekcie")
for name, count in total_detections.items():
    report_lines.append(f"{name}: {count}")

report_path = OUTPUT_DIR / "detekcie.txt"
report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
