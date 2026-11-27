from pathlib import Path

import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
model_subor = ROOT / "runs/detect/yolo26s_full_100ep_960/weights/best.pt"
sada = "val"
if not model_subor.is_file():
    raise FileNotFoundError(f"Model neexistuje: {model_subor}")
model = YOLO(str(model_subor))
vystup = ROOT / "results/vyhodnotenie" / model_subor.parent.parent.name / sada

metriky = model.val(
    data=str(ROOT / "data/out.yaml"),
    split=sada,
    imgsz=640,
    batch=4,
    device=0,
    workers=0,
    plots=True,
    project=str(vystup.parent),
    name=vystup.name,
    exist_ok=True,
)

nazvy = ["Precision", "Recall", "mAP50", "mAP50–95"]
hodnoty = [metriky.box.mp, metriky.box.mr, metriky.box.map50, metriky.box.map]
percenta = [hodnota * 100 for hodnota in hodnoty]
popisy = [
    "Koľko nájdených poškodení bolo správnych.",
    "Koľko skutočných poškodení model našiel.",
    "Kvalita rozpoznania a rámčekov pri IoU 0,50.",
    "Prísnejšie hodnotenie pri IoU 0,50 až 0,95.",
]

print("\nVyhodnotenie detekcie poškodení")
print("Model:", model_subor)
print(f"Sada: {sada}\n")
for nazov, hodnota, popis in zip(nazvy, hodnoty, popisy):
    print(f"{nazov}: {hodnota:.2%} — {popis}")

print("\nVysledky podla tried:")
for i, trieda in enumerate(metriky.box.ap_class_index):
    print(f"{metriky.names[int(trieda)]}: Precision {metriky.box.p[i]:.2%}, "
          f"Recall {metriky.box.r[i]:.2%}, mAP50 {metriky.box.ap50[i]:.2%}")

fig, ax = plt.subplots(figsize=(9, 6))
farby = ["blue", "green", "orange", "red"]
stlpce = ax.bar(nazvy, percenta, color=farby, width=0.6)
ax.bar_label(stlpce, labels=[f"{hodnota:.2f} %" for hodnota in percenta],
             padding=4)
ax.set_ylim(0, 100)
ax.set_ylabel("Hodnota (%)")
ax.set_title(f"Vyhodnotenie modelu\n{model_subor.parent.parent.name} – {sada}")
ax.set_axisbelow(True)
ax.grid(axis="y", color="lightgray", alpha=0.6)
vysvetlenie = "\n".join(f"{nazov}: {popis}" for nazov, popis in zip(nazvy, popisy))
fig.text(0.12, 0.04, vysvetlenie, fontsize=10, linespacing=1.5)
fig.tight_layout(rect=(0, 0.22, 1, 1))
fig.savefig(vystup / "metriky.png", dpi=160)
plt.close(fig)

print("Grafy uložené v:", vystup)
