from pathlib import Path
import json
import shutil
import hashlib

seen = {}

for cast in ("train", "valid", "test"):
    vstup = Path("data/raw") / cast
    data = json.loads((vstup / "_annotations.coco.json").read_text())

    file = Path("data/out/labels") / cast
    obrazky = Path("data/out/images") / cast
    file.mkdir(parents=True, exist_ok=True)
    obrazky.mkdir(parents=True, exist_ok=True)

    for fotka in data["images"]:
        zdroj = vstup / fotka["file_name"]
        podpis = hashlib.sha256(zdroj.read_bytes()).hexdigest()
        if podpis in seen and seen[podpis] != cast:
            continue
        seen[podpis] = cast

        riadky = []
        for oznacenie in data["annotations"]:
            if oznacenie["image_id"] == fotka["id"]:
                x, y, sirka, vyska = oznacenie["bbox"]

                pravy_okraj = min(x + sirka, fotka["width"])
                spodny_okraj = min(y + vyska, fotka["height"])
                x = max(0, x)
                y = max(0, y)
                sirka = pravy_okraj - x
                vyska = spodny_okraj - y
                if sirka <= 0 or vyska <= 0:
                    continue

                stred_x = (x + sirka / 2) / fotka["width"]
                stred_y = (y + vyska / 2) / fotka["height"]
                sirka_yolo = sirka / fotka["width"]
                vyska_yolo = vyska / fotka["height"]

                trieda = oznacenie["category_id"]
                riadok = f"{trieda} {stred_x} {stred_y} {sirka_yolo} {vyska_yolo}"
                riadky.append(riadok)

        shutil.copy2(zdroj, obrazky / fotka["file_name"])
        name = Path(fotka["file_name"]).with_suffix(".txt").name
        out_subor = file / name
        out_subor.write_text("\n".join(riadky))

    print(f"Hotovo: {cast}", flush=True)
