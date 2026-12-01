#!/usr/bin/env python3
"""Fine-tuning de YOLO-World v2-s sobre MASATI-v2 (clase ship).

El modelo parte de yolov8s-worldv2.pt y se especializa en la clase `ship`
usando el split de 100 % del train. Al terminar exporta las predicciones de
validacion y test con conf=0.01 y ejecuta el evaluador comun para actualizar
metrics.json, modelos_test.csv y las figuras.

Uso:
    .venv/Scripts/python.exe guia-5/finetune/train_yoloworld.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

SEED = 42
IMGSZ = 512
EPOCHS = 50
PATIENCE = 10
BATCH = 8
CONF = 0.01
RUN_NAME = "yoloworld_ft"
FORCE_TRAIN = False


def encontrar_raiz() -> Path:
    p = Path(__file__).resolve()
    for q in [p.parent, *p.parents]:
        if (q / "requirements.txt").is_file() and (q / "guia-5").is_dir():
            return q
    raise RuntimeError("No se encontro la raiz del repo.")


ROOT = encontrar_raiz()
GUIA5 = ROOT / "guia-5"
BASE = GUIA5 / "parcial-2"
MASATI = GUIA5 / "MASATI-v2"
YOLO_DIR = BASE / "data" / "yolo"
SPLITS = BASE / "data" / "splits"
PREDS = BASE / "preds"
RESULTS = BASE / "results" / "finetune"
SUMMARY = BASE / "results" / "finetune_resumen.csv"
WEIGHTS = GUIA5 / "finetune" / "weights"
DATA_YAML = YOLO_DIR / "data_ft.yaml"
RUN_DIR = RESULTS / RUN_NAME

for d in (PREDS, RESULTS, WEIGHTS):
    d.mkdir(parents=True, exist_ok=True)


def leer_split(split: str) -> list[str]:
    return [
        linea.strip()
        for linea in (SPLITS / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        if linea.strip()
    ]


def escribir_data_yaml() -> None:
    """Config portable: sin `path` absoluto; Ultralytics usa el directorio del yaml."""
    cfg = {
        "train": "images/train",
        "val": "images/val",
        "names": {0: "ship"},
        "nc": 1,
    }
    DATA_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def resolver_pesos_base() -> Path:
    """Devuelve yolov8s-worldv2.pt dentro de finetune/weights, descargandolo si falta."""
    destino = WEIGHTS / "yolov8s-worldv2.pt"
    if destino.is_file():
        return destino
    # Ultralytics descarga al directorio de trabajo; se mueve a weights/.
    model = YOLO("yolov8s-worldv2.pt")
    origen = Path("yolov8s-worldv2.pt")
    if origen.is_file():
        shutil.move(str(origen), str(destino))
    del model
    if not destino.is_file():
        raise FileNotFoundError(f"No se pudo descargar el modelo base: {destino}")
    return destino


def exportar_preds(model: YOLO, rutas: list[str], out_csv: Path) -> int:
    filas: list[tuple[str, float, float, float, float, float]] = []
    resultados = model.predict(
        source=[str(MASATI / rel) for rel in rutas],
        imgsz=IMGSZ,
        conf=CONF,
        device=0,
        batch=16,
        verbose=False,
    )
    for r in resultados:
        nombre = Path(r.path).name
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), score in zip(xyxy, confs):
            if score >= CONF:
                filas.append(
                    (nombre, float(x1), float(y1), float(x2), float(y2), float(score))
                )
    pd.DataFrame(
        filas, columns=["image", "x1", "y1", "x2", "y2", "score"]
    ).to_csv(out_csv, index=False)
    return len(filas)


def medir_velocidad(model: YOLO, rutas: list[str]) -> float:
    calientes = [str(MASATI / rel) for rel in rutas[:16]]
    model.predict(calientes, imgsz=IMGSZ, conf=CONF, device=0, verbose=False)
    fuente = [str(MASATI / rel) for rel in rutas]
    t0 = time.perf_counter()
    model.predict(fuente, imgsz=IMGSZ, conf=CONF, device=0, batch=16, verbose=False)
    segundos = time.perf_counter() - t0
    return 1000.0 * segundos / len(rutas)


def guardar_resumen(ms_img: float, params: int, n_train: int) -> None:
    fila = {
        "key": RUN_NAME,
        "name": "YOLO-World v2-s fine-tuned (100 %)",
        "short": "YOLO-World FT",
        "family": "YOLO-World v2-s",
        "kind": "finetuned",
        "pct": 100,
        "n_train": n_train,
        "params": params,
        "ms_img": ms_img,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "prompt": "ship",
        "f1_val": 0.0,
        "threshold": 0.0,
    }
    ruta = SUMMARY
    if ruta.is_file():
        df = pd.read_csv(ruta)
        df = df[df["key"] != RUN_NAME]
        df = pd.concat([df, pd.DataFrame([fila])], ignore_index=True)
    else:
        df = pd.DataFrame([fila])
    df.to_csv(ruta, index=False)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible.")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Dataset:", MASATI)
    if not MASATI.is_dir():
        raise FileNotFoundError(f"No existe el dataset: {MASATI}")

    escribir_data_yaml()
    n_train = len(leer_split("train"))
    val = leer_split("val")
    test = leer_split("test")
    print(f"Train: {n_train} | Val: {len(val)} | Test: {len(test)}")

    best = RUN_DIR / "weights" / "best.pt"
    if best.is_file() and not FORCE_TRAIN:
        print(f"Reutilizando {best}")
        model = YOLO(str(best))
    else:
        pesos = resolver_pesos_base()
        print(f"Modelo base: {pesos}")
        model = YOLO(str(pesos))
        t0 = time.perf_counter()
        model.train(
            data=str(DATA_YAML),
            epochs=EPOCHS,
            patience=PATIENCE,
            imgsz=IMGSZ,
            batch=BATCH,
            seed=SEED,
            flipud=0.5,
            fliplr=0.5,
            device=0,
            amp=True,
            workers=4,
            optimizer="auto",
            lr0=0.001,
            cos_lr=True,
            warmup_epochs=3,
            close_mosaic=10,
            project=str(RESULTS),
            name=RUN_NAME,
            exist_ok=True,
            plots=True,
            verbose=True,
        )
        print(f"Entrenamiento terminado en {time.perf_counter() - t0:.1f} s")
        results_csv = RUN_DIR / "results.csv"
        if results_csv.is_file():
            historial = pd.read_csv(results_csv)
            col = "metrics/mAP50-95(B)"
            if col in historial.columns:
                mejor_epoca = int(historial.loc[historial[col].idxmax(), "epoch"])
                print(
                    f"Mejor epoca: {mejor_epoca} | epocas ejecutadas: {len(historial)} "
                    f"(early stopping: patience={PATIENCE})"
                )
        if not best.is_file():
            raise FileNotFoundError(f"No se genero best.pt: {best}")
        model = YOLO(str(best))

    # El modelo fine-tuneado es cerrado: una sola clase, ship.
    try:
        model.set_classes(["ship"])
    except Exception as exc:
        print(f"Aviso: no se pudo llamar set_classes: {exc}")

    params = sum(
        p.numel()
        for n, p in model.model.named_parameters()
        if not n.startswith("clip_model")
    )
    n_val = exportar_preds(model, val, PREDS / f"{RUN_NAME}_val.csv")
    n_test = exportar_preds(model, test, PREDS / f"{RUN_NAME}_test.csv")
    ms_img = medir_velocidad(model, test)
    guardar_resumen(ms_img, params, n_train)
    print(f"Predicciones: val={n_val} cajas | test={n_test} cajas")
    print(f"Velocidad: {ms_img:.2f} ms/imagen | parametros: {params}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    evaluador = GUIA5 / "evaluar_parcial_2.py"
    print("Ejecutando evaluador comun...")
    subprocess.run([sys.executable, str(evaluador)], check=True)


if __name__ == "__main__":
    main()
