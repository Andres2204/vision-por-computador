#!/usr/bin/env python3
"""Evaluador común del Parcial 2 (MASATI-v2).

Lee los splits, las cajas reales de los XML y las predicciones exportadas por
los cuadernos de YOLO, YOLO-World y Grounding DINO. Calcula:

* umbral de confianza por modelo elegido en validación (máximo F1 a IoU 0,5),
* precisión, recall y F1 en test a ese umbral,
* mAP50 y mAP50-95 en test (101 puntos, como COCO),
* IoU medio de los verdaderos positivos (calidad de localización) e IoU medio
  por caja real (incluye falsos negativos como IoU 0),
* AP50 para objetos pequeños y medianos,
* recall por categoría (ship, coast_ship, multi),
* matriz de confusión 2x2 por imagen,
* falsos positivos por imagen negativa y por tipo de fondo,
* IC 95 % de F1 por bootstrap de imágenes,
* figuras 1, 2, 4, 5, 6, 7, 8, 9 y 10 del informe.

Los resultados quedan en ``guia-5/parcial-2/results/`` y las figuras en
``guia-5/parcial-2/figuras/``. El script no entrena nada: solo evalúa los CSV
ya generados.
"""

from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
GUIA5 = ROOT / "guia-5"
BASE = GUIA5 / "parcial-2"
SPLITS = BASE / "data" / "splits"
PREDS = BASE / "preds"
RESULTS = BASE / "results"
FIGURAS = BASE / "figuras"

MASATI_CANDIDATES = [GUIA5 / "MASATI-v2", ROOT / "guia-3" / "MASATI-v2"]
MASATI = next((p for p in MASATI_CANDIDATES if p.is_dir()), None)
if MASATI is None:
    raise SystemExit(
        "No se encontró MASATI-v2. Se buscó en: "
        + ", ".join(str(p) for p in MASATI_CANDIDATES)
    )

POSITIVE = {"ship", "coast_ship", "multi"}
NEGATIVE = {"coast", "land", "water"}
CATEGORIES = ["ship", "coast_ship", "multi", "coast", "land", "water"]
CATEGORY_ES = {
    "ship": "ship (un barco)",
    "coast_ship": "coast_ship (barco en costa)",
    "multi": "multi (varios barcos)",
    "coast": "coast (sin barco)",
    "land": "land (sin barco)",
    "water": "water (sin barco)",
    "detail": "detail (excluida)",
}
IMG_SIZE = 512
COLS = ["image", "x1", "y1", "x2", "y2", "score"]
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
IOU_RANGE = np.round(np.arange(0.50, 0.96, 0.05), 2)
SMALL = (0.0, 32.0 * 32.0)
MEDIUM = (32.0 * 32.0, 96.0 * 96.0)

MODEL_COLORS = {
    "yolo_10": "#9ecae1",
    "yolo_25": "#6baed6",
    "yolo_50": "#3182bd",
    "yolo_100": "#08519c",
    "yoloworld": "#e6550d",
    "yoloworld_ft": "#d94801",
    "gdino": "#a63603",
}
MODEL_ORDER = [
    "yolo_10",
    "yolo_25",
    "yolo_50",
    "yolo_100",
    "yoloworld",
    "yoloworld_ft",
    "gdino",
]


# --------------------------------------------------------------------------- data
def read_split(split: str) -> list[str]:
    path = SPLITS / f"{split}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_gt(rel: str) -> tuple[np.ndarray, list[str]]:
    """Cajas reales en píxeles y categoría de cada caja."""
    cat, name = rel.split("/")
    if cat not in POSITIVE:
        return np.zeros((0, 4), dtype=np.float32), []
    xml = MASATI / f"{cat}_labels" / (Path(name).stem + ".xml")
    if not xml.is_file():
        raise FileNotFoundError(f"Falta el XML de {rel}: {xml}")
    boxes = []
    for obj in ET.parse(xml).getroot().findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        x1 = max(0.0, float(b.findtext("xmin")))
        y1 = max(0.0, float(b.findtext("ymin")))
        x2 = min(float(IMG_SIZE), float(b.findtext("xmax")))
        y2 = min(float(IMG_SIZE), float(b.findtext("ymax")))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return np.asarray(boxes, dtype=np.float32), [cat] * len(boxes)


def load_gt(split: str) -> dict[str, tuple[np.ndarray, list[str]]]:
    gts = {}
    for rel in read_split(split):
        gts[Path(rel).name] = parse_gt(rel)
    return gts


def load_predictions(key: str, split: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    path = PREDS / f"{key}_{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Faltan predicciones: {path}")
    df = pd.read_csv(path)
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} no tiene las columnas {sorted(missing)}")
    df = df[COLS].copy()
    df[["x1", "y1"]] = df[["x1", "y1"]].clip(lower=0.0)
    df[["x2", "y2"]] = df[["x2", "y2"]].clip(upper=float(IMG_SIZE))
    df = df[(df["x2"] > df["x1"]) & (df["y2"] > df["y1"]) & (df["score"] >= 0.01)]
    out = {}
    for name, group in df.groupby("image", sort=False):
        group = group.sort_values("score", ascending=False)
        out[str(name)] = (
            group[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32),
            group["score"].to_numpy(dtype=np.float32),
        )
    return out


def image_categories(split: str) -> dict[str, str]:
    return {Path(rel).name: rel.split("/")[0] for rel in read_split(split)}


# --------------------------------------------------------------------------- geometry
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_boxes(iou: np.ndarray, iou_thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Emparejamiento voraz por orden de score (las filas ya vienen ordenadas)."""
    n_pred, n_gt = iou.shape
    tp = np.zeros(n_pred, dtype=bool)
    matched = np.full(n_pred, -1, dtype=np.int32)
    if n_gt == 0:
        return tp, matched
    used = np.zeros(n_gt, dtype=bool)
    for i in range(n_pred):
        candidates = np.flatnonzero(~used)
        if len(candidates) == 0:
            break
        values = iou[i, candidates]
        k = int(np.argmax(values))
        if values[k] >= iou_thr:
            j = int(candidates[k])
            used[j] = True
            tp[i] = True
            matched[i] = j
    return tp, matched


def threshold_stats(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    gts: dict[str, tuple[np.ndarray, list[str]]],
    cats_by_image: dict[str, str],
    threshold: float,
) -> dict:
    tp = fp = fn = 0
    tp_img = fp_img = fn_img = tn_img = 0
    cat_tp: Counter = Counter()
    cat_fn: Counter = Counter()
    fp_bg: Counter = Counter()
    fp_bg_img: Counter = Counter()
    n_bg: Counter = Counter()
    per_image: dict[str, tuple[int, int, int]] = {}
    per_image_iou: dict[str, tuple[float, int, float, int]] = {}

    iou_tp_sum = 0.0
    iou_tp_n = 0
    iou_gt_sum = 0.0
    iou_gt_n = 0
    tp_iou_values: list[float] = []
    cat_iou = {
        cat: {"tp_sum": 0.0, "tp_n": 0, "gt_sum": 0.0, "gt_n": 0}
        for cat in POSITIVE
    }

    for name, (gt_boxes, gt_cats) in gts.items():
        pb, ps = preds.get(name, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
        mask = ps >= threshold
        pb = pb[mask]
        cat = cats_by_image[name]

        if len(pb) and len(gt_boxes):
            iou = iou_matrix(pb, gt_boxes)
            _, matched = match_boxes(iou, 0.5)
            matched_gt = set(int(j) for j in matched if j >= 0)
            tp_i = len(matched_gt)
            valid = matched >= 0
            tp_ious = iou[np.arange(len(pb))[valid], matched[valid]]
            max_gt = iou.max(axis=0)
        else:
            tp_i = 0
            tp_ious = np.zeros(0, dtype=np.float32)
            max_gt = np.zeros(len(gt_boxes), dtype=np.float32)

        fp_i = int(len(pb) - tp_i)
        fn_i = int(len(gt_boxes) - tp_i)
        per_image[name] = (tp_i, fp_i, fn_i)

        tp_iou_sum = float(tp_ious.sum())
        gt_iou_sum = float(max_gt.sum())
        per_image_iou[name] = (tp_iou_sum, int(len(tp_ious)), gt_iou_sum, int(len(gt_boxes)))
        iou_tp_sum += tp_iou_sum
        iou_tp_n += int(len(tp_ious))
        iou_gt_sum += gt_iou_sum
        iou_gt_n += int(len(gt_boxes))
        if len(tp_ious):
            tp_iou_values.extend(float(v) for v in tp_ious)

        tp += tp_i
        fp += fp_i
        fn += fn_i

        if len(gt_boxes):
            cat_tp[cat] += tp_i
            cat_fn[cat] += fn_i
        if cat in POSITIVE:
            cat_iou[cat]["tp_sum"] += tp_iou_sum
            cat_iou[cat]["tp_n"] += int(len(tp_ious))
            cat_iou[cat]["gt_sum"] += gt_iou_sum
            cat_iou[cat]["gt_n"] += int(len(gt_boxes))
        if len(gt_boxes) == 0 and cat in NEGATIVE:
            n_bg[cat] += 1
            fp_bg[cat] += len(pb)
            if len(pb):
                fp_bg_img[cat] += 1

        gt_positive = len(gt_boxes) > 0
        pred_positive = len(pb) > 0
        if gt_positive and pred_positive:
            tp_img += 1
        elif not gt_positive and pred_positive:
            fp_img += 1
        elif gt_positive and not pred_positive:
            fn_img += 1
        else:
            tn_img += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n_neg = int(sum(n_bg.values()))
    if tp_iou_values:
        tp_iou_arr = np.asarray(tp_iou_values, dtype=np.float32)
        iou_median_tp = float(np.median(tp_iou_arr))
        iou_p25_tp = float(np.percentile(tp_iou_arr, 25))
        iou_p75_tp = float(np.percentile(tp_iou_arr, 75))
    else:
        iou_median_tp = iou_p25_tp = iou_p75_tp = None
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion": {
            "tp": int(tp_img),
            "fp": int(fp_img),
            "fn": int(fn_img),
            "tn": int(tn_img),
        },
        "iou_mean_tp": float(iou_tp_sum / iou_tp_n) if iou_tp_n else None,
        "iou_median_tp": iou_median_tp,
        "iou_p25_tp": iou_p25_tp,
        "iou_p75_tp": iou_p75_tp,
        "iou_mean_gt": float(iou_gt_sum / iou_gt_n) if iou_gt_n else None,
        "iou_by_category": {
            cat: {
                "mean_tp": float(c["tp_sum"] / c["tp_n"]) if c["tp_n"] else None,
                "mean_gt": float(c["gt_sum"] / c["gt_n"]) if c["gt_n"] else None,
                "n_tp": int(c["tp_n"]),
                "n_gt": int(c["gt_n"]),
            }
            for cat, c in cat_iou.items()
        },
        "per_image": per_image,
        "per_image_iou": per_image_iou,
        "per_category_recall": {
            cat: (cat_tp[cat] / (cat_tp[cat] + cat_fn[cat]) if cat_tp[cat] + cat_fn[cat] else None)
            for cat in POSITIVE
        },
        "per_category_gt": {cat: int(cat_tp[cat] + cat_fn[cat]) for cat in POSITIVE},
        "fp_boxes_neg": int(sum(fp_bg.values())),
        "fp_images_neg": int(sum(fp_bg_img.values())),
        "n_neg_images": int(n_neg),
        "fp_per_neg_image": float(sum(fp_bg.values()) / n_neg) if n_neg else 0.0,
        "pct_neg_images_fp": float(sum(fp_bg_img.values()) / n_neg) if n_neg else 0.0,
        "fp_by_background": {cat: int(fp_bg[cat]) for cat in ("coast", "land", "water")},
        "fp_by_background_img": {cat: int(fp_bg_img[cat]) for cat in ("coast", "land", "water")},
        "n_background_images": {cat: int(n_bg[cat]) for cat in ("coast", "land", "water")},
    }


def ap_from_scores(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tps = tps[order].astype(np.float32)
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(1.0 - tps)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    mrec = np.linspace(0, 1, 101)
    mpre = np.interp(mrec, recall, precision, left=0.0)
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return float(mpre.mean())


def compute_ap(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    gts: dict[str, tuple[np.ndarray, list[str]]],
    iou_thr: float,
    area_range: tuple[float, float] | None = None,
) -> float:
    scores_list = []
    tps_list = []
    n_gt = 0
    for name, (gt_boxes, _) in gts.items():
        pb, ps = preds.get(name, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
        if len(gt_boxes):
            iou = iou_matrix(pb, gt_boxes)
            tp, matched = match_boxes(iou, iou_thr)
        else:
            tp = np.zeros(len(pb), dtype=bool)
            matched = np.full(len(pb), -1, dtype=np.int32)

        if area_range is None:
            n_gt += len(gt_boxes)
            scores_list.append(ps)
            tps_list.append(tp)
            continue

        areas = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        in_range = (areas >= area_range[0]) & (areas < area_range[1])
        n_gt += int(in_range.sum())
        keep = np.ones(len(pb), dtype=bool)
        eval_tp = np.zeros(len(pb), dtype=bool)
        for i, j in enumerate(matched):
            if j >= 0:
                if in_range[j]:
                    eval_tp[i] = True
                else:
                    keep[i] = False
        scores_list.append(ps[keep])
        tps_list.append(eval_tp[keep])

    scores = np.concatenate(scores_list) if scores_list else np.zeros(0, np.float32)
    tps = np.concatenate(tps_list) if tps_list else np.zeros(0, dtype=bool)
    return ap_from_scores(scores, tps, n_gt)


def compute_map(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    gts: dict[str, tuple[np.ndarray, list[str]]],
) -> dict:
    aps = {float(t): compute_ap(preds, gts, float(t)) for t in IOU_RANGE}
    return {
        "map50": aps[0.5],
        "map50_95": float(np.mean(list(aps.values()))),
        "ap50_small": compute_ap(preds, gts, 0.5, SMALL),
        "ap50_medium": compute_ap(preds, gts, 0.5, MEDIUM),
        "ap_by_iou": {f"{k:.2f}": v for k, v in aps.items()},
    }


def bootstrap_iou(
    per_image_iou: dict[str, tuple[float, int, float, int]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """IC 95 % del IoU medio por bootstrap de imágenes.

    Cada imagen aporta la suma de IoU de sus TP y el número de TP, además de
    la suma del máximo IoU por caja real y el número de cajas reales. Así el
    remuestreo mantiene la proporción correcta entre imágenes con distinto
    número de cajas.
    """
    names = list(per_image_iou)
    if not names:
        return {"mean_tp": [None, None], "mean_gt": [None, None], "n_boot": n_boot}
    tp_sum = np.array([per_image_iou[n][0] for n in names], dtype=np.float64)
    tp_n = np.array([per_image_iou[n][1] for n in names], dtype=np.int64)
    gt_sum = np.array([per_image_iou[n][2] for n in names], dtype=np.float64)
    gt_n = np.array([per_image_iou[n][3] for n in names], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(names)
    tp_values = np.full(n_boot, np.nan, dtype=np.float64)
    gt_values = np.full(n_boot, np.nan, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        denom_tp = tp_n[idx].sum()
        if denom_tp:
            tp_values[k] = tp_sum[idx].sum() / denom_tp
        denom_gt = gt_n[idx].sum()
        if denom_gt:
            gt_values[k] = gt_sum[idx].sum() / denom_gt

    def ci(values: np.ndarray) -> list[float | None]:
        valid = values[~np.isnan(values)]
        if len(valid) == 0:
            return [None, None]
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return [float(lo), float(hi)]

    return {"mean_tp": ci(tp_values), "mean_gt": ci(gt_values), "n_boot": n_boot}


def bootstrap_f1(per_image: dict[str, tuple[int, int, int]], n_boot: int = 1000, seed: int = 42) -> dict:
    names = list(per_image)
    tp = np.array([per_image[n][0] for n in names], dtype=np.int64)
    fp = np.array([per_image[n][1] for n in names], dtype=np.int64)
    fn = np.array([per_image[n][2] for n in names], dtype=np.int64)
    rng = np.random.default_rng(seed)
    n = len(names)
    f1s = np.empty(n_boot, dtype=np.float64)
    ps = np.empty(n_boot, dtype=np.float64)
    rs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        tp_s = tp[idx].sum()
        fp_s = fp[idx].sum()
        fn_s = fn[idx].sum()
        p = tp_s / (tp_s + fp_s) if tp_s + fp_s else 0.0
        r = tp_s / (tp_s + fn_s) if tp_s + fn_s else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        ps[k] = p
        rs[k] = r
        f1s[k] = f1
    def ci(values):
        lo, hi = np.percentile(values, [2.5, 97.5])
        return [float(lo), float(hi)]
    return {"f1": ci(f1s), "precision": ci(ps), "recall": ci(rs), "n_boot": n_boot}


# --------------------------------------------------------------------------- models
def model_specs() -> list[dict]:
    yolo = pd.read_csv(RESULTS / "yolo" / "yolo_resumen.csv").set_index("pct")
    zs = pd.read_csv(RESULTS / "zero_shot_resumen.csv").set_index("modelo")
    specs = []
    for pct in (10, 25, 50, 100):
        row = yolo.loc[pct]
        specs.append(
            {
                "key": f"yolo_{pct}",
                "name": f"YOLOv8s {pct} %",
                "short": f"YOLO {pct} %",
                "family": "YOLOv8s",
                "kind": "supervised",
                "pct": pct,
                "n_train": int(row["n_imagenes"]),
                "params": int(row["parametros"]),
                "ms_img": float(row["ms_img"]),
                "gpu": "RTX 4070 Laptop",
            }
        )
    for key, name, short, family, gpu in (
        ("yoloworld", "YOLO-World v2-s (zero-shot)", "YOLO-World", "YOLO-World v2-s", "Tesla T4"),
        ("gdino", "Grounding DINO Tiny (zero-shot)", "GDINO", "Grounding DINO Tiny", "Tesla T4"),
    ):
        row = zs.loc[key]
        specs.append(
            {
                "key": key,
                "name": name,
                "short": short,
                "family": family,
                "kind": "zero_shot",
                "pct": 0,
                "n_train": 0,
                "params": int(row["parametros"]),
                "ms_img": float(row["ms_img"]),
                "gpu": gpu,
                "prompt": row["prompt"],
                "f1_val_summary": float(row["F1_val"]),
                "threshold_summary": float(row["umbral"]),
            }
        )
    ft_path = RESULTS / "finetune_resumen.csv"
    if ft_path.is_file():
        ft = pd.read_csv(ft_path)
        for _, row in ft.iterrows():
            specs.append(
                {
                    "key": str(row["key"]),
                    "name": str(row["name"]),
                    "short": str(row["short"]),
                    "family": str(row.get("family", "YOLO-World v2-s")),
                    "kind": "finetuned",
                    "pct": int(row.get("pct", 100)),
                    "n_train": int(row.get("n_train", 0)),
                    "params": int(row.get("params", 0)),
                    "ms_img": float(row.get("ms_img", 0.0)),
                    "gpu": str(row.get("gpu", "RTX 4070 Laptop")),
                    "prompt": str(row.get("prompt", "ship")),
                    "f1_val_summary": float(row.get("f1_val", 0.0)),
                    "threshold_summary": float(row.get("threshold", 0.0)),
                }
            )
    return [s for k in MODEL_ORDER for s in specs if s["key"] == k]


def select_threshold(
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    gts: dict[str, tuple[np.ndarray, list[str]]],
    cats: dict[str, str],
) -> tuple[float, float]:
    best = (-1.0, float(THRESHOLDS[0]))
    for threshold in THRESHOLDS:
        stats = threshold_stats(preds, gts, cats, float(threshold))
        if stats["f1"] > best[0]:
            best = (stats["f1"], float(threshold))
    return best[1], best[0]


def evaluate_model(spec: dict, gts_val, gts_test, cats_val, cats_test) -> dict:
    preds_val = load_predictions(spec["key"], "val")
    preds_test = load_predictions(spec["key"], "test")
    threshold, f1_val = select_threshold(preds_val, gts_val, cats_val)
    test_stats = threshold_stats(preds_test, gts_test, cats_test, threshold)
    maps = compute_map(preds_test, gts_test)
    ci = bootstrap_f1(test_stats["per_image"])
    iou_ci = bootstrap_iou(test_stats.pop("per_image_iou", {}))
    n_pred_test = sum(len(v[1]) for v in preds_test.values() if len(v[1]) >= 0)
    result = {
        **spec,
        "threshold": threshold,
        "f1_val": f1_val,
        "n_pred_test": int(n_pred_test),
        **maps,
        "f1_ci": ci["f1"],
        "precision_ci": ci["precision"],
        "recall_ci": ci["recall"],
        "iou_mean_tp_ci": iou_ci["mean_tp"],
        "iou_mean_gt_ci": iou_ci["mean_gt"],
        **{k: v for k, v in test_stats.items() if k != "per_image"},
        # Se usa para las figuras cualitativas y se retira antes de serializar.
        "per_image": test_stats["per_image"],
    }
    # La validación se guarda con el umbral elegido, no con las métricas de test.
    val_stats = threshold_stats(preds_val, gts_val, cats_val, threshold)
    result["val_stats"] = {
        k: v for k, v in val_stats.items() if k not in ("per_image", "per_image_iou")
    }
    return result


# --------------------------------------------------------------------------- dataset
def dataset_summary() -> dict:
    counts = {}
    for cat in CATEGORIES + ["detail"]:
        folder = MASATI / cat
        counts[cat] = len([p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]) if folder.is_dir() else 0
    split_counts = {split: Counter() for split in ("train", "val", "test")}
    for split in split_counts:
        for rel in read_split(split):
            split_counts[split][rel.split("/")[0]] += 1
    box_stats = []
    for split in ("train", "val", "test"):
        for rel in read_split(split):
            if rel.split("/")[0] not in POSITIVE:
                continue
            boxes, _ = parse_gt(rel)
            for x1, y1, x2, y2 in boxes:
                w = float(x2 - x1)
                h = float(y2 - y1)
                box_stats.append((w, h, w * h))
    box_arr = np.asarray(box_stats, dtype=np.float64) if box_stats else np.zeros((0, 3))
    all_split_names = set()
    for split in ("train", "val", "test"):
        all_split_names.update(Path(rel).name for rel in read_split(split))
    multi_files = {p.name for p in (MASATI / "multi").iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    omitted_multi = sorted(multi_files - all_split_names)
    return {
        "counts": counts,
        "split_counts": {split: dict(counts) for split, counts in split_counts.items()},
        "n_positive": int(sum(counts[c] for c in POSITIVE)),
        "n_negative": int(sum(counts[c] for c in NEGATIVE)),
        "n_split_images": int(sum(sum(split_counts[s].values()) for s in split_counts)),
        "n_split_positive": int(sum(split_counts[s][c] for s in split_counts for c in POSITIVE)),
        "n_split_negative": int(sum(split_counts[s][c] for s in split_counts for c in NEGATIVE)),
        "omitted_multi": len(omitted_multi),
        "omitted_multi_examples": omitted_multi[:6],
        "boxes": {
            "n": int(len(box_arr)),
            "width_median": float(np.median(box_arr[:, 0])) if len(box_arr) else 0.0,
            "height_median": float(np.median(box_arr[:, 1])) if len(box_arr) else 0.0,
            "side_median": float(np.median(np.maximum(box_arr[:, 0], box_arr[:, 1]))) if len(box_arr) else 0.0,
            "area_pct_median": float(np.median(100 * box_arr[:, 2] / (IMG_SIZE * IMG_SIZE))) if len(box_arr) else 0.0,
            "side_p10": float(np.percentile(np.maximum(box_arr[:, 0], box_arr[:, 1]), 10)) if len(box_arr) else 0.0,
            "side_p90": float(np.percentile(np.maximum(box_arr[:, 0], box_arr[:, 1]), 90)) if len(box_arr) else 0.0,
        },
        "box_sides": np.maximum(box_arr[:, 0], box_arr[:, 1]).tolist() if len(box_arr) else [],
        "box_area_pct": (100 * box_arr[:, 2] / (IMG_SIZE * IMG_SIZE)).tolist() if len(box_arr) else [],
    }


# --------------------------------------------------------------------------- plots
def _save(fig, name: str) -> Path:
    path = FIGURAS / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_dataset_mosaic(gts_test: dict, cats_test: dict[str, str]) -> Path:
    chosen = {}
    for cat in CATEGORIES:
        candidates = [name for name, cat_name in cats_test.items() if cat_name == cat]
        if cat == "multi":
            candidates.sort(key=lambda n: -len(gts_test[n][0]))
        chosen[cat] = candidates[0]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.3))
    for ax, cat in zip(axes.flat, CATEGORIES):
        name = chosen[cat]
        rel = f"{cat}/{name}"
        with Image.open(MASATI / rel) as im:
            ax.imshow(im)
        for x1, y1, x2, y2 in gts_test[name][0]:
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#00c853", lw=1.6))
        ax.set_title(f"{CATEGORY_ES[cat]}\n{rel}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Una imagen de test por categoría; verde = caja real", fontsize=12)
    fig.tight_layout()
    return _save(fig, "01_mosaico_dataset.png")


def plot_box_sizes(eda: dict) -> Path:
    sides = np.asarray(eda["box_sides"], dtype=float)
    areas = np.asarray(eda["box_area_pct"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(sides, bins=35, color="#3182bd", alpha=0.85, edgecolor="white")
    axes[0].axvline(eda["boxes"]["side_median"], color="#d62728", ls="--", lw=1.5,
                    label=f"mediana = {eda['boxes']['side_median']:.1f} px")
    axes[0].set_xlabel("lado mayor de la caja (px)")
    axes[0].set_ylabel("número de cajas")
    axes[0].set_title("Tamaño de las cajas reales")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].hist(areas, bins=35, color="#e6550d", alpha=0.85, edgecolor="white")
    axes[1].axvline(eda["boxes"]["area_pct_median"], color="#d62728", ls="--", lw=1.5,
                    label=f"mediana = {eda['boxes']['area_pct_median']:.2f} %")
    axes[1].set_xlabel("área de la caja (% de la imagen)")
    axes[1].set_ylabel("número de cajas")
    axes[1].set_title("Área relativa de las cajas reales")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.suptitle("Distribución del tamaño de los barcos en MASATI-v2", fontsize=12)
    fig.tight_layout()
    return _save(fig, "02_tamano_cajas.png")


def plot_data_curve(models: list[dict]) -> tuple[Path, dict]:
    yolo = sorted(
        [m for m in models if m.get("kind") == "supervised"], key=lambda m: m["pct"]
    )
    zs = max((m for m in models if m.get("kind") == "zero_shot"), key=lambda m: m["map50"])
    x = np.array([m["n_train"] for m in yolo], dtype=float)
    y = np.array([m["map50"] for m in yolo], dtype=float)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, y, marker="o", color="#08519c", lw=1.8, label="YOLOv8s (test)")
    for xi, yi, m in zip(x, y, yolo):
        ax.annotate(m["short"], (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.axhline(zs["map50"], color="#a63603", ls="--", lw=1.6,
               label=f"mejor zero-shot: {zs['short']} = {zs['map50']:.3f}")
    ax.fill_between([0, x.max() * 1.08], 0, zs["map50"], color="#a63603", alpha=0.06)
    ax.set_xlim(0, x.max() * 1.08)
    ax.set_ylim(0, max(0.9, y.max() * 1.08))
    ax.set_xlabel("imágenes de entrenamiento de YOLO")
    ax.set_ylabel("mAP50 en test")
    ax.set_title("Curva de datos frente al mejor zero-shot")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    crossing = None
    if y[0] >= zs["map50"]:
        crossing = {"tipo": "por debajo de 10 %", "n": float(x[0])}
        ax.annotate("YOLO 10 % ya supera al zero-shot", (x[0], y[0]), xytext=(x[0] + 180, y[0] - 0.12),
                    arrowprops=dict(arrowstyle="->", color="#08519c"), fontsize=8, color="#08519c")
    else:
        for i in range(1, len(x)):
            if y[i] >= zs["map50"] > y[i - 1]:
                t = (zs["map50"] - y[i - 1]) / (y[i] - y[i - 1])
                crossing = {"tipo": "interpolado", "n": float(x[i - 1] + t * (x[i] - x[i - 1]))}
                ax.axvline(crossing["n"], color="#08519c", ls=":", lw=1.2)
                ax.annotate(f"cruce ≈ {crossing['n']:.0f} imágenes", (crossing["n"], zs["map50"]),
                            xytext=(crossing["n"] + 100, zs["map50"] + 0.08),
                            arrowprops=dict(arrowstyle="->", color="#08519c"), fontsize=8, color="#08519c")
                break
    fig.tight_layout()
    return _save(fig, "04_curva_datos_zeroshot.png"), {"zero_shot": zs, "crossing": crossing}


def plot_prf1(models: list[dict]) -> Path:
    labels = [m["short"] for m in models]
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, (metric, color, label) in enumerate((
        ("precision", "#9ecae1", "Precisión"),
        ("recall", "#fdae6b", "Recall"),
        ("f1", "#08519c", "F1"),
    )):
        values = [m[metric] for m in models]
        ax.bar(x + (i - 1) * width, values, width, label=label, color=color, edgecolor="white")
    f1 = np.array([m["f1"] for m in models])
    lo = np.array([m["f1_ci"][0] for m in models])
    hi = np.array([m["f1_ci"][1] for m in models])
    ax.errorbar(x, f1, yerr=[f1 - lo, hi - f1], fmt="none", ecolor="black", capsize=3, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("valor")
    ax.set_title("Precisión, recall y F1 en test (barras de error: IC 95 % de F1)")
    ax.legend(ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save(fig, "05_barras_prf1.png")


def plot_iou(models: list[dict]) -> Path:
    labels = [m["short"] for m in models]
    x = np.arange(len(models))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 4.8))
    series = (
        ("iou_mean_tp", "iou_mean_tp_ci", "#08519c", "IoU medio TP"),
        ("iou_mean_gt", "iou_mean_gt_ci", "#fdae6b", "IoU medio GT"),
    )
    for offset, (metric, ci_key, color, label) in zip((-width / 2, width / 2), series):
        values = np.array([np.nan if m.get(metric) is None else m[metric] for m in models], dtype=float)
        ax.bar(x + offset, values, width, label=label, color=color, edgecolor="white")
        lo = np.array(
            [
                np.nan
                if not m.get(ci_key) or m[ci_key][0] is None
                else m[ci_key][0]
                for m in models
            ],
            dtype=float,
        )
        hi = np.array(
            [
                np.nan
                if not m.get(ci_key) or m[ci_key][1] is None
                else m[ci_key][1]
                for m in models
            ],
            dtype=float,
        )
        mask = ~np.isnan(values) & ~np.isnan(lo) & ~np.isnan(hi)
        ax.errorbar(
            (x + offset)[mask],
            values[mask],
            yerr=[values[mask] - lo[mask], hi[mask] - values[mask]],
            fmt="none",
            ecolor="black",
            capsize=3,
            lw=1,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("IoU")
    ax.set_title("IoU medio en test (barras de error: IC 95 %)")
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save(fig, "11_iou_medio.png")


def plot_confusion(models: list[dict]) -> Path:
    cols = 4
    rows = max(1, math.ceil(len(models) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(models):]:
        ax.axis("off")
    for ax, model in zip(axes, models):
        c = model["confusion"]
        matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=float)
        row_sums = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(matrix[i, j])}\n({100 * norm[i, j]:.1f} %)",
                        ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred. sin barco", "Pred. con barco"], fontsize=8)
        ax.set_yticklabels(["Real sin barco", "Real con barco"], fontsize=8)
        ax.set_title(model["short"], fontsize=9)
    fig.suptitle("Matrices de confusión por imagen en test", fontsize=12)
    fig.tight_layout()
    return _save(fig, "06_matrices_confusion.png")


def plot_fp_background(models: list[dict]) -> Path:
    cats = ["coast", "land", "water"]
    x = np.arange(len(cats))
    width = min(0.13, 0.8 / max(len(models), 1))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, model in enumerate(models):
        values = []
        for cat in cats:
            n = model["n_background_images"][cat]
            values.append(model["fp_by_background"][cat] / n if n else 0.0)
        offset = i - (len(models) - 1) / 2
        ax.bar(x + offset * width, values, width, label=model["short"], color=MODEL_COLORS[model["key"]])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c} (sin barco)" for c in cats])
    ax.set_ylabel("cajas falsas por imagen")
    ax.set_title("Falsos positivos por tipo de fondo en test")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save(fig, "07_fp_por_fondo.png")


def select_cases(
    gts_test: dict,
    cats_test: dict[str, str],
    stats_by_model: dict[str, dict],
) -> list[tuple[str, str]]:
    y = stats_by_model["yolo_100"]["per_image"]
    w = stats_by_model["yoloworld"]["per_image"]
    g = stats_by_model["gdino"]["per_image"]

    def candidates(cat, predicate):
        out = []
        for name, c in cats_test.items():
            if c != cat:
                continue
            ytp, yfp, yfn = y[name]
            wtp, wfp, wfn = w[name]
            gtp, gfp, gfn = g[name]
            if predicate(name, ytp, yfp, yfn, wtp, wfp, wfn, gtp, gfp, gfn):
                out.append(name)
        return out

    cases = []
    ship = candidates("ship", lambda n, ytp, yfp, yfn, wtp, wfp, wfn, gtp, gfp, gfn: ytp >= 1 and gtp >= 1)
    ship.sort(key=lambda n: -len(gts_test[n][0]))
    cases.append(("ship", ship[0] if ship else next(n for n, c in cats_test.items() if c == "ship")))
    coast = candidates("coast_ship", lambda n, ytp, yfp, yfn, wtp, wfp, wfn, gtp, gfp, gfn: ytp >= 1 and gtp == 0)
    coast.sort(key=lambda n: -len(gts_test[n][0]))
    cases.append(("coast_ship", coast[0] if coast else next(n for n, c in cats_test.items() if c == "coast_ship")))
    multi = candidates("multi", lambda n, ytp, yfp, yfn, wtp, wfp, wfn, gtp, gfp, gfn: ytp >= 2 and gtp < len(gts_test[n][0]))
    multi.sort(key=lambda n: -len(gts_test[n][0]))
    cases.append(("multi", multi[0] if multi else next(n for n, c in cats_test.items() if c == "multi")))
    neg = candidates("coast", lambda n, ytp, yfp, yfn, wtp, wfp, wfn, gtp, gfp, gfn: yfp == 0 and gfp >= 1)
    neg.sort(key=lambda n: -g[n][1])
    if not neg:
        neg = [n for n, c in cats_test.items() if c in NEGATIVE and y[n][1] == 0 and g[n][1] >= 1]
    cases.append(("coast", neg[0] if neg else next(n for n, c in cats_test.items() if c == "coast")))
    return cases


def draw_boxes(ax, boxes, color, lw=1.3):
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=lw))


def plot_side_by_side(
    cases: list[tuple[str, str]],
    gts_test: dict,
    cats_test: dict[str, str],
    preds_by_model: dict[str, dict],
    models_by_key: dict[str, dict],
) -> Path:
    keys = ["yolo_100", "yoloworld", "gdino"]
    headers = ["Real (GT)", "YOLOv8s 100 %", "YOLO-World", "Grounding DINO"]
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for row, (case_cat, name) in enumerate(cases):
        with Image.open(MASATI / f"{case_cat}/{name}") as im:
            base = np.asarray(im.convert("RGB"))
        for col in range(4):
            ax = axes[row, col]
            ax.imshow(base)
            draw_boxes(ax, gts_test[name][0], "#00c853", 1.5)
            if col > 0:
                key = keys[col - 1]
                preds = preds_by_model[key].get(name, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
                mask = preds[1] >= models_by_key[key]["threshold"]
                draw_boxes(ax, preds[0][mask], "#e53935", 1.3)
                if not mask.any():
                    ax.text(0.03, 0.96, "sin detecciones", transform=ax.transAxes, va="top", ha="left",
                            color="#e53935", fontsize=8, weight="bold",
                            bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=1.5))
            if row == 0:
                ax.set_title(headers[col], fontsize=10, weight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"{case_cat}\n{name}", fontsize=8)
    fig.suptitle("La misma imagen de test con los tres modelos; verde = real, rojo = predicción", fontsize=12)
    fig.tight_layout()
    return _save(fig, "08_lado_a_lado.png")


def plot_error_gallery(
    gts_test: dict,
    cats_test: dict[str, str],
    preds_by_model: dict[str, dict],
    stats_by_model: dict[str, dict],
) -> Path:
    gdino_stats = stats_by_model["gdino"]["per_image"]
    yolo_stats = stats_by_model["yolo_100"]["per_image"]
    gdino_preds = preds_by_model["gdino"]
    yolo_preds = preds_by_model["yolo_100"]
    gdino_thr = stats_by_model["gdino"]["threshold"]
    yolo_thr = stats_by_model["yolo_100"]["threshold"]

    fp_candidates = [n for n, c in cats_test.items() if c in NEGATIVE and gdino_stats[n][1] > 0]
    fp_candidates.sort(key=lambda n: (-gdino_stats[n][1], -max(gdino_preds[n][1].max() if len(gdino_preds[n][1]) else 0, 0)))
    fps = []
    for cat in ("coast", "land", "water"):
        chosen = [n for n in fp_candidates if cats_test[n] == cat][:2]
        fps.extend(chosen)
    for n in fp_candidates:
        if len(fps) >= 6:
            break
        if n not in fps:
            fps.append(n)
    fps = fps[:6]

    fn_candidates = [n for n, c in cats_test.items() if c in POSITIVE and yolo_stats[n][2] > 0]
    fn_candidates.sort(key=lambda n: -yolo_stats[n][2])
    fns = []
    for cat in ("ship", "coast_ship", "multi"):
        chosen = [n for n in fn_candidates if cats_test[n] == cat][:2]
        fns.extend(chosen)
    for n in fn_candidates:
        if len(fns) >= 6:
            break
        if n not in fns:
            fns.append(n)
    fns = fns[:6]

    panels = [("FP", n, "gdino", gdino_thr) for n in fps] + [("FN", n, "yolo_100", yolo_thr) for n in fns]
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    for ax, (kind, name, key, threshold) in zip(axes.flat, panels):
        cat = cats_test[name]
        with Image.open(MASATI / f"{cat}/{name}") as im:
            ax.imshow(im)
        draw_boxes(ax, gts_test[name][0], "#00c853", 1.5)
        preds = preds_by_model[key].get(name, (np.zeros((0, 4), np.float32), np.zeros(0, np.float32)))
        mask = preds[1] >= threshold
        draw_boxes(ax, preds[0][mask], "#e53935", 1.3)
        if not mask.any():
            ax.text(0.03, 0.96, "sin detecciones", transform=ax.transAxes, va="top", ha="left",
                    color="#e53935", fontsize=8, weight="bold",
                    bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=1.5))
        label = "Falso positivo" if kind == "FP" else "Barco no detectado"
        model = "GDINO" if key == "gdino" else "YOLO 100 %"
        ax.set_title(f"{label} · {model}\n{cat}/{name}", fontsize=8)
        ax.axis("off")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    fig.suptitle("Errores típicos: falsos positivos de GDINO y barcos que YOLO no encuentra", fontsize=12)
    fig.tight_layout()
    return _save(fig, "09_errores_comparados.png")


def plot_speed_map(models: list[dict]) -> Path:
    offsets = {
        "yolo_10": (-44, 8),
        "yolo_25": (7, 8),
        "yolo_50": (7, -15),
        "yolo_100": (7, 8),
        "yoloworld": (7, 8),
        "yoloworld_ft": (-10, -18),
        "gdino": (7, 5),
    }
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for model in models:
        color = "#08519c" if model["gpu"] == "RTX 4070 Laptop" else "#a63603"
        marker = "o" if model["gpu"] == "RTX 4070 Laptop" else "s"
        ax.scatter(model["ms_img"], model["map50"], s=55, color=color, marker=marker, zorder=3)
        ax.annotate(model["short"], (model["ms_img"], model["map50"]),
                    textcoords="offset points", xytext=offsets.get(model["key"], (7, 5)), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(40, 700)
    ax.set_xlabel("ms por imagen (escala logarítmica)")
    ax.set_ylabel("mAP50 en test")
    ax.set_title("Velocidad frente a mAP50")
    ax.grid(alpha=0.25, which="both")
    ax.scatter([], [], color="#08519c", marker="o", label="RTX 4070 Laptop (YOLO / YOLO-World FT)")
    ax.scatter([], [], color="#a63603", marker="s", label="Tesla T4 (zero-shot)")
    ax.legend(fontsize=8, loc="lower left")
    ax.text(0.99, 0.02, "GPUs distintas: referencia, no comparación estricta",
            transform=ax.transAxes, fontsize=7.2, color="#555555", ha="right")
    fig.tight_layout()
    return _save(fig, "10_velocidad_map.png")


# --------------------------------------------------------------------------- main
def _iou_summary_fields(model: dict | None) -> dict:
    if model is None:
        return {
            "iou_mean_tp": None,
            "iou_mean_gt": None,
            "iou_median_tp": None,
            "iou_mean_tp_ci_inf": None,
            "iou_mean_tp_ci_sup": None,
            "iou_mean_gt_ci_inf": None,
            "iou_mean_gt_ci_sup": None,
        }
    ci_tp = model.get("iou_mean_tp_ci") or [None, None]
    ci_gt = model.get("iou_mean_gt_ci") or [None, None]
    return {
        "iou_mean_tp": model.get("iou_mean_tp"),
        "iou_mean_gt": model.get("iou_mean_gt"),
        "iou_median_tp": model.get("iou_median_tp"),
        "iou_mean_tp_ci_inf": ci_tp[0],
        "iou_mean_tp_ci_sup": ci_tp[1],
        "iou_mean_gt_ci_inf": ci_gt[0],
        "iou_mean_gt_ci_sup": ci_gt[1],
    }


def enrich_summary_csvs(models: list[dict]) -> None:
    """Agrega las columnas de IoU a los resumenes que consume el informe."""
    by_key = {m["key"]: m for m in models}
    specs = (
        (RESULTS / "yolo" / "yolo_resumen.csv", "pct", lambda v: f"yolo_{int(v)}"),
        (RESULTS / "zero_shot_resumen.csv", "modelo", lambda v: str(v)),
        (RESULTS / "finetune_resumen.csv", "key", lambda v: str(v)),
    )
    for path, id_col, key_fn in specs:
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        fields = [_iou_summary_fields(by_key.get(key_fn(v))) for v in df[id_col]]
        for col in fields[0]:
            df[col] = [f[col] for f in fields]
        if "f1_val" in df.columns:
            df["f1_val"] = [
                by_key.get(key_fn(v), {}).get("f1_val") for v in df[id_col]
            ]
        if "threshold" in df.columns:
            df["threshold"] = [
                by_key.get(key_fn(v), {}).get("threshold") for v in df[id_col]
            ]
        df.to_csv(path, index=False)


def main() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    print("Dispositivo de evaluación: CPU (solo lectura de CSV y XML)")
    print("Dataset:", MASATI)
    gts_val = load_gt("val")
    gts_test = load_gt("test")
    cats_val = image_categories("val")
    cats_test = image_categories("test")
    eda = dataset_summary()
    print(f"Test: {len(gts_test)} imágenes | {sum(len(v[0]) for v in gts_test.values())} cajas reales")

    models = []
    stats_by_model = {}
    preds_by_model = {}
    for spec in model_specs():
        print(f"Evaluando {spec['name']} ...")
        result = evaluate_model(spec, gts_val, gts_test, cats_val, cats_test)
        per_image = result.pop("per_image", {})
        stats_by_model[spec["key"]] = {**result, "per_image": per_image}
        models.append(result)
        preds_by_model[spec["key"]] = load_predictions(spec["key"], "test")
        iou_tp_txt = f"{result['iou_mean_tp']:.3f}" if result["iou_mean_tp"] is not None else "n/d"
        iou_gt_txt = f"{result['iou_mean_gt']:.3f}" if result["iou_mean_gt"] is not None else "n/d"
        print(
            f"  umbral={result['threshold']:.2f} | test P={result['precision']:.3f} "
            f"R={result['recall']:.3f} F1={result['f1']:.3f} | mAP50={result['map50']:.3f} "
            f"mAP50-95={result['map50_95']:.3f} | IoU TP={iou_tp_txt} | IoU GT={iou_gt_txt}"
        )

    # Figuras
    plot_dataset_mosaic(gts_test, cats_test)
    plot_box_sizes(eda)
    data_curve, crossing = plot_data_curve(models)
    plot_prf1(models)
    plot_iou(models)
    plot_confusion(models)
    plot_fp_background(models)
    cases = select_cases(gts_test, cats_test, stats_by_model)
    plot_side_by_side(cases, gts_test, cats_test, preds_by_model, {m["key"]: m for m in models})
    plot_error_gallery(gts_test, cats_test, preds_by_model, stats_by_model)
    plot_speed_map(models)

    final = {
        "protocol": {
            "dataset": "MASATI-v2",
            "n_test": len(gts_test),
            "n_val": len(gts_val),
            "n_test_positive": sum(1 for v in gts_test.values() if len(v[0]) > 0),
            "n_test_negative": sum(1 for v in gts_test.values() if len(v[0]) == 0),
            "n_test_boxes": int(sum(len(v[0]) for v in gts_test.values())),
            "thresholds": [float(t) for t in THRESHOLDS],
            "iou_map": [float(t) for t in IOU_RANGE],
            "iou_metric": {
                "primary": "iou_mean_tp: IoU medio de los TP al umbral de confianza elegido",
                "secondary": "iou_mean_gt: max IoU por caja real; los FN cuentan como 0",
                "match_iou": 0.5,
                "bootstrap": 1000,
            },
            "bootstrap": 1000,
            "clip_predictions": [0, IMG_SIZE],
        },
        "dataset": eda,
        "models": models,
        "figures": {
            "mosaico": str(FIGURAS / "01_mosaico_dataset.png"),
            "tamano_cajas": str(FIGURAS / "02_tamano_cajas.png"),
            "curvas_entrenamiento": str(FIGURAS / "03_curvas_entrenamiento.png"),
            "curva_datos": str(data_curve),
            "prf1": str(FIGURAS / "05_barras_prf1.png"),
            "iou": str(FIGURAS / "11_iou_medio.png"),
            "confusion": str(FIGURAS / "06_matrices_confusion.png"),
            "fp_fondo": str(FIGURAS / "07_fp_por_fondo.png"),
            "lado_a_lado": str(FIGURAS / "08_lado_a_lado.png"),
            "errores": str(FIGURAS / "09_errores_comparados.png"),
            "velocidad": str(FIGURAS / "10_velocidad_map.png"),
        },
        "data_curve": crossing,
        "cases": cases,
        "best_zero_shot": max(
            (m for m in models if m.get("kind") == "zero_shot"),
            key=lambda m: m["map50"],
        )["key"],
        "best_yolo": max(
            (m for m in models if m.get("kind") == "supervised"),
            key=lambda m: m["map50"],
        )["key"],
        "best_finetuned": max(
            (m for m in models if m.get("kind") == "finetuned"),
            key=lambda m: m["map50"],
            default={"key": None},
        )["key"],
    }
    (RESULTS / "metrics.json").write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")

    flat = []
    for m in models:
        flat.append(
            {
                "modelo": m["name"],
                "clave": m["key"],
                "datos_masati_pct": m["pct"],
                "n_train": m["n_train"],
                "umbral": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "f1_ic95_inf": m["f1_ci"][0],
                "f1_ic95_sup": m["f1_ci"][1],
                "map50": m["map50"],
                "map50_95": m["map50_95"],
                "iou_mean_tp": m.get("iou_mean_tp"),
                "iou_median_tp": m.get("iou_median_tp"),
                "iou_p25_tp": m.get("iou_p25_tp"),
                "iou_p75_tp": m.get("iou_p75_tp"),
                "iou_mean_gt": m.get("iou_mean_gt"),
                "iou_mean_tp_ci_inf": (m.get("iou_mean_tp_ci") or [None, None])[0],
                "iou_mean_tp_ci_sup": (m.get("iou_mean_tp_ci") or [None, None])[1],
                "iou_mean_gt_ci_inf": (m.get("iou_mean_gt_ci") or [None, None])[0],
                "iou_mean_gt_ci_sup": (m.get("iou_mean_gt_ci") or [None, None])[1],
                "ap50_small": m["ap50_small"],
                "ap50_medium": m["ap50_medium"],
                "fp_por_imagen_negativa": m["fp_per_neg_image"],
                "pct_imagenes_negativas_con_fp": m["pct_neg_images_fp"],
                "ms_img": m["ms_img"],
                "gpu": m["gpu"],
                "parametros": m["params"],
                "cajas_test": m["n_pred_test"],
                "recall_ship": m["per_category_recall"]["ship"],
                "recall_coast_ship": m["per_category_recall"]["coast_ship"],
                "recall_multi": m["per_category_recall"]["multi"],
            }
        )
    pd.DataFrame(flat).to_csv(RESULTS / "modelos_test.csv", index=False)
    enrich_summary_csvs(models)
    print("Guardado:", RESULTS / "metrics.json")
    print("Guardado:", RESULTS / "modelos_test.csv")
    return final


if __name__ == "__main__":
    main()
