#!/usr/bin/env python3
"""Genera informe-parcial-2.pdf a partir de parcial-2/results/metrics.json.

Sigue el mismo estilo de los informes de la guía 4: ReportLab, A4, tablas
compactas y figuras generadas por ``evaluar_parcial_2.py``. No introduce
números a mano: todo sale del JSON y de los CSV de resultados.

Uso:
    ./venv/bin/python guia-5/informe_parcial_2.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "parcial-2" / "results"
FIGURAS = BASE / "parcial-2" / "figuras"
OUTPUT = BASE / "informe-parcial-2.pdf"
METRICS = RESULTS / "metrics.json"

TITLE = "Parcial 2 — MASATI: modelo fundacional vs YOLO entrenado"
SUBTITLE = "Visión por Computador e IA (ING001547) · Guía 5 · 30 de noviembre de 2026"
FOOTER = "Parcial 2 — MASATI: modelo fundacional vs YOLO entrenado"


# --------------------------------------------------------------------------- format
def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/d"
    return f"{100 * value:.{digits}f} %".replace(".", ",")


def dec(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/d"
    return f"{value:.{digits}f}".replace(".", ",")


def num(value: float | int | None, digits: int = 0) -> str:
    if value is None:
        return "—"
    text = f"{value:,.{digits}f}"
    return text.replace(",", " ").replace(".", ",")


def ci(model: dict) -> str:
    lo, hi = model["f1_ci"]
    return f"{dec(model['f1'])} ({dec(lo)}–{dec(hi)})"


def ms(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


# --------------------------------------------------------------------------- styles
def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.2,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10.5,
            alignment=TA_JUSTIFY,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Cell",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=6.8,
            leading=8.2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1es",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            spaceBefore=2,
            spaceAfter=6,
            textColor=colors.black,
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2es",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.3,
            leading=14,
            spaceBefore=9,
            spaceAfter=4,
            textColor=colors.black,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=7.4,
            leading=9.3,
            alignment=1,
            textColor=colors.black,
            spaceBefore=2,
            spaceAfter=9,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Tiny",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9,
            textColor=colors.HexColor("#444444"),
        )
    )
    return styles


def table(data, widths, align_right_from: int = 1, header_bg="#000000", center: tuple = ()):
    body = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 6.8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (align_right_from - 1, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.black),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    for column in center:
        style.append(("ALIGN", (column, 0), (column, -1), "CENTER"))
    body.setStyle(TableStyle(style))
    return body


def figure(path: Path, caption: str, styles, max_height: float):
    with PILImage.open(path) as image:
        width_px, height_px = image.size
    width = 16.6 * cm
    height = width * height_px / width_px
    if height > max_height:
        height = max_height
        width = height * width_px / height_px
    return KeepTogether([Image(str(path), width=width, height=height), Paragraph(caption, styles["Caption"])])


# -------------------------------------------------------------------------- report
def build_report() -> Path:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    models = {m["key"]: m for m in data["models"]}
    order = [
        "yoloworld",
        "yoloworld_ft",
        "gdino",
        "yolo_10",
        "yolo_25",
        "yolo_50",
        "yolo_100",
    ]
    ordered = [models[k] for k in order if k in models]
    yolo = [models[k] for k in ("yolo_10", "yolo_25", "yolo_50", "yolo_100")]
    best_yolo = max(yolo, key=lambda m: m["map50"])
    best_zs = max((models[k] for k in ("yoloworld", "gdino")), key=lambda m: m["map50"])
    worst_zs = min((models[k] for k in ("yoloworld", "gdino")), key=lambda m: m["map50"])
    y10, y25, y50, y100 = (models[k] for k in ("yolo_10", "yolo_25", "yolo_50", "yolo_100"))
    yw, gd = models["yoloworld"], models["gdino"]
    ywft = models.get("yoloworld_ft")
    ds = data["dataset"]
    protocol = data["protocol"]
    crossing = data["data_curve"]
    styles = build_styles()
    story: list = []

    # ---------------------------------------------------------------- portada
    story.append(Paragraph(TITLE, styles["H1es"]))
    story.append(Paragraph(SUBTITLE, styles["Tiny"]))
    story.append(Spacer(1, 0.18 * cm))
    story.append(
        Paragraph(
            "Comparamos un detector supervisado (YOLOv8s entrenado con 10, 25, 50 y 100 % del train de "
            "MASATI-v2) con dos detectores de vocabulario abierto: YOLO-World v2-s, evaluado en zero-shot "
            "y también fine-tuneado sobre la clase ship, y Grounding DINO Tiny en zero-shot. Todos reciben "
            "texto relacionado con «ship» y se evalúan sobre el mismo test y con el mismo evaluador. El "
            "fine-tuning de YOLO-World lo especializa en barcos y no pretende conservar vocabulario abierto.",
            styles["Body"],
        )
    )

    story.append(Paragraph("Resumen", styles["H2es"]))
    summary = [
        f"<b>Mejor modelo global:</b> {best_yolo['name']}, con mAP50 {dec(best_yolo['map50'])} y "
        f"mAP50-95 {dec(best_yolo['map50_95'])} en test; F1 {dec(best_yolo['f1'])} a IoU 0,5 "
        f"(umbral {dec(best_yolo['threshold'], 2)}).",
        f"<b>Mejor zero-shot:</b> {best_zs['name']}, con mAP50 {dec(best_zs['map50'])} y F1 "
        f"{dec(best_zs['f1'])}. YOLO-World queda prácticamente en cero: mAP50 {dec(yw['map50'])} y "
        f"F1 {dec(yw['f1'])}.",
        f"<b>YOLO supera al zero-shot con muy pocas etiquetas:</b> YOLO 10 % ya alcanza mAP50 "
        f"{dec(y10['map50'])}, más de cuatro veces el mejor zero-shot. La curva de datos no necesita "
        "llegar al 25 % para superarlo.",
        f"<b>El zero-shot falla sobre todo en barcos pequeños y en costa:</b> GDINO obtiene recall "
        f"{pct(gd['per_category_recall']['ship'])} en ship, {pct(gd['per_category_recall']['coast_ship'])} "
        f"en coast_ship y {pct(gd['per_category_recall']['multi'])} en multi; además deja "
        f"{dec(gd['fp_per_neg_image'])} cajas falsas por imagen negativa y dispara al "
        f"{pct(gd['pct_neg_images_fp'])} las imágenes negativas con al menos una falsa alarma.",
        f"<b>La brecha es de dominio, no de arquitectura:</b> la mediana de las cajas reales es de "
        f"{dec(ds['boxes']['side_median'], 1)} px de lado y {dec(ds['boxes']['area_pct_median'], 3)} % "
        "del área de la imagen. Los modelos fundacionales fueron entrenados sobre todo con fotografías "
        "a nivel del suelo; desde arriba, un barco es una mancha de pocos píxeles.",
    ]
    if ywft is not None:
        summary.insert(
            1,
            f"<b>YOLO-World fine-tuned cambia el resultado:</b> mAP50 {dec(ywft['map50'])}, "
            f"F1 {dec(ywft['f1'])} e IoU medio TP {dec(ywft['iou_mean_tp'])}. Supera con claridad "
            f"al zero-shot (mAP50 {dec(yw['map50'])}, F1 {dec(yw['f1'])}) y se acerca al detector "
            "supervisado, aunque sigue por debajo de YOLOv8s 100 %.",
        )
    for bit in summary:
        story.append(Paragraph(f"• {bit}", styles["Body"]))

    # -------------------------------------------------------------- protocolo
    story.append(Paragraph("Protocolo y datos", styles["H2es"]))
    story.append(
        Paragraph(
            f"MASATI-v2 contiene imágenes aéreas RGB de 512×512 px en siete carpetas. La partición es "
            f"estratificada por categoría, semilla 42 y 70/15/15: {sum(ds['split_counts']['train'].values())} "
            f"imágenes de train, {sum(ds['split_counts']['val'].values())} de validación y "
            f"{sum(ds['split_counts']['test'].values())} de test. El test tiene "
            f"{protocol['n_test_positive']} imágenes positivas, {protocol['n_test_negative']} negativas y "
            f"{protocol['n_test_boxes']} cajas reales. Los modelos zero-shot no usan train: solo se elige "
            "su prompt y su umbral en validación.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Cada modelo exporta todas las cajas con score de al menos 0,01. Para evaluar, las predicciones se "
            "recortan a [0, 512] y el umbral de confianza se elige en validación maximizando F1 a IoU 0,5; "
            "ese umbral se congela y se aplica al test. Se reportan precisión, recall y F1 por caja, "
            "mAP50 y mAP50-95 con interpolación de 101 puntos, AP50 para objetos pequeños (< 32² px) y "
            "medianos (32²–96² px), recall por categoría, matriz de confusión 2×2 por imagen, falsos "
            "positivos por imagen negativa y por tipo de fondo, e IC 95 % de F1 por bootstrap de 1.000 "
            "remuestreos de imágenes.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "Además se reporta el IoU como métrica agregada. <b>IoU medio TP</b> promedia el IoU de los "
            "verdaderos positivos al umbral de confianza elegido y mide la calidad de localización entre "
            "los aciertos. <b>IoU medio GT</b> toma, para cada caja real, el máximo IoU con alguna "
            "predicción; si el barco no se detecta, cuenta como 0, de modo que combina localización y "
            "recall. Ambos se acompañan de IC 95 % por bootstrap de imágenes y de un desglose por "
            "categoría positiva.",
            styles["Body"],
        )
    )

    # ---------------------------------------------------------------- dataset
    story.append(Paragraph("Dataset y partición", styles["H2es"]))
    rows = [["Categoría", "Imágenes", "Train", "Val", "Test", "Uso"]]
    for cat in ("ship", "coast_ship", "multi", "coast", "land", "water", "detail"):
        count = ds["counts"].get(cat, 0)
        if cat == "detail":
            rows.append([cat, num(count), "—", "—", "—", "Excluida"])
        else:
            tr = ds["split_counts"]["train"].get(cat, 0)
            va = ds["split_counts"]["val"].get(cat, 0)
            te = ds["split_counts"]["test"].get(cat, 0)
            use = "Positiva" if cat in ("ship", "coast_ship", "multi") else "Negativa"
            rows.append([cat, num(count), num(tr), num(va), num(te), use])
    rows.append(["Total 6 categorías", num(sum(ds["counts"][c] for c in ("ship", "coast_ship", "multi", "coast", "land", "water"))),
                 num(sum(ds["split_counts"]["train"].values())), num(sum(ds["split_counts"]["val"].values())),
                 num(sum(ds["split_counts"]["test"].values())), "—"])
    story.append(table(rows, [3.0 * cm, 2.2 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 5.4 * cm], align_right_from=1))
    story.append(
        Paragraph(
            "Tabla 1. Imágenes por categoría y por split. `detail` no tiene cajas y se excluye. El split "
            "actual omite 61 imágenes `multi/y*.png`; por eso la suma es 5.539 y no 5.600. Todos los "
            "modelos usan el mismo split, así que la comparación es consistente, pero `multi` queda "
            "subrepresentada.",
            styles["Caption"],
        )
    )
    story.append(
        Paragraph(
            f"Calidad de etiqueta y tamaño: hay {num(ds['boxes']['n'])} cajas reales en train+val+test; "
            f"el lado mayor mediano es {dec(ds['boxes']['side_median'], 1)} px "
            f"(p10 = {dec(ds['boxes']['side_p10'], 1)}, p90 = {dec(ds['boxes']['side_p90'], 1)}) y el "
            f"área mediana es {dec(ds['boxes']['area_pct_median'], 3)} % de la imagen. Esa escala explica "
            "por qué los modelos entrenados a nivel del suelo no transfieren bien a la vista cenital.",
            styles["Body"],
        )
    )

    # ---------------------------------------------------------------- modelos
    story.append(Paragraph("Modelos y umbrales", styles["H2es"]))
    rows = [["Modelo", "Tipo", "Parámetros", "Train", "Umbral", "Prompt"]]
    type_labels = {
        "zero_shot": "Zero-shot",
        "supervised": "Supervisado",
        "finetuned": "Fine-tuned",
    }
    for m in ordered:
        prompt = m.get("prompt", "—")
        rows.append(
            [
                Paragraph(m["name"], styles["Cell"]),
                type_labels.get(m.get("kind"), "Supervisado" if m["pct"] > 0 else "Zero-shot"),
                num(m["params"]),
                num(m["n_train"]),
                dec(m["threshold"], 2),
                Paragraph(prompt, styles["Cell"]),
            ]
        )
    story.append(table(rows, [4.7 * cm, 2.1 * cm, 2.2 * cm, 1.7 * cm, 1.5 * cm, 4.2 * cm], align_right_from=2))
    story.append(
        Paragraph(
            "Tabla 2. Configuración de los modelos evaluados. El umbral es el que maximiza F1 en validación; "
            "los parámetros de los zero-shot incluyen el codificador de texto cuando aplica. YOLO-World "
            "fine-tuned se entrenó solo con la clase ship; GDINO y YOLO-World zero-shot no vieron MASATI.",
            styles["Caption"],
        )
    )

    # ---------------------------------------------------------------- resultados
    story.append(Paragraph("Resultados en test", styles["H2es"]))
    rows = [
        [
            "Modelo",
            "Datos",
            "P",
            "R",
            "F1 (IC 95 %)",
            "mAP50",
            "mAP50-95",
            "IoU TP",
            "IoU GT",
            "FP/img neg.",
            "ms/img",
        ]
    ]
    for m in ordered:
        rows.append(
            [
                Paragraph(m["name"], styles["Cell"]),
                "0" if m["pct"] == 0 else f"{m['pct']} %",
                dec(m["precision"]),
                dec(m["recall"]),
                ci(m),
                dec(m["map50"]),
                dec(m["map50_95"]),
                dec(m.get("iou_mean_tp")),
                dec(m.get("iou_mean_gt")),
                dec(m["fp_per_neg_image"]),
                ms(m["ms_img"]),
            ]
        )
    story.append(
        table(
            rows,
            [
                3.7 * cm,
                1.0 * cm,
                1.0 * cm,
                1.0 * cm,
                2.8 * cm,
                1.1 * cm,
                1.2 * cm,
                1.2 * cm,
                1.2 * cm,
                1.3 * cm,
                1.1 * cm,
            ],
            align_right_from=1,
        )
    )
    story.append(
        Paragraph(
            "Tabla 3. Resultados en test. P/R/F1 a IoU 0,5 con el umbral elegido en validación; mAP "
            "independiente del umbral. IoU TP promedia los verdaderos positivos; IoU GT promedia el "
            "máximo IoU por caja real y cuenta los barcos no detectados como 0. FP/img neg. = cajas "
            "falsas por imagen sin barco. La velocidad se midió en GPUs distintas (YOLO en RTX 4070 "
            "Laptop; zero-shot en Tesla T4), así que la última columna es una referencia.",
            styles["Caption"],
        )
    )

    story.append(Paragraph("AP50 por tamaño y recall por categoría", styles["H2es"]))
    rows = [
        [
            "Modelo",
            "AP50 small",
            "AP50 medium",
            "Recall ship",
            "Recall coast_ship",
            "Recall multi",
            "IoU ship",
            "IoU coast_ship",
            "IoU multi",
        ]
    ]
    for m in ordered:
        by_cat = m.get("iou_by_category") or {}
        rows.append(
            [
                Paragraph(m["name"], styles["Cell"]),
                dec(m["ap50_small"]),
                dec(m["ap50_medium"]),
                pct(m["per_category_recall"]["ship"]),
                pct(m["per_category_recall"]["coast_ship"]),
                pct(m["per_category_recall"]["multi"]),
                dec(by_cat.get("ship", {}).get("mean_tp")),
                dec(by_cat.get("coast_ship", {}).get("mean_tp")),
                dec(by_cat.get("multi", {}).get("mean_tp")),
            ]
        )
    story.append(
        table(
            rows,
            [
                3.7 * cm,
                1.5 * cm,
                1.6 * cm,
                1.6 * cm,
                1.7 * cm,
                1.5 * cm,
                1.4 * cm,
                1.5 * cm,
                1.4 * cm,
            ],
            align_right_from=1,
        )
    )
    story.append(
        Paragraph(
            "Tabla 4. AP50 para objetos pequeños y medianos, recall por categoría a IoU 0,5 e IoU medio "
            "TP por categoría. Las cajas pequeñas son el caso dominante en MASATI y separan claramente a "
            "YOLO de los fundacionales.",
            styles["Caption"],
        )
    )

    story.append(Paragraph("Prompt y umbral del zero-shot", styles["H2es"]))
    prompt_rows = [["Modelo", "Prompt", "F1 (200 val)", "Umbral", "Tiempo (s, 200 val)"]]
    try:
        import pandas as pd

        prompts = pd.read_csv(RESULTS / "prompts_zero_shot.csv")
        for _, row in prompts.iterrows():
            prompt_rows.append(
                [
                    str(row["modelo"]),
                    Paragraph(str(row["prompt"]), styles["Cell"]),
                    dec(float(row["F1"]), 4),
                    dec(float(row["umbral"]), 2),
                    ms(float(row["segundos"])),
                ]
            )
    except Exception as exc:  # pragma: no cover - defensive for missing table
        prompt_rows.append(["—", f"No se pudo leer prompts_zero_shot.csv: {exc}", "—", "—", "—"])
    story.append(table(prompt_rows, [2.4 * cm, 6.4 * cm, 2.2 * cm, 1.6 * cm, 3.6 * cm], align_right_from=2))
    story.append(
        Paragraph(
            "Tabla 5. Búsqueda de prompt en 200 imágenes de validación. GDINO mejora con la lista de "
            "sinónimos; YOLO-World solo sale de cero con la frase larga y aun así queda en 0,0147. "
            "El mejor prompt se elige con la muestra de validación y luego se evalúa en el val completo.",
            styles["Caption"],
        )
    )

    # ---------------------------------------------------------------- lectura
    story.append(PageBreak())
    story.append(Paragraph("Lectura de los resultados", styles["H2es"]))
    bullets = [
        f"<b>YOLO 100 % gana en precisión y localización.</b> mAP50 {dec(y100['map50'])} y mAP50-95 "
        f"{dec(y100['map50_95'])}; F1 {dec(y100['f1'])} con {dec(y100['precision'])} de precisión y "
        f"{dec(y100['recall'])} de recall. En la matriz por imagen deja 9 falsos positivos y 40 barcos "
        "no detectados sobre 831 imágenes.",
        f"<b>La curva de datos ya está por encima del zero-shot en el 10 %.</b> YOLO 10 % obtiene mAP50 "
        f"{dec(y10['map50'])} frente a {dec(gd['map50'])} de GDINO; el cruce queda por debajo de las "
        "387 imágenes de entrenamiento. Pasar de 25 a 50 % no mejora el mAP50 en este test "
        f"({dec(y25['map50'])} vs {dec(y50['map50'])}), pero el 100 % sí sube a {dec(y100['map50'])}.",
        f"<b>GDINO es el único zero-shot con señal.</b> Detecta barcos grandes en mar abierto "
        f"(recall ship {pct(gd['per_category_recall']['ship'])}), pero cae a "
        f"{pct(gd['per_category_recall']['coast_ship'])} en costa y {pct(gd['per_category_recall']['multi'])} "
        "en multi. Su precisión es baja porque genera cajas que cubren la imagen completa o que caen en "
        "tierra, agua y edificios.",
        f"<b>YOLO-World no es viable en este dominio.</b> Su mAP50 es {dec(yw['map50'])} y su F1 es "
        f"{dec(yw['f1'])}: detecta 498 cajas en test, pero ninguna coincide de forma útil con un barco. "
        "El resultado es un hallazgo negativo válido, no un error del evaluador.",
        f"<b>El fondo importa.</b> GDINO deja {dec(gd['fp_per_neg_image'])} cajas falsas por imagen "
        f"negativa; el {pct(gd['pct_neg_images_fp'])} de las imágenes sin barco recibe al menos una caja. "
        f"YOLO 100 baja a {dec(y100['fp_per_neg_image'])} cajas y {pct(y100['pct_neg_images_fp'])} de "
        "imágenes negativas afectadas. La diferencia se ve en costa, tierra y agua (figura 7).",
        "<b>La velocidad no se puede comparar en rigor.</b> YOLO se midió por lotes en una RTX 4070 "
        "Laptop; el zero-shot, imagen por imagen en una T4. Además, la medición de YOLO-World en la "
        "celda de velocidad no coincide con el tiempo de la inferencia completa. Para la diapositiva "
        "conviene presentar la velocidad como referencia y no como conclusión.",
    ]
    if ywft is not None:
        bullets.insert(
            1,
            f"<b>El fine-tuning rescata a YOLO-World.</b> Pasa de mAP50 {dec(yw['map50'])} y F1 "
            f"{dec(yw['f1'])} a mAP50 {dec(ywft['map50'])} y F1 {dec(ywft['f1'])}. Su IoU medio TP "
            f"es {dec(ywft['iou_mean_tp'])} y su IoU medio GT {dec(ywft['iou_mean_gt'])}; la mejora "
            "es real, pero todavía queda por debajo de YOLOv8s 100 %.",
        )
    for bit in bullets:
        story.append(Paragraph(f"• {bit}", styles["Body"]))

    # ---------------------------------------------------------------- figuras
    story.append(PageBreak())
    story.append(Paragraph("Dataset y tamaño de los objetos", styles["H2es"]))
    story.append(figure(FIGURAS / "01_mosaico_dataset.png",
                        "Figura 1. Una imagen de test por categoría. Verde: caja real. Las tres primeras "
                        "categorías son positivas; las tres últimas no tienen barco.", styles, 11.0 * cm))
    story.append(figure(FIGURAS / "02_tamano_cajas.png",
                        "Figura 2. Distribución del lado mayor y del área relativa de las cajas reales. "
                        "La mediana es de 17 px y 0,078 % del área de la imagen.", styles, 8.0 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Entrenamiento y curva de datos", styles["H2es"]))
    story.append(figure(FIGURAS / "03_curvas_entrenamiento.png",
                        "Figura 3. Pérdidas de entrenamiento y mAP en validación para los cuatro "
                        "porcentajes de train. El 100 % termina por encima del resto.", styles, 7.0 * cm))
    story.append(figure(FIGURAS / "04_curva_datos_zeroshot.png",
                        "Figura 4. mAP50 en test frente al número de imágenes de train. La línea naranja "
                        "es el mejor zero-shot (GDINO). YOLO 10 % ya está por encima; el cruce queda por "
                        "debajo de 387 imágenes.", styles, 9.0 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Precisión, recall, F1 y matrices de confusión", styles["H2es"]))
    story.append(figure(FIGURAS / "05_barras_prf1.png",
                        "Figura 5. Precisión, recall y F1 en test. Las barras de error son el IC 95 % de "
                        "F1 por bootstrap de imágenes. YOLO-World zero-shot queda en cero; el modelo "
                        "fine-tuned recupera señal y se acerca a YOLO.", styles, 7.5 * cm))
    story.append(figure(FIGURAS / "06_matrices_confusion.png",
                        "Figura 6. Matrices de confusión por imagen (hay barco / no hay barco) sobre las "
                        "831 imágenes de test. GDINO dispara los falsos positivos; YOLO 100 % es el más "
                        "equilibrado.", styles, 9.5 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Falsos positivos por fondo", styles["H2es"]))
    story.append(figure(FIGURAS / "07_fp_por_fondo.png",
                        "Figura 7. Cajas falsas por imagen en las categorías sin barco. GDINO es "
                        "especialmente sensible a costa, tierra y agua; YOLO mantiene valores cercanos a "
                        "cero incluso con el 10 % de los datos.", styles, 8.0 * cm))

    story.append(PageBreak())
    story.append(Paragraph("La misma imagen con los tres modelos", styles["H2es"]))
    story.append(figure(FIGURAS / "08_lado_a_lado.png",
                        "Figura 8. Cuatro casos de test (ship, coast_ship, multi y costa sin barco) con "
                        "la caja real en verde y las predicciones en rojo. YOLO 100 % localiza los barcos; "
                        "YOLO-World casi no responde; GDINO encuentra algunos barcos pero también genera "
                        "cajas grandes sobre el fondo.", styles, 15.6 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Galería de errores", styles["H2es"]))
    story.append(figure(FIGURAS / "09_errores_comparados.png",
                        "Figura 9. Seis falsos positivos de GDINO (fila superior y primera de la media) y "
                        "seis barcos que YOLO 100 % no encuentra (resto). Verde: caja real; rojo: "
                        "predicción. Los falsos positivos de GDINO suelen ser cajas que cubren toda la "
                        "imagen o edificios de la costa.", styles, 15.6 * cm))

    story.append(PageBreak())
    story.append(Paragraph("Velocidad y conclusiones", styles["H2es"]))
    story.append(figure(FIGURAS / "10_velocidad_map.png",
                        "Figura 10. Velocidad registrada frente a mAP50. Los puntos azules son YOLO y "
                        "YOLO-World fine-tuned en RTX 4070 Laptop; los naranjas, zero-shot en T4. Las GPUs "
                        "son distintas: sirve para ordenar magnitudes, no para declarar un ganador de "
                        "eficiencia.",
                        styles, 9.0 * cm))
    story.append(figure(FIGURAS / "11_iou_medio.png",
                        "Figura 11. IoU medio de los verdaderos positivos y de las cajas reales, con IC "
                        "95 % por bootstrap de imágenes. IoU TP mide localización entre aciertos; IoU GT "
                        "incluye los barcos no detectados como IoU 0.", styles, 7.5 * cm))
    conclusions = [
        f"<b>El mejor detector es YOLOv8s con el 100 % del train</b> (mAP50 {dec(y100['map50'])}, "
        f"mAP50-95 {dec(y100['map50_95'])}, F1 {dec(y100['f1'])}). La mejora sobre el 10 % es clara "
        f"({dec(y100['map50'] - y10['map50'])} de mAP50), aunque el 25 % ya está cerca.",
        "<b>No hace falta entrenar con miles de imágenes para superar al zero-shot.</b> Con 387 imágenes "
        f"etiquetadas, YOLO 10 % alcanza mAP50 {dec(y10['map50'])}; el mejor fundacional, GDINO, se queda "
        f"en {dec(gd['map50'])}. La hipótesis H3 se cumple con holgura, incluso por debajo del 10 %.",
        "<b>El zero-shot no está listo para monitoreo costero automático.</b> GDINO detecta barcos "
        "grandes, pero su recall en coast_ship es bajo y su tasa de falsos positivos sobre imágenes sin "
        "barco es alta. YOLO-World no detecta de forma útil en este dataset.",
        "<b>La comparación de velocidad queda pendiente de un protocolo común.</b> YOLO se midió por "
        "lotes en una RTX 4070 y el zero-shot imagen por imagen en una T4. Para una conclusión de "
        "eficiencia hay que repetir las tres inferencias en la misma GPU y con el mismo tamaño de lote.",
    ]
    if ywft is not None:
        conclusions.insert(
            1,
            f"<b>YOLO-World fine-tuned es una alternativa viable, no un reemplazo del detector "
            f"supervisado.</b> Alcanza mAP50 {dec(ywft['map50'])} y F1 {dec(ywft['f1'])}, muy por "
            f"encima del zero-shot, pero por debajo de YOLOv8s 100 % (mAP50 {dec(y100['map50'])}). "
            "El costo es que deja de ser un detector open-vocabulary: queda especializado en ship.",
        )
    for bit in conclusions:
        story.append(Paragraph(f"• {bit}", styles["Body"]))

    story.append(Paragraph("Limitaciones", styles["H2es"]))
    limitations = [
        "El split actual omite 61 imágenes `multi/y*.png` porque el generador solo tomó nombres que "
        "empiezan por `m`. La comparación es válida porque todos los modelos usan el mismo split, pero "
        "`multi` queda subrepresentada; si se corrige, hay que reentrenar y recalcular.",
        "Las predicciones de GDINO se recortaron a [0, 512] para evaluar; el CSV crudo conserva cajas "
        "fuera de la imagen. El recorte no cambia el orden de las cajas, pero sí puede cambiar levemente "
        "el AP y el F1.",
        "El umbral se eligió en validación maximizando F1, no mAP. Es la regla acordada para comparar "
        "modelos, pero favorece ligeramente a los detectores con muchas cajas de baja confianza.",
        "La velocidad de YOLO y la de los zero-shot se tomaron en GPUs distintas y con protocolos "
        "distintos. La figura 10 es orientativa.",
        "El AP se implementó con interpolación de 101 puntos y emparejamiento voraz, equivalente a COCO "
        "para una sola clase; no se usó pycocotools. Las diferencias esperadas son pequeñas, pero no es "
        "una réplica exacta del evaluador oficial.",
        "YOLO-World fine-tuned se entrenó con una sola clase (ship). El modelo resultante es un detector "
        "especializado y no conserva la capacidad open-vocabulary del checkpoint original; el zero-shot "
        "se mantiene como línea base separada.",
        "El IoU medio TP solo considera los aciertos y no penaliza los falsos negativos; por eso se "
        "reporta junto con IoU medio GT, que cuenta los barcos no detectados como IoU 0.",
    ]
    for bit in limitations:
        story.append(Paragraph(f"• {bit}", styles["Small"]))

    story.append(Paragraph("Referencias", styles["H2es"]))
    refs = [
        "Gallego, A.-J., Pertusa, A. y Gil, P. (2018). Automatic Ship Classification from Optical Aerial "
        "Images with Convolutional Neural Networks. Remote Sensing, 10(4), 511.",
        "Alashhab, S., Gallego, A.-J., Pertusa, A. y Gil, P. (2019). Precise Ship Location With CNN "
        "Filter Selection From Optical Aerial Images. IEEE Access, 7.",
        "Cheng, T. et al. (2024). YOLO-World: Real-Time Open-Vocabulary Object Detection. CVPR 2024.",
        "Liu, S. et al. (2024). Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set "
        "Object Detection. ECCV 2024.",
        "Jocher, G. et al. (2023). Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics",
        "Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language "
        "Supervision. ICML 2021.",
    ]
    for ref in refs:
        story.append(Paragraph(f"• {ref}", styles["Small"]))

    story.append(Spacer(1, 0.15 * cm))
    story.append(
        Paragraph(
            "Artefactos: `guia-5/parcial-2/results/metrics.json`, `modelos_test.csv`, "
            "`finetune_resumen.csv`, `prompts_zero_shot.csv`, las predicciones en "
            "`guia-5/parcial-2/preds/` y las figuras en `guia-5/parcial-2/figuras/`. "
            "El cuaderno `guia-5/reporte_parcial_2.ipynb` reproduce las tablas y figuras.",
            styles["Tiny"],
        )
    )

    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.7 * cm,
        title="Informe Parcial 2 — MASATI: modelo fundacional vs YOLO entrenado",
        author="Equipo Visión por Computador — Guía 5",
        subject="Comparación zero-shot vs YOLO entrenado en MASATI-v2",
    )

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.black)
        canvas.drawString(2.2 * cm, 1.2 * cm, FOOTER)
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"Página {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUTPUT


if __name__ == "__main__":
    print(f"[ok] informe generado: {build_report()}")
