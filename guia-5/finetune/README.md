# Fine-tuning de YOLO-World

Este directorio contiene el fine-tuning de `yolov8s-worldv2.pt` sobre MASATI-v2
para la clase `ship`. Grounding DINO no se entrena: se mantiene como baseline
zero-shot.

## Requisitos

```powershell
.venv/Scripts/python.exe -m pip install -r guia-5/finetune/requirements-finetune.txt
```

## Ejecucion

```powershell
.venv/Scripts/python.exe guia-5/finetune/train_yoloworld.py
```

El script:

1. crea `parcial-2/data/yolo/data_ft.yaml` sin rutas absolutas;
2. entrena 50 epocas con `patience=10` (early stopping de Ultralytics);
3. guarda el mejor checkpoint en
   `parcial-2/results/finetune/yoloworld_ft/weights/best.pt`;
4. exporta `preds/yoloworld_ft_val.csv` y `preds/yoloworld_ft_test.csv` con
   `conf=0.01`;
5. escribe `results/finetune_resumen.csv`;
6. ejecuta `guia-5/evaluar_parcial_2.py`.

## Salidas

- `parcial-2/results/finetune_resumen.csv`: metadatos del modelo fine-tuneado.
- `parcial-2/results/metrics.json` y `modelos_test.csv`: incluyen IoU medio TP,
  IoU medio GT y sus intervalos de confianza.
- `parcial-2/figuras/11_iou_medio.png`: comparacion de IoU entre modelos.
- `parcial-2/preds/yoloworld_ft_{val,test}.csv`: predicciones para el evaluador.

## IoU

- `iou_mean_tp`: promedio del IoU de los verdaderos positivos al umbral de
  confianza elegido en validacion.
- `iou_mean_gt`: para cada caja real, maximo IoU con alguna prediccion; los
  falsos negativos cuentan como 0.

El modelo fine-tuneado es un detector especializado en `ship`; no conserva la
capacidad open-vocabulary del checkpoint original. El zero-shot se mantiene como
linea base separada.

## Resultado de la corrida

- 50 epocas ejecutadas; mejor epoca: 47 (early stopping configurado con
  `patience=10`, no llego a activarse).
- Test: F1 0.736, mAP50 0.767, mAP50-95 0.368.
- IoU medio TP 0.733; IoU medio GT 0.535.
- Peso final: `yoloworld_ft/weights/best.pt` (~25.8 MB).
