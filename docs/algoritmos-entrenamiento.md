# Algoritmos de entrenamiento

Los dos modelos de VACCA Vision se entrenaron con aprendizaje supervisado y
transferencia de aprendizaje. En las corridas servidas, el optimizador efectivo
fue AdamW y la agenda de tasa de aprendizaje fue coseno.

## Camino rápido

| Modelo | Tarea | Arquitectura | Método | Pérdida | Optimizador | Agenda LR |
|---|---|---|---|---|---|---|
| Detector Fase 1 | Detección de bovinos | YOLO26n (Ultralytics) | Ajuste fino de `yolo26n.pt` | Compuesta: caja + clase + L1 | AdamW, vía `optimizer: auto` | Coseno, 2 épocas de calentamiento |
| BCS 1..5 | Regresión ordinal | ResNet18 + cabeza CORAL | Ajuste fino de ImageNet `IMAGENET1K_V1` | CORAL: BCE con logits sobre 4 umbrales acumulativos | AdamW, único admitido | Coseno, 2 épocas de calentamiento |

Ninguno de los dos usa SGD, MuSGD ni entropía cruzada de cinco clases.

## Validación local del descriptor YOLO

El entrenador admite **sólo detección**. En una corrida normal, `scripts/train.py`
carga el `data.yaml` con `yaml.safe_load` y valida un esquema declarativo antes de
construir `YOLO`. Se permiten `train`, `val` (o su alias `validation`) y
`test`/`minival` opcionales; cada split puede ser un directorio local, una lista de
directorios o un manifiesto `.txt` con rutas locales existentes. Las líneas `./...`
de un manifiesto se resuelven desde el propio manifiesto. Si se omite `path`, la
raíz es el directorio del `data.yaml`; un `path` relativo explícito se resuelve
desde el directorio de trabajo y debe existir allí. No se busca una raíz
alternativa en el directorio del YAML ni en la caché global de datasets.

El descriptor debe declarar `names` o `nc`, y ambos deben concordar cuando estén
presentes. Se rechazan splits ausentes, rutas remotas, claves no admitidas y el
campo `download` (también dentro de metadatos), en lugar de delegar hooks o
descargas de datos a Ultralytics. Prepare el conjunto localmente. Esta comprobación
valida estructura y existencia de rutas, no el contenido de imágenes, la calidad
de etiquetas ni la procedencia del conjunto.

En `--resume`, `YOLO` primero carga el checkpoint confiable y Ultralytics restaura
sus argumentos de corrida. El entrenador de detección vuelve a validar entonces
que la tarea efectiva sea `detect` y que el `data.yaml` restaurado cumpla el esquema,
antes de que el cargador de datasets lo abra. Así se cubre un descriptor efectivo
distinto del configurado, sin redirigir otras tareas a `DetectionTrainer`.

Este control no autentica, firma ni valida la procedencia de pesos o checkpoints.
`pretrained` y `--resume` deben provenir de una fuente confiable del operador; un
peso `pretrained` ausente aún puede activar el comportamiento de resolución de
Ultralytics existente. La política de confianza de modelos (TD07) sigue pendiente;
no se infiere ninguna garantía para checkpoints no confiables.

## Detector YOLO26n

El detector servido es el ajuste fino `combined-v2` de
`scripts/train.py` con `configs/training_combined_v2.yaml`.

| Tema | Decisión |
|---|---|
| Marco | Ultralytics YOLO, tarea `detect` |
| Punto de partida | Pesos preentrenados `models/checkpoints/yolo26n.pt` |
| Optimizador configurado | `auto` |
| Optimizador efectivo | AdamW |
| Pérdidas observadas | `train/box_loss`, `train/cls_loss`, `train/l1_loss` |
| Precisión mixta | AMP activado |
| Configuración | 15 épocas, lote 16, imagen 640, `lr0` configurado 0.001 (ignorado por `auto`) |

Ultralytics 8.4.115 elige el optimizador de `auto` según el número de iteraciones:
MuSGD si hay más de 10 000; AdamW si hay 10 000 o menos. La fórmula es
`ceil(n_train / max(batch, nbs)) * epochs` con `nbs = 64`. En `combined-v2` eso da
`ceil(14791 / 64) * 15 = 3480`, por debajo del umbral. La curva de LR de la corrida
alcanza ~0.002, coherente con AdamW y no con MuSGD (`lr = 0.01`).

La misma regla aplica a `combined-finetune`: menos imágenes y 12 épocas, también AdamW.

## BCS ResNet18 + CORAL

El candidato experimental se entrenó con `scripts/train_bcs_ordinal.py` y
`configs/training_bcs_category.yaml`. CORAL (Consistent Rank Logits) convierte las
cinco categorías en cuatro tareas binarias acumulativas `P(y > k)` y exige umbrales
monótonos. No hay una rama de clasificación softmax ni de regresión continua.

| Tema | Decisión |
|---|---|
| Espina dorsal | ResNet18 de torchvision |
| Cabeza | `CORALHead`: un peso compartido y sesgos estrictamente crecientes |
| Pérdida | `binary_cross_entropy_with_logits` sumada sobre los 4 umbrales |
| Actualización | Retropropagación: `zero_grad` → `backward` → `AdamW.step` |
| Optimizador | `torch.optim.AdamW`, `lr=0.0003`, `weight_decay=0.0001` |
| Agenda | Coseno con 2 épocas de calentamiento lineal |
| Selección | `best.pt` por MAE de validación; TEST se evalúa una sola vez |

El entrenador rechaza cualquier optimizador distinto de AdamW. El ciclo de una época
está en `_train_epoch`; la pérdida está en `src/vacca_bcs/model.py`.

### Extensiones configurables (pipeline ROI v2)

El pipeline ROI v2 (`configs/training_bcs_category_roi.yaml`) conserva ResNet18 + CORAL y
habilita mejoras opt-in manteniendo compatibilidad total con corridas y checkpoints v1:

| Componente | Archivo | Opción / comportamiento |
| --- | --- | --- |
| Entrada ROI | `src/vacca_bcs/roi.py` | Recorte por caja XML (`--roi-mode xml_bbox --roi-margin 0.10`) en `bcs-category-snapshot-v2`, con paridad de recorte por YOLO (o `bbox` persistido en tracking de video) en inferencia |
| Función de pérdida | `src/vacca_bcs/model.py` | `loss_reduction` (`sum` \| `mean`) y `class_weighting` (`none` \| `inverse_freq` \| `sqrt_inverse`) en `coral_loss` y `compute_class_weights` |
| Regularización y aumentación | `src/vacca_bcs/dataset.py` | `dropout` opcional antes de `CORALHead` (sin alterar claves del `state_dict`) y perfil `field_chute` (`RandomHorizontalFlip`, `RandomAffine`, `ColorJitter` ampliado, `GaussianBlur`, `RandomErasing`) |
| Selección y calibración | `src/vacca_bcs/calibration.py` | `selection_metric` (`val_ordinal_mae` \| `val_macro_f1` \| `val_gate_composite`) y calibración determinista por ascenso por coordenadas de los 4 umbrales sobre validación (`calibrate_coral_thresholds`) |

Los checkpoints generados desde instantáneas v2 usan el esquema
`bcs-category-coral-checkpoint-v2`, que fija `input_preprocessing` y, si se calibró,
`decision_thresholds` para replicar en inferencia la misma geometría y decisión de clase.

## Evidencia

| Afirmación | Fuente |
|---|---|
| YOLO: `optimizer: auto`, coseno, AMP, pérdidas box/cls/L1 | `outputs/training/combined-v2-finetune/args.yaml` y `results.csv` |
| YOLO: LR ~0.002, no 0.01 | `outputs/training/combined-v2-finetune/results.csv` |
| BCS v1: AdamW + coseno + CORAL | `configs/training_bcs_category.yaml`, `reports/bcs-category-baseline-2026-09-04.md` |
| BCS: pérdida y cabeza ordinal | `src/vacca_bcs/model.py` |
| BCS v2: ROI, aumentación `field_chute`, balanceo y calibración | `configs/training_bcs_category_roi.yaml`, `src/vacca_bcs/roi.py`, `src/vacca_bcs/calibration.py` |

## Siguiente paso

Para repetir una corrida, use [Re-entrenar el modelo](../README.md#re-entrenar-el-modelo)
(YOLO) o la [guía operativa BCS](bcs-training-runbook.md).
