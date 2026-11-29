# Practica deteccion de objetos - pills-sxdht

Dataset `Francesco/pills-sxdht` de Hugging Face, con 7 clases: `Cipro 500`, `Ibuphil Cold 400-60`, `Xyzall 5mg`, `blue`, `pink`, `red` y `white`.
Quitamos `pills` (no tiene cajas) e `Ibuphil 600 mg` (solo sale en la imagen 12 de train y la 61 de test, que quitamos enteras).

`mapviz.py` (el del profesor) esta en la raiz y lo usamos los dos detectores para calcular el mAP y el TIDE.

En todo el repositorio las imagenes se identifican por su `image_id` de Hugging Face (por ejemplo, "imagen 80 de test"), asi que los numeros coinciden entre los notebooks de los dos modelos.

Criterio comun: **todas las decisiones se toman en validacion** (45 imagenes, 47 pastillas) y **test solo se usa para informar** (89 imagenes, 97 pastillas). La metrica principal es mAP@0.5:0.95.

| carpeta | contenido |
|---|---|
| `analisis_dataset.ipynb` | analisis exploratorio del dataset |
| `yolov10/` | YOLOv10-S: baseline y mejoras |
| `faster_rcnn/` | Faster R-CNN v2: baseline y 3 mejoras |
| `comparacion/` | comparacion de los dos modelos y ensemble |
| `docs/` | guion de la practica y figuras de la presentacion |

## Analisis del dataset (`analisis_dataset.ipynb`)

Analisis exploratorio comun a los dos detectores: cajas por clase, tamaño de las cajas (criterio de COCO), pastillas por imagen, un ejemplo de cada clase y los retos visuales del dataset. No entrena nada: se ejecuta en local en CPU en menos de un minuto (`pip install datasets pandas matplotlib`). Guarda las figuras de la presentacion en `docs/figuras_presentacion/`.

## YOLOv10-S (carpeta `yolov10/`)

| notebook | que hace | donde |
|---|---|---|
| `baseline_yolov10.ipynb` | fine-tuning de `yolov10s.pt` con todo por defecto, evaluacion en test y TIDE | Colab, GPU T4 |
| `mejoras_yolov10.ipynb` | mejoras E1-E5, TTA, modelo final, test, TIDE antes y despues y conclusiones | Kaggle, GPU T4 |

### Como ejecutarlo

1. **Baseline**: abrir `baseline_yolov10.ipynb` en Colab con GPU T4, subir `mapviz.py` y ejecutar todo (unos 15 min). El dataset se descarga solo y se pasa a formato YOLO. El modelo queda en `runs/detect/yolov10s_baseline/weights/best.pt`.
2. **Mejoras**: en Kaggle con GPU T4, subir como dataset `mapviz.py` y el `best.pt` del baseline y ejecutar todo `mejoras_yolov10.ipynb` (unas 2 h). Al final se crea `runs_mejoras.zip` con los entrenamientos, que se descarga desde Output.

Usamos `seed=0`. En GPU puede salir algo distinto entre ejecuciones.
Para comparar (entre experimentos y con Faster R-CNN) usamos siempre el mAP de `mapviz.py` con score minimo 0.05, no el de ultralytics.

### Resultados

Lo que guarda ultralytics en `runs/` lo copiamos a `yolov10/resultados/` (no se sube a git):
- `baseline/` y `e1_epochs200/`: `best.pt` y curvas de entrenamiento (`results.png`, `results.csv`)
- `e2_box10_dfl2/`, `e3_imgsz960/`, `e5_todo/`: curvas de entrenamiento
- `baseline_test/`: curva PR y matriz de confusion del baseline en test

mAP50-95 con `mapviz`:

| modelo | val | test |
|---|---|---|
| baseline | 0.905 | 0.906 |
| final (E1 + TTA) | 0.946 | 0.902 |

En val el final gana, pero en test se queda igual que el baseline. La explicacion esta en las conclusiones de `mejoras_yolov10.ipynb`.

## Faster R-CNN v2 (carpeta `faster_rcnn/`)

Faster R-CNN v2 de torchvision (ResNet-50 + FPN, pesos `COCO_V1`) con una cabeza nueva de 7 clases + fondo. Cada notebook cambia una sola cosa respecto al anterior:

| notebook | que hace | donde |
|---|---|---|
| `baseline-faster-r-cnn-v2.ipynb` | fine-tuning con todo por defecto: SGD con lr 0.005 constante, 15 epocas, sin aumento de datos. Define todo el pipeline en linea | Kaggle, GPU T4 |
| `mejora01-cosine-faster-r-cnn-v2.ipynb` | warmup de 1 epoca + coseno hasta 0, 30 epocas | Kaggle, GPU T4 |
| `mejora02-augmentation-faster-r-cnn-v2.ipynb` | lo mismo que la mejora 1 + aumento de datos (volteos, giros de 90°, escala/traslacion y color suaves) | Kaggle, GPU T4 |
| `mejora03-tta-faster-r-cnn-v2.ipynb` | sin reentrenar: TTA con el modelo de la mejora 2 (4 volteos) y fusion de cajas con WBF. Vistas y fusion elegidas en validacion | Kaggle, GPU T4 (o CPU) |

`common.py` tiene el mismo codigo del baseline (datos, limpieza de clases, entrenamiento, evaluacion, TIDE, WBF/NMS) para que las mejoras solo contengan lo que cambia. Cada notebook tiene al final sus conclusiones.

### Como ejecutarlo

1. Los notebooks se ejecutan con `faster_rcnn/` como directorio de trabajo. En Kaggle o Colab, `common.py` y `mapviz.py` se descargan solos del repositorio si no estan, y el dataset se descarga de Hugging Face.
2. En orden: baseline (unos 40 min en una T4), mejora 1 (unos 80 min) y mejora 2 (unos 80 min). Las mejoras 1 y 2 se comparan con los `.json` de los experimentos anteriores, que estan en el repositorio, asi que no hace falta volver a ejecutar los anteriores.
3. La mejora 3 necesita los pesos de la mejora 2 (`best_model.pth`, 170 MB, no esta en git). En local los busca en `resultados/mejora02_augmentation_fasterrcnn/`; en Kaggle hay que añadir como Input la salida del notebook de la mejora 2 (*Add Input -> Your Work -> Notebooks*). Como no entrena, tambien se puede ejecutar en CPU.

Usamos `SEED = 42`. En GPU puede salir algo distinto entre ejecuciones (algunas operaciones de torchvision no son deterministas).

### Resultados

Cada experimento guarda en `faster_rcnn/resultados/<experimento>/`: `results.json` (metricas y configuracion; en el baseline `baseline_results.json`), `history.json` (curvas por epoca), `tide.json` y `preds_valid.json` / `preds_test.json` (predicciones, que usan la TTA y el ensemble). Los pesos y las figuras se generan al ejecutar pero no se suben a git.

mAP@0.5:0.95 (pycocotools via torchmetrics; con `mapviz` sale lo mismo con diferencias de ±0.001):

| modelo | val | test | inferencia (T4) | entrenamiento (T4) |
|---|---|---|---|---|
| baseline | 0.881 | 0.840 | 175 ms | 39 min |
| mejora 1: warmup + coseno, 30 epocas | 0.918 | 0.867 | 174 ms | 78 min |
| mejora 2: + aumento de datos | 0.919 | 0.886 | 179 ms | 82 min |
| **mejora 3: mejora 2 + TTA (4 volteos + WBF)** | **0.940** | **0.905** | 698 ms | (el de la mejora 2) |

Casi toda la ganancia esta en ajustar mejor las cajas: mAP@0.5 ya era 0.98 en el baseline. Lo que queda son falsos positivos sobre fondos parecidos a pastillas (imagen 86 de test) y errores de anotacion (imagen 80 de test, una pastilla anotada dos veces).

## Comparacion y ensemble (carpeta `comparacion/`)

`comparacion-ensemble.ipynb` compara el mejor modelo de cada uno (YOLOv10-S E1 + TTA y Faster R-CNN mejora 3) y prueba a combinarlos con WBF. Usa las predicciones de Faster R-CNN guardadas por la mejora 3 y calcula las de YOLO con `yolov10/resultados/e1_epochs200/best.pt` (no esta en git; sale de `runs_mejoras.zip`, en `runs/detect/e1_epochs200/weights/best.pt`). Se ejecuta en local en CPU en unos minutos (`pip install ultralytics==8.4.219 ensemble_boxes datasets`). Todas las metricas se calculan con `mapviz` (por eso Faster R-CNN sale 0.904 en test, frente al 0.905 de pycocotools).

| | Faster R-CNN v2 | YOLOv10-S | ensemble (WBF) |
|---|---|---|---|
| val mAP@0.5:0.95 (decision) | 0.940 | **0.946** | 0.937 |
| test mAP@0.5:0.95 | 0.904 | 0.902 | 0.921 |
| inferencia (T4, con TTA) | 698 ms | **27 ms** | 724 ms |
| parametros (al predecir) | 43.3 M | **7.2 M** | 50.5 M |
| entrenamiento (T4) | 82 min | **19 min** | - |

- **Los dos modelos tienen la misma precision** (menos de 1 punto, y cambia de signo entre val y test), pero fallan distinto: Faster R-CNN da falsos positivos sobre el fondo y YOLO confunde clases.
- **El ensemble no se adopta**: en validacion no mejora a YOLO solo con ningun reparto de pesos, y cuesta 27 veces mas. En test (informativo) habria ganado +1.8.
- **Elegimos YOLOv10-S**: la misma precision con una fraccion del coste.

