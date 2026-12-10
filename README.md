# BacheScan

**Segmentación interactiva de baches sobre Google Maps y Street View, con medición de su tamaño y posición.**

BacheScan detecta y segmenta baches en vistas a nivel de calle (Google Street View, fotos subidas por el usuario), estima su
diámetro y área con geometría monocular de plano de suelo, los ubica en el mapa y permite corregir los resultados para
reunir nuevos datos de entrenamiento. Ofrece YOLO11n/s/l-seg, Mask R-CNN, un ensamble de ambos y un modelo de dos etapas
(YOLO11m + SAM 2.1) entrenado también con vistas de calle públicas de seis países, además de un modo que ejecuta el modelo
de dos etapas **en la GPU del navegador con WebGPU**, sin que la imagen salga del equipo.

Proyecto del curso de Visión Artificial de la Maestría de la Facultad de Ingeniería de Sistemas e Informática,
Universidad Nacional Mayor de San Marcos (Lima, Perú). Autores: Víctor Leandro Zavala Culis, Edgard Ulises Pinedo
Sempertegui, Lenin Vladimir Usca Huamani y Fidel Vladimir Rios Lira.

Artículo: *BacheScan: segmentación interactiva de baches sobre Google Maps y Street View mediante YOLO11, SAM 2.1 y geometría monocular de plano de suelo*.

| Recurso | Enlace |
|---|---|
| Demo en el navegador (WebGPU) | <https://huggingface.co/spaces/VictorZA/bachescan> |
| Modelos entrenados | <https://huggingface.co/VictorZA/bachescan-modelos> |
| Código fuente | <https://github.com/Victor-Zavala1/bachescan> |

![Interfaz: YOLO11m + SAM 2.1 ejecutándose en el navegador con WebGPU](docs/img/interfaz_webgpu_sam.jpg)

## Contenido

1. [Cómo funciona](#cómo-funciona)
2. [Resultados](#resultados)
3. [Ejecutarlo](#ejecutarlo)
4. [Notebooks y resultados del entrenamiento](#notebooks-y-resultados-del-entrenamiento)
5. [Estructura del repositorio](#estructura-del-repositorio)
6. [Limitaciones](#limitaciones)
7. [Licencias y créditos](#licencias-y-créditos)

## Cómo funciona

![Arquitectura de BacheScan](docs/img/fig_arch2.png)

1. **Imagen.** El usuario recorre Street View en el mapa (con su propia clave de Google, que solo vive en la memoria de la
   pestaña) o sube fotos. Sin clave, el mapa es de OpenStreetMap.
2. **Segmentación.** El servidor (PyTorch) aplica el modelo elegido. Por defecto es el modelo de dos etapas
   **YOLO11m + SAM 2.1** (también se puede elegir YOLO11n/s/l-seg, Mask R-CNN o un ensamble de ambos): un detector YOLO11m a 1 024 px propone cajas y SAM 2.1, con su
   decodificador de máscaras ajustado a baches, dibuja el contorno de cada una.
3. **Medición.** Con la pose de la vista (cabeceo, rumbo, campo de visión y altura de la cámara) cada píxel del contorno se
   proyecta al plano del suelo: distancia, diámetro, área y coordenadas; la severidad se clasifica por diámetro.
4. **Mapa y correcciones.** Los baches se guardan en el mapa (GeoJSON). Cada resultado se puede marcar como correcto o
   incorrecto y se pueden dibujar los que faltan; las vistas corregidas se guardan como dataset YOLO-seg (de Street View solo
   se guardan las etiquetas y la pose, nunca la imagen de Google).
5. **Modo navegador (WebGPU).** En *Ajustes → Motor de inferencia*, el detector y SAM 2.1 exportados a ONNX corren en la GPU
   del usuario con ONNX Runtime Web; el preprocesado, el NMS y la conversión de máscara a polígono están en JavaScript.

### Modelos de una etapa frente al modelo de dos etapas

Los dos tipos de modelo analizan la **vista completa**; cambia quién dibuja el contorno.

| | Modelos de una etapa (YOLO11n/s/l-seg, Mask R-CNN, ensamble) | Modelo de dos etapas (YOLO11m + SAM 2.1) |
|---|---|---|
| Pasadas sobre la imagen | Una red, una pasada a 640 px: caja y máscara a la vez | 1) detector YOLO11m a 1 024 px → solo cajas (confianza ≥ 0,20, NMS 0,40); 2) SAM 2.1 con la imagen y esas cajas |
| Quién hace la máscara | El mismo modelo (en YOLO11-seg, prototipos de baja resolución que se amplían) | SAM: el codificador procesa la imagen una vez (1 024 × 1 024) y el decodificador da una máscara de 256 × 256 por caja |
| Si no hay detecciones | — | SAM no se ejecuta; cada caja recibe exactamente un contorno |
| Datos de entrenamiento | Solo fotos de baches con máscara (616 imágenes) | Detector: esas fotos + vistas de calle de SVRDD y RDD2022, que solo tienen cajas. SAM: codificador congelado; decodificador ajustado con las fotos con máscara |

La separación existe por los datos: los conjuntos de calle solo tienen cajas, así que el detector aprende *dónde* hay baches
con miles de vistas de calle y SAM, preentrenado para segmentar objetos en general, aporta la *forma*. Mask R-CNN tiene
internamente dos etapas (propuestas y cabeza de máscara), pero es una sola red entrenada solo con las fotos.

El resto no cambia con el modelo: el zoom virtual (sub-vistas 2×2 / 3×3) aplica el modelo completo en cada sub-vista, y la
medición en metros se calcula sobre la máscara final, venga de YOLO11-seg, de Mask R-CNN o de SAM. En la demo del navegador,
sin «Contorno con SAM 2.1» solo corre el detector y la medición usa la caja entera (más gruesa).

## Resultados

### Comparación de arquitecturas

Siete arquitecturas entrenadas en igualdad de condiciones (A100, dos semillas) sobre un conjunto público de fotos de baches
re-partido por fotografía de origen, porque la partición original tenía fuga de datos (las mismas fotos aumentadas en
entrenamiento y prueba). Partición de prueba, métricas de máscara, media ± desviación estándar:

| Modelo | Parám. (M) | mAP50 | mAP50:95 | P | R | F1 | ms/img |
|---|---|---|---|---|---|---|---|
| YOLOv8n-seg | 3,3 | 0,376 ± 0,015 | 0,176 ± 0,000 | 0,508 | 0,449 | 0,476 ± 0,013 | 14,6 |
| YOLO11n-seg | 2,8 | 0,398 ± 0,000 | 0,197 ± 0,006 | 0,495 | 0,449 | 0,471 ± 0,022 | 16,6 |
| YOLO11s-seg | 10,1 | 0,386 ± 0,015 | 0,184 ± 0,003 | 0,541 | 0,412 | 0,468 ± 0,034 | 16,1 |
| YOLO11m-seg | 22,4 | 0,375 ± 0,020 | 0,172 ± 0,013 | 0,578 | 0,434 | 0,495 ± 0,057 | 18,2 |
| YOLO11l-seg | 27,6 | 0,419 ± 0,014 | 0,200 ± 0,013 | 0,516 | 0,438 | 0,473 ± 0,011 | 25,9 |
| Mask R-CNN R50-FPN | 43,9 | **0,481 ± 0,045** | **0,242 ± 0,002** | 0,623 | 0,485 | **0,543 ± 0,015** | 33,7 |
| Mask R-CNN R50-FPN v2 | 45,9 | 0,445 ± 0,007 | 0,227 ± 0,003 | 0,612 | 0,482 | 0,539 ± 0,034 | 36,4 |

![Comparación de arquitecturas](docs/img/fig_comparacion_modelos.png)

### Modelo de dos etapas en vistas de calle

El detector se entrenó con nuestras fotos más **SVRDD** (vistas de Baidu en Pekín) y **RDD2022** (Japón, India, República
Checa, Noruega, EE. UU. y China): 8 362 imágenes de entrenamiento, con imágenes sin bache como negativos. Prueba de calle de
868 vistas (795 baches), métricas de caja; el umbral y el IoU del NMS se eligieron en una validación de calle aparte:

| Detector | P | R | F1 | AP50 | AP50:95 |
|---|---|---|---|---|---|
| YOLO11n-seg (prototipo) | 0,091 | 0,059 | 0,072 | 0,012 | 0,004 |
| Detector v1 (YOLO11m 640 px, sin RDD2022) | 0,285 | 0,166 | 0,210 | 0,104 | 0,034 |
| YOLO11m 640 px | 0,645 | 0,521 | 0,576 | 0,534 | 0,242 |
| YOLO11l 1 024 px | 0,712 | 0,507 | 0,592 | 0,569 | 0,266 |
| **YOLO11m 1 024 px, NMS 0,40 (elegido)** | **0,715** | **0,551** | **0,622** | **0,583** | 0,272 |

![Detectores en vistas de calle y barrido del IoU del NMS](docs/img/fig_yolo_sam.png)

TTA, inferencia por recortes, fusión de cajas con Mask R-CNN y pseudoetiquetado no mejoraron en validación y se descartaron.
Bajar el IoU del NMS de 0,7 (valor por defecto de Ultralytics) a 0,40 sumó +0,030 de F1 [IC 95 %: +0,018; +0,043].

### Latencia por vista

Medida con [`training/latencia_modelos.py`](training/latencia_modelos.py) (40 imágenes de prueba a 640 × 640;
segmentación + máscaras + medición):

| Modelo | GPU RTX 3060 (mediana · P90) | CPU (mediana) |
|---|---|---|
| YOLO11n-seg | 14,7 ms · 21,0 ms | 36 ms |
| YOLO11m + SAM 2.1 (por defecto) | 107,9 ms · 127,6 ms | 2 072 ms |
| YOLO11m + YOLO11n-seg | 78,1 ms · 1 720 ms | 421 ms |
| YOLO11m + YOLO11s-seg | 64,2 ms · 895 ms | 455 ms |
| YOLO11m + YOLO11l-seg | 65,8 ms · 587 ms | 627 ms |
| YOLO11m + Mask R-CNN | 100,2 ms · 310 ms | 905 ms |

El modelo de dos etapas es el que encuentra baches en vistas de calle (F1 0,622 frente a 0,072), pero sin GPU tarda unos
2 s por vista; en un servidor sin GPU conviene usar el modo navegador (WebGPU) o elegir YOLO11n-seg
(`POTHOLE_SEG_MODEL=yolo11n` en `.env`).

### Contornos en nuestra partición de prueba

101 fotos, 274 baches, métricas de máscara, cada modelo en su umbral validado (RTX 3060):

| Modelo | P | R | F1 | AP50:95 | ms/img |
|---|---|---|---|---|---|
| YOLO11n-seg | 0,561 | 0,438 | 0,492 | 0,170 | 49 |
| Mask R-CNN R50-FPN | 0,638 | 0,438 | 0,519 | 0,237 | 57 |
| Ensamble YOLO11n-seg + Mask R-CNN | 0,712 | 0,423 | 0,531 | 0,218 | 74 |
| YOLO11m + SAM 2.1 (servidor, PyTorch) | 0,550 | 0,522 | 0,536 | 0,201 | 111 |
| YOLO11m + SAM 2.1 (navegador, WebGPU FP16) | 0,557 | 0,536 | 0,546 | 0,200 | ~590 |
| YOLO11m + YOLO11n-seg | 0,362 | 0,343 | 0,352 | 0,068 | 480 |
| YOLO11m + YOLO11s-seg | 0,438 | 0,416 | 0,427 | 0,089 | 285 |
| YOLO11m + YOLO11l-seg | 0,454 | 0,431 | 0,442 | 0,092 | 262 |
| YOLO11m + Mask R-CNN | 0,481 | 0,456 | 0,468 | 0,112 | 195 |

En estas fotos cercanas ninguna diferencia de F1 es significativa (bootstrap pareado de imágenes, 2 000 remuestreos). En el
navegador, 259 de 264 detecciones coinciden con las de PyTorch y sus máscaras tienen un IoU medio de 0,970.

Las cuatro últimas filas usan el **mismo detector YOLO11m con los modelos de una etapa en lugar de SAM**
([`inference/det_crop.py`](inference/det_crop.py), modelos `det_*` en la interfaz): el modelo de máscaras se aplica a un
recorte alrededor de cada caja (25 % de margen) y el contorno es la instancia que mejor coincide con la caja; si ninguna
supera un IoU de 0,10, queda la caja. Las cajas son las del detector, así que en vistas de calle el F1 de caja es el mismo
(0,622). Aun así los contornos empeoran frente a SAM en las cuatro variantes (p. ej. Mask R-CNN −0,067 de F1, IC 95 %
[−0,123; −0,025]): entrenados solo con fotos cercanas, estos modelos no reconocen el bache en muchos recortes, mientras que
SAM siempre devuelve una máscara ajustada a la caja. Además, su latencia en GPU tiene colas largas porque los recortes
cambian de tamaño. Reproducible con [`training/evaluar_detector_mascaras.py`](training/evaluar_detector_mascaras.py).

## Ejecutarlo

### Demo en el navegador (Hugging Face Space estático)

**Pruébala en <https://huggingface.co/spaces/VictorZA/bachescan>.** La carpeta [`demo/`](demo/) es una página estática que ejecuta el detector YOLO11m y SAM 2.1 **en la GPU de quien la
visita** (ONNX Runtime Web + WebGPU), sin servidor de inferencia: descarga los ONNX de
[VictorZA/bachescan-modelos](https://huggingface.co/VictorZA/bachescan-modelos) (77 MB + 140 MB la primera vez; después
quedan en la caché del navegador). Necesita Chrome o Edge 113+. Tiene dos modos:

- **Fotos:** subir o arrastrar imágenes, que no salen del equipo.
- **Street View:** con la clave de Google Maps Platform del visitante (solo en la memoria de la pestaña), el navegador pide
  a Street View Static API la vista que se está mirando, la analiza en WebGPU y mide cada bache sobre la calzada con la
  misma geometría del servidor ([`demo/geo.js`](demo/geo.js), traducción de `inference/streetview_segmenter.py`; da los
  mismos valores en 40 máscaras de prueba). Los baches quedan en el mapa y se descargan como GeoJSON.

Respecto al prototipo completo no tiene el zoom virtual (sub-vistas 2×2 / 3×3), el filtro de calzada, los modelos del
servidor ni las correcciones guardadas. En una RTX 3060 analiza una imagen en ~0,6 s.

Para probarla en local: `python -m http.server 8090 --directory demo` y abre <http://localhost:8090>. Se publica como
Space estático (gratuito) subiendo solo esa carpeta:

```bash
hf repo create VictorZA/bachescan --repo-type space --space_sdk static
python -c "from huggingface_hub import HfApi; HfApi().upload_folder(repo_id='VictorZA/bachescan', repo_type='space', folder_path='demo', delete_patterns=['style.css'])"
```

`demo/webgpu.js` es una copia de `web/webgpu.js` (una prueba verifica que sean iguales).

![Demo estática con YOLO11m + SAM 2.1 en WebGPU](docs/img/demo_webgpu.jpg)

### Con Docker

Requisitos: Docker (Docker Desktop en Windows y macOS). Los pesos (~1,2 GB) no están en este repositorio: se descargan del
repositorio de modelos de Hugging Face al construir la imagen, o antes con `python scripts/descargar_modelos.py`.

```bash
git clone https://github.com/Victor-Zavala1/bachescan.git
cd bachescan
export BACHESCAN_MODELS_REPO=VictorZA/bachescan-modelos          # PowerShell: $env:BACHESCAN_MODELS_REPO = "VictorZA/bachescan-modelos"
docker compose up --build -d                                        # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build -d   # GPU NVIDIA (CUDA 12.6)
```

Abre <http://localhost:8000/app/>. Para detenerlo, `docker compose down` (los baches guardados se conservan en el volumen
`bachescan_data`; `docker compose down -v` los borra). El puerto solo escucha en `127.0.0.1`: para publicarlo en un servidor,
pon delante un proxy inverso con HTTPS (WebGPU exige HTTPS fuera de `localhost`) y autenticación.

### Sin Docker

```bash
python -m venv .venv && source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # o /whl/cpu
pip install -r requirements.txt
python scripts/descargar_modelos.py --repo VictorZA/bachescan-modelos
uvicorn main:app --port 8000
python -m pytest tests -q
```

### Claves de Google (opcionales)

Sin claves funciona con OpenStreetMap y fotos subidas. Para usar Google Maps y Street View, escribe tus claves en
*Ajustes* (quedan solo en la memoria de la pestaña) o, en tu propio servidor, copia `.env.example` como `.env`. **No subas
`.env` a ningún repositorio** y restringe la clave del navegador a tu dominio en Google Cloud.

## Notebooks y resultados del entrenamiento

Los notebooks se pueden leer sin ejecutar nada: guardan las salidas de las corridas originales.

| Notebook | Contenido |
|---|---|
| [`notebooks/BacheScan_entrenamiento.ipynb`](notebooks/BacheScan_entrenamiento.ipynb) | Datos, fuga de datos y nueva partición, entrenamiento de YOLO11n/s-seg, control con fuga, latencia, geometría de medición y la sección 10: modelo de dos etapas (datos de SVRDD y RDD2022, curvas del detector y de SAM, vistas de calle, barrido del NMS, contornos y ejecución en el navegador) |
| [`notebooks/BacheScan_comparacion_modelos.ipynb`](notebooks/BacheScan_comparacion_modelos.ipynb) | Comparación de YOLOv8n, YOLO11 n/s/m/l y Mask R-CNN v1/v2 con dos semillas (A100 de 40 GB) |

| Carpeta | Contenido |
|---|---|
| `resultados/entrenamiento/` | métricas de prueba, control con fuga, robustez, geometría y curvas de YOLO11n/s-seg |
| `resultados/comparacion/` | tablas por modelo y por semilla, y figuras de la comparación |
| `resultados/detector_v2/` | composición de datos, curvas por época, evaluación en vistas de calle, barridos del NMS, contornos y WebGPU |
| `resultados/yolo_sam/` | selección del detector, ajuste de SAM 2.1 y evaluación del modelo de dos etapas (versión 1) |

**Reproducir el entrenamiento** (no hace falta para usar el prototipo): `training/bachescan_train.py` (YOLO11-seg, GPU
local), `training/modal_comparacion.py`, `training/modal_yolo_sam.py` y `training/modal_detector_v2.py` (A100 en
[Modal](https://modal.com)). SVRDD y RDD2022 se descargan de sus fuentes oficiales y deben respetar sus términos. La
evaluación y la exportación están en `training/evaluar_*.py`, `training/nms_sweep.py` y `training/exportar_sam_onnx.py`.

## Estructura del repositorio

```
├── main.py                  servidor FastAPI (API, interfaz web y modelos ONNX)
├── api/                     rutas: segmentación, Street View, correcciones, WebGPU
├── inference/               modelos (YOLO-seg, Mask R-CNN, ensamble, YOLO11m + SAM 2.1), geometría y filtros
├── geospatial/              proyección al suelo, agrupación (DBSCAN) e índice de daño
├── ingestion/               cliente de Street View y muestreo de calles de OpenStreetMap
├── web/                     interfaz (Leaflet / Google Maps) e inferencia en el navegador (webgpu.js)
├── demo/                    demo estática WebGPU: fotos y Street View (Space de Hugging Face)
├── models/                  pesos (se descargan; ver models/README.md)
├── training/                entrenamiento, evaluación y exportación
├── notebooks/               notebooks con sus resultados
├── resultados/              métricas (JSON, CSV) y figuras
├── scripts/                 descargar_modelos.py
├── tests/                   pruebas (pytest)
├── docs/img/                figuras de este README
├── Dockerfile, docker-compose*.yml
└── LICENSE                  AGPL-3.0
```

## Limitaciones

- **Sin evaluación en el dominio de uso.** Las métricas son de fotos públicas y de vistas de calle de Pekín y otros seis
  países, que comparten origen con los datos de entrenamiento. No se ha medido con Google Street View de Lima; para ello
  están `training/mapillary_lima.py`, `training/etiquetar.py` y `training/evaluar_lima.py`.
- **Medición aproximada.** Supone suelo plano y una pose conocida; la profundidad no es observable y la severidad se
  aproxima por diámetro.
- **Sin autenticación.** El prototipo no tiene usuarios; no lo publiques sin un proxy con autenticación.

## Licencias y créditos

- Código y pesos: **AGPL-3.0** (ver `LICENSE`), porque usan [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
  (AGPL-3.0).
- [SAM 2.1](https://github.com/facebookresearch/sam2) (Apache-2.0), [ONNX Runtime Web](https://onnxruntime.ai) (MIT),
  [Leaflet](https://leafletjs.com) (BSD-2-Clause), mapas de © colaboradores de OpenStreetMap.
- Datos: conjunto de segmentación de baches
  ([manot/pothole-segmentation](https://huggingface.co/datasets/manot/pothole-segmentation)); **SVRDD** — M. Ren et al.,
  “An annotated street view image dataset for automated road damage detection,” *Scientific Data* 11, 407 (2024),
  doi:10.1038/s41597-024-03263-7; **RDD2022** — D. Arya et al., “RDD2022: A multi-national image dataset for automatic road
  damage detection,” *Geoscience Data Journal* (2024), doi:10.1002/gdj3.260. Las imágenes de estos conjuntos no se
  redistribuyen.
- Google Maps y Street View se usan con la clave de cada usuario y según los términos de Google; el prototipo no guarda
  imágenes de Google.

Si usas este trabajo, cita: V. L. Zavala Culis, E. U. Pinedo Sempertegui, L. V. Usca Huamani y F. V. Rios Lira, *BacheScan: segmentación interactiva de baches sobre Google Maps y Street View mediante YOLO11, SAM 2.1 y geometría monocular de plano de suelo*, Universidad Nacional Mayor de San Marcos, 2026. Código: <https://github.com/Victor-Zavala1/bachescan>.
