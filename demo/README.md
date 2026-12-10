---
title: BacheScan
emoji: 🕳️
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: Segmentación de baches con YOLO11m + SAM 2.1 en WebGPU
models:
  - VictorZA/bachescan-modelos
---

# BacheScan · demo en el navegador

Segmentación de baches con un detector **YOLO11m** y **SAM 2.1**, ejecutados en la GPU de quien visita la página con
ONNX Runtime Web sobre WebGPU. No hay servidor de inferencia: los modelos se descargan de
[VictorZA/bachescan-modelos](https://huggingface.co/VictorZA/bachescan-modelos) (77 MB el detector y 140 MB SAM 2.1 en FP16,
guardados después en el navegador) y las imágenes no salen del equipo.

Necesita Chrome o Edge 113+ con WebGPU. Código, notebooks, resultados y la versión completa del prototipo (mapa, Street View,
medición en metros y correcciones): [github.com/Victor-Zavala1/bachescan](https://github.com/Victor-Zavala1/bachescan).
