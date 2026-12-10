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
guardados después en el navegador).

- **Fotos:** sube o arrastra imágenes; no salen del equipo.
- **Street View:** con tu propia clave de Google Maps Platform (Maps JavaScript API + Street View Static API), que queda
  solo en la memoria de la pestaña, recorres calles en el mapa y pulsas «Detectar»: el navegador pide a Google la vista
  que estás mirando, la analiza en tu GPU y mide cada bache sobre la calzada (distancia, área, diámetro, severidad y
  posición en el mapa). Los baches medidos se pueden descargar como GeoJSON. Cada detección es una solicitud a Street
  View Static API facturada a tu cuenta de Google; si la clave está restringida por sitio web, agrega este dominio
  (`*.hf.space`).

Necesita Chrome o Edge 113+ con WebGPU. Código, notebooks, resultados y el prototipo completo con servidor:
[github.com/Victor-Zavala1/bachescan](https://github.com/Victor-Zavala1/bachescan).

Autores: Víctor Leandro Zavala Culis, Edgard Ulises Pinedo Sempertegui, Lenin Vladimir Usca Huamani y Fidel Vladimir Rios Lira (FISI, Universidad Nacional Mayor de San Marcos, Lima, Perú). Artículo: *BacheScan: segmentación interactiva de baches sobre Google Maps y Street View mediante YOLO11, SAM 2.1 y geometría monocular de plano de suelo*.
