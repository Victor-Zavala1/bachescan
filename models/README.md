---
license: agpl-3.0
language:
  - es
tags:
  - pothole
  - road-damage
  - instance-segmentation
  - object-detection
  - yolo11
  - sam2
  - street-view
  - onnx
  - webgpu
pipeline_tag: image-segmentation
library_name: ultralytics
---

# BacheScan: modelos de segmentación de baches

Pesos entrenados del prototipo **BacheScan**, que segmenta baches en vistas a nivel de calle y estima su tamaño y posición.
El código, los notebooks y el detalle de los experimentos están en el repositorio del prototipo; esta carpeta se descarga
con `python scripts/descargar_modelos.py --repo VictorZA/bachescan-modelos`.

- Código: <https://github.com/Victor-Zavala1/bachescan>
- Demo en el navegador (WebGPU): <https://huggingface.co/spaces/VictorZA/bachescan>
- Autores: Víctor Leandro Zavala Culis, Edgard Ulises Pinedo Sempertegui, Lenin Vladimir Usca Huamani y Fidel Vladimir Rios Lira (Facultad de Ingeniería de Sistemas e Informática, Universidad Nacional Mayor de San Marcos, Lima,
  Perú). Artículo: *BacheScan: segmentación interactiva de baches sobre Google Maps y Street View mediante YOLO11, SAM 2.1 y geometría monocular de plano de suelo*.

| Archivo | Modelo | Tamaño | Uso en el prototipo |
|---|---|---|---|
| `pothole_yolo11n_seg.pt` | YOLO11n-seg | 6 MB | servidor (el más eficiente sin GPU) |
| `pothole_yolo11s_seg.pt` | YOLO11s-seg | 20 MB | servidor |
| `pothole_yolo11l_seg.pt` | YOLO11l-seg | 53 MB | servidor |
| `pothole_mask_rcnn_v1.pt` | Mask R-CNN R50-FPN (torchvision) | 168 MB | servidor y ensamble |
| `pothole_yolo11_det.pt` | YOLO11m de detección, 1 024 px | 39 MB | primera etapa del modelo por defecto (YOLO11m + SAM 2.1) y de las variantes `det_*` |
| `pothole_sam21_bplus/` | SAM 2.1 hiera-base+ con el decodificador de máscaras ajustado (formato `transformers`) | 280 MB | segunda etapa (contorno) |
| `web/pothole_det_m1024.onnx` | el mismo YOLO11m en ONNX (sin NMS; salida `[1, 5, 21504]`) | 77 MB | navegador (WebGPU) |
| `web/sam_encoder_fp16.onnx`, `web/sam_decoder_fp16.onnx` | SAM 2.1 en ONNX, FP16 | 140 MB | navegador, contorno |
| `web/sam_encoder.onnx`, `web/sam_decoder.onnx` | SAM 2.1 en ONNX, FP32 | 311 MB | navegador sin `shader-f16` |

## Datos de entrenamiento

- **Modelos de segmentación** (YOLO11-seg, Mask R-CNN): conjunto público de fotografías de baches con polígonos
  ([manot/pothole-segmentation](https://huggingface.co/datasets/manot/pothole-segmentation)), re-partido por fotografía de
  origen para eliminar la fuga de datos de la partición original (616 / 102 / 101 imágenes de entrenamiento, validación y
  prueba).
- **Detector YOLO11m** (primera etapa del modelo de dos etapas): las 616 imágenes anteriores (cajas obtenidas de los
  polígonos), más vistas a nivel de calle de **SVRDD** (Ren et al., *Scientific Data* 11, 407, 2024; clase bache, partición
  oficial) y **RDD2022** (Arya et al., *Geoscience Data Journal*, 2024; clase D40 de Japón, India, República Checa, Noruega,
  EE. UU. y China en moto), con imágenes sin bache como negativos: 8 362 imágenes de entrenamiento. RDD2022 se partió por
  país en bloques de 50 fotos consecutivas para evitar fotos casi idénticas entre particiones.
- **SAM 2.1**: codificador de imagen original congelado; codificador de indicaciones y decodificador de máscaras ajustados
  con las 616 imágenes de entrenamiento, usando como indicación la caja de cada bache con ruido de ±10 %.

## Resultados

Prueba de calle (868 vistas de SVRDD y RDD2022, 795 baches; métricas de caja con IoU ≥ 0,5; umbral elegido en validación):

| Detector | P | R | F1 | AP50 | AP50:95 |
|---|---|---|---|---|---|
| YOLO11n-seg (`pothole_yolo11n_seg.pt`) | 0,091 | 0,059 | 0,072 | 0,012 | 0,004 |
| YOLO11m 1 024 px (`pothole_yolo11_det.pt`), confianza 0,20, NMS 0,40 | 0,715 | 0,551 | 0,622 | 0,583 | 0,272 |

Nuestra partición de prueba (101 fotos, 274 baches; métricas de máscara con IoU ≥ 0,5; RTX 3060):

| Modelo | Conf. | P | R | F1 | AP50:95 | ms/imagen |
|---|---|---|---|---|---|---|
| YOLO11n-seg | 0,35 | 0,561 | 0,438 | 0,492 | 0,170 | 49 |
| Mask R-CNN R50-FPN | 0,80 | 0,638 | 0,438 | 0,519 | 0,237 | 57 |
| YOLO11m (1 024 px) + SAM 2.1 | 0,20 | 0,550 | 0,522 | 0,536 | 0,201 | 111 |
| YOLO11m + SAM 2.1 en el navegador (ONNX, WebGPU, FP16) | 0,20 | 0,557 | 0,536 | 0,546 | 0,200 | ~590 |
| YOLO11m + Mask R-CNN (en lugar de SAM) | 0,20 | 0,481 | 0,456 | 0,468 | 0,112 | 195 |
| YOLO11m + YOLO11n-seg (en lugar de SAM) | 0,20 | 0,362 | 0,343 | 0,352 | 0,068 | 480 |

Entre los cuatro primeros modelos ninguna diferencia de F1 es significativa (bootstrap pareado, IC 95 %); cambiar SAM por
los modelos de una etapa sí empeora el contorno de forma significativa. La prueba de calle comparte
ciudades y cámaras con los datos de entrenamiento: **no se ha medido en Lima ni con Google Street View**, que es el uso
previsto del prototipo.

## Licencias

- Los pesos YOLO se entrenaron con [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), por lo que se
  distribuyen bajo **AGPL-3.0**.
- SAM 2.1 ([facebook/sam2.1-hiera-base-plus](https://huggingface.co/facebook/sam2.1-hiera-base-plus)) es Apache-2.0;
  Mask R-CNN parte de pesos de torchvision (BSD-3-Clause).
- Datos: SVRDD (CC BY 4.0; imágenes de Baidu Maps, sujetas también a sus términos) y RDD2022 y el conjunto de baches
  según sus propias licencias. Las imágenes no se redistribuyen aquí: solo los pesos.

Uso orientado a investigación y docencia; no sustituye una inspección vial.
