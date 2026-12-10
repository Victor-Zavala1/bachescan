/* Configuración de la demo estática. Los modelos ONNX se leen del repositorio de modelos de Hugging Face. */
window.DEMO_CONFIG = {
  modelsBase: "https://huggingface.co/VictorZA/bachescan-modelos/resolve/main/web/",
  detector: { id: "m1024", file: "pothole_det_m1024.onnx", label: "YOLO11m (1 024 px)", imgsz: 1024, conf: 0.20, iou: 0.40, size_mb: 77 },
  sam: {
    fp16: { id: "sam21_fp16", encoder: "sam_encoder_fp16.onnx", decoder: "sam_decoder_fp16.onnx", size_mb: 140 },
    fp32: { id: "sam21_fp32", encoder: "sam_encoder.onnx", decoder: "sam_decoder.onnx", size_mb: 311 },
  },
  cacheName: "bachescan-modelos-v1",
};
