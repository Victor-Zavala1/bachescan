"""Descarga los pesos entrenados de BacheScan desde su repositorio de modelos en Hugging Face a la carpeta models/.

Los pesos (~1,2 GB) no van en el repositorio de GitHub. Se usan así:

    python scripts/descargar_modelos.py                       # repositorio por defecto: VictorZA/bachescan-modelos
    python scripts/descargar_modelos.py --repo OTRO/repositorio   # o la variable BACHESCAN_MODELS_REPO

--sin-fp32 omite el SAM 2.1 en FP32 para el navegador (~311 MB), que solo usan las GPU sin soporte de FP16.
Si el repositorio es privado, inicia sesión antes con `hf auth login` (el token no se guarda en este proyecto).
"""
import argparse
import os
import sys

REPO_POR_DEFECTO = "VictorZA/bachescan-modelos"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
NECESARIOS = [
    "pothole_yolo11n_seg.pt", "pothole_yolo11s_seg.pt", "pothole_yolo11l_seg.pt", "pothole_mask_rcnn_v1.pt",
    "pothole_yolo11_det.pt", "pothole_sam21_bplus/model.safetensors", "web/pothole_det_m1024.onnx",
    "web/sam_encoder_fp16.onnx", "web/sam_decoder_fp16.onnx",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=os.environ.get("BACHESCAN_MODELS_REPO") or REPO_POR_DEFECTO, help="repositorio de modelos en Hugging Face")
    ap.add_argument("--revision", default=os.environ.get("BACHESCAN_MODELS_REVISION", "main"))
    ap.add_argument("--sin-fp32", action="store_true", help="no descargar SAM 2.1 en FP32 para el navegador")
    a = ap.parse_args()
    faltan = [f for f in NECESARIOS if not os.path.exists(os.path.join(MODELS, f))]
    if not faltan:
        print("models/ ya tiene todos los pesos; no se descarga nada.")
        return 0
    if not a.repo:
        print("Falta el repositorio de modelos: usa --repo o la variable BACHESCAN_MODELS_REPO.\n"
              "Faltan: " + ", ".join(faltan), file=sys.stderr)
        return 1
    from huggingface_hub import snapshot_download
    ignore = ["README.md", ".gitattributes"] + (["web/sam_encoder.onnx", "web/sam_decoder.onnx"] if a.sin_fp32 else [])
    snapshot_download(repo_id=a.repo, repo_type="model", revision=a.revision, local_dir=MODELS, ignore_patterns=ignore)
    faltan = [f for f in NECESARIOS if not os.path.exists(os.path.join(MODELS, f))]
    if faltan:
        print("El repositorio no tiene: " + ", ".join(faltan), file=sys.stderr)
        return 1
    print(f"Pesos descargados en {MODELS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
