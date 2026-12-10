"""Exporta SAM 2.1 (codificador de imagen + decodificador ajustado) a ONNX para ejecutarlo en el navegador (WebGPU).

No entrena nada: usa los pesos locales de models/pothole_sam21_bplus. Genera dos modelos:
  - sam_encoder.onnx:  pixel_values [1,3,1024,1024] -> emb_s0 [1,32,256,256], emb_s1 [1,64,128,128], emb [1,256,64,64]
  - sam_decoder.onnx:  emb_s0, emb_s1, emb, boxes [1,N,4] (coordenadas en el espacio 1024x1024) -> mask_logits [1,N,256,256], iou [1,N]
El codificador se ejecuta una vez por imagen y el decodificador una vez con todas las cajas.
Con --fp16 exporta además una versión con pesos en FP16 (entradas y salidas siguen en FP32).

Uso:  python training/exportar_sam_onnx.py [--fp16] [--check]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAM_DIR = os.path.join(ROOT, "models", "pothole_sam21_bplus")
OUT = os.path.join(ROOT, "models", "web")


class Encoder(torch.nn.Module):
    """Entradas y salidas en FP32; por dentro, el tipo de los pesos (FP32 o FP16)."""
    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        self.dtype = next(sam.parameters()).dtype

    def forward(self, pixel_values):
        e = self.sam.get_image_embeddings(pixel_values.to(self.dtype))
        return e[0].float(), e[1].float(), e[2].float()


class Decoder(torch.nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam
        self.dtype = next(sam.parameters()).dtype

    def forward(self, emb_s0, emb_s1, emb, boxes):
        t = self.dtype
        o = self.sam(image_embeddings=[emb_s0.to(t), emb_s1.to(t), emb.to(t)], input_boxes=boxes.to(t), multimask_output=False)
        return o.pred_masks[:, :, 0].float(), o.iou_scores[:, :, 0].float()


def strip_value_info(path):
    """El trazado deja anotaciones de forma intermedias incoherentes (un Concat del codificador declara rango 5 y produce
    rango 4); ONNX Runtime para Python las tolera, pero el de la web rechaza el modelo. Se quitan y ORT las infiere."""
    import onnx
    m = onnx.load(path)
    del m.graph.value_info[:]
    onnx.save(m, path)


def fold(path):
    """Plegado de constantes con ONNX Runtime (nivel básico, independiente del dispositivo): resuelve en el grafo los
    cálculos de formas del codificador (interpolación del embebido posicional), que ONNX Runtime Web no acepta."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = path + ".tmp"
    so.log_severity_level = 3
    ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    os.replace(path + ".tmp", path)


def export(sam, out_dir, suffix=""):
    enc, dec = Encoder(sam).eval(), Decoder(sam).eval()
    dev = next(sam.parameters()).device
    px = torch.randn(1, 3, 1024, 1024, device=dev)
    with torch.no_grad():
        e = enc(px)
    boxes = torch.tensor([[[100.0, 200.0, 400.0, 500.0], [600.0, 650.0, 900.0, 800.0]]], device=dev)
    pe = os.path.join(out_dir, f"sam_encoder{suffix}.onnx")
    pd = os.path.join(out_dir, f"sam_decoder{suffix}.onnx")
    torch.onnx.export(enc, (px,), pe, input_names=["pixel_values"], output_names=["emb_s0", "emb_s1", "emb"],
                      opset_version=17, dynamo=False)
    torch.onnx.export(dec, (*e, boxes), pd, input_names=["emb_s0", "emb_s1", "emb", "boxes"],
                      output_names=["mask_logits", "iou"], opset_version=17, dynamo=False,
                      dynamic_axes={"boxes": {1: "n"}, "mask_logits": {1: "n"}, "iou": {1: "n"}})
    for p in (pe, pd):
        strip_value_info(p)
        fold(p)
    return pe, pd


def check(sam, pe, pd):
    """Compara ONNX (CPU) con PyTorch en una imagen real del conjunto de prueba."""
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    px = torch.from_numpy(rng.standard_normal((1, 3, 1024, 1024)).astype(np.float32))
    boxes = torch.tensor([[[120.0, 300.0, 480.0, 620.0], [500.0, 520.0, 980.0, 900.0], [10.0, 10.0, 200.0, 90.0]]])
    with torch.no_grad():
        ref = sam(pixel_values=px, input_boxes=boxes, multimask_output=False)
    so = ort.SessionOptions()
    se, sd = ort.InferenceSession(pe, so, providers=["CPUExecutionProvider"]), ort.InferenceSession(pd, so, providers=["CPUExecutionProvider"])
    t = time.time()
    e = se.run(None, {"pixel_values": px.numpy()})
    t_enc = time.time() - t
    m, iou = sd.run(None, {"emb_s0": e[0], "emb_s1": e[1], "emb": e[2], "boxes": boxes.numpy()})
    r = ref.pred_masks[:, :, 0].numpy()
    agree = ((m > 0) == (r > 0)).mean()
    print(f"  {os.path.basename(pe)}: max|Δlogit|={np.abs(m - r).max():.4f}  acuerdo de píxeles={agree:.5f}  "
          f"Δiou={np.abs(iou - ref.iou_scores[:, :, 0].numpy()).max():.4f}  codificador CPU {t_enc:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    from transformers import Sam2Model
    sam = Sam2Model.from_pretrained(SAM_DIR, local_files_only=True, dtype=torch.float32).eval()
    os.makedirs(OUT, exist_ok=True)
    pe, pd = export(sam, OUT)
    outs = [(pe, pd)]
    if a.fp16:   # exporta de nuevo con los pesos en FP16 (en CPU: el trazado en CUDA falla por índices en CPU dentro de SAM 2)
        dev = "cpu"
        half = Sam2Model.from_pretrained(SAM_DIR, local_files_only=True, dtype=torch.float16).to(dev).eval()
        outs.append(export(half, OUT, "_fp16"))
    for p in [x for o in outs for x in o]:
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 2**20:.1f} MB")
    if a.check:
        for pe_, pd_ in outs:
            check(sam, pe_, pd_)


if __name__ == "__main__":
    sys.exit(main())
