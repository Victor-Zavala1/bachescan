"""Ejecuta BacheScan_comparacion_modelos.ipynb en Modal con una A100 de 40 GB.

    python -m modal run modal_comparacion.py              # prueba rápida (2 épocas)
    python -m modal run modal_comparacion.py --completa   # corrida completa (21 entrenamientos)

Los entrenamientos y resultados quedan en el volumen «bachescan-comparacion», así una corrida
interrumpida se reanuda. Al terminar se descargan el notebook ejecutado y los archivos de
resultados en ./modal_resultados/<rapida|completa>/. «modal run» crea una app efímera que se
detiene sola al terminar (o con Ctrl+C); no queda ningún contenedor encendido.
"""
import os
import modal

AQUI = os.path.dirname(os.path.abspath(__file__))
NB = "BacheScan_comparacion_modelos.ipynb"

imagen = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "ultralytics==8.4.162",
                 "nbclient", "nbformat", "ipykernel", "pandas", "matplotlib")
    .add_local_file(os.path.join(AQUI, NB), f"/root/{NB}")
)
volumen = modal.Volume.from_name("bachescan-comparacion", create_if_missing=True)
app = modal.App("bachescan-comparacion", image=imagen)


@app.function(gpu="A100-40GB", cpu=8, memory=65536, volumes={"/datos": volumen}, timeout=24 * 3600)
def ejecutar(completa: bool) -> dict:
    import glob, shutil, nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    trabajo = "/datos/completa" if completa else "/datos/rapida"
    os.makedirs(trabajo, exist_ok=True)
    os.environ["BACHESCAN_PRUEBA_RAPIDA"] = "0" if completa else "1"
    nb = nbformat.read(f"/root/{NB}", as_version=4)
    error = None
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": trabajo}}).execute()
    except CellExecutionError as e:
        error = str(e)[-4000:]
    finally:
        nbformat.write(nb, os.path.join(trabajo, NB))
        volumen.commit()

    archivos = {NB: open(os.path.join(trabajo, NB), "rb").read()}
    for f in glob.glob(os.path.join(trabajo, "bachescan_comparacion", "comparacion*")):
        archivos[os.path.basename(f)] = open(f, "rb").read()
    return {"error": error, "archivos": archivos}


@app.local_entrypoint()
def main(completa: bool = False):
    r = ejecutar.remote(completa)
    destino = os.path.join(AQUI, "modal_resultados", "completa" if completa else "rapida")
    os.makedirs(destino, exist_ok=True)
    for nombre, datos in r["archivos"].items():
        open(os.path.join(destino, nombre), "wb").write(datos)
    print("Archivos descargados en", destino, ":", sorted(r["archivos"]))
    print("ERROR en el notebook:\n" + r["error"] if r["error"] else "Notebook ejecutado sin errores.")
