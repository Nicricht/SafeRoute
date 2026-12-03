"""SafeRoute academic demonstration: verified CNN, webcam or image mode.

Run from repo root: python app/app.py --share
Local smoke test: python app/app.py --self-test
No training or model changes. Do not use while driving.
"""
import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image
from dataset import CLASSES, prepare_image, read_split, batches, sha256

NAMES = [
    "c0 · Postura de conducción normal", "c1 · Mensajes mano derecha",
    "c2 · Llamada mano derecha", "c3 · Mensajes mano izquierda",
    "c4 · Llamada mano izquierda", "c5 · Manipular radio",
    "c6 · Beber", "c7 · Alcanzar detrás",
    "c8 · Arreglar pelo o rostro", "c9 · Hablar con acompañante"
]
EXPECTED_HASH = "5ac3fd36d055e31621dbdc251bbca584b7612f968e447c7fee1af9c1572bf837"


def load_verified_model():
    path = ROOT / "models" / "saferoute_mvp.keras"
    meta = json.loads(path.with_suffix(".json").read_text())
    metrics = json.loads((ROOT / "reports" / "mvp_test_metrics.json").read_text())
    if (sha256(path) != EXPECTED_HASH or meta["model_sha256"] != EXPECTED_HASH
            or metrics["model_sha256"] != EXPECTED_HASH or meta["classes"] != CLASSES):
        raise ValueError("Model does not match the evaluated artifact")
    model = tf.keras.models.load_model(path, compile=False)
    print("MODEL VERIFIED:", EXPECTED_HASH, flush=True)
    return model


def classify(model, image):
    if image is None:
        return "Sin imagen", {}, "Esperando fotograma"
    started = time.perf_counter()
    arr = prepare_image(Image.fromarray(np.asarray(image, dtype=np.uint8)))
    p = model(arr[None, ...], training=False).numpy()[0]
    if p.shape != (10,) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=1e-4):
        raise ValueError("Invalid prediction")
    i = int(np.argmax(p))
    # These are descriptive scores, not calibrated probabilities of safety.
    state = "Predicción tentativa: " + NAMES[i]
    note = (f"Puntuación del modelo: {p[i]:.1%} | "
            f"Procesamiento servidor: {(time.perf_counter()-started)*1000:.0f} ms\n"
            "Resultado experimental; no confirma atención, distracción ni seguridad. "
            "La perspectiva de la cámara puede cambiar el resultado.")
    return state, dict(zip(NAMES, map(float, p))), note


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Temporary authenticated tunnel")
    parser.add_argument("--image", action="store_true", help="Still image demo rather than webcam")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    model = load_verified_model()
    probe, _ = next(batches(read_split("val").iloc[:1], 1))
    prediction = classify(model, probe[0].astype(np.uint8))
    print("INFERENCE PASSED:", prediction[0], flush=True)
    if args.self_test:
        return
    inputs = gr.Image(sources=["upload"] if args.image else ["webcam"],
                      streaming=not args.image, type="numpy",
                      label="Imagen de cabina" if args.image else "Cámara física u OBS")
    demo = gr.Interface(
        fn=lambda image: classify(model, image),
        inputs=inputs,
        outputs=[gr.Textbox(label="Predicción tentativa"),
                 gr.Label(num_top_classes=3, label="Tres mayores puntuaciones"),
                 gr.Textbox(label="Medición y limitaciones", lines=4)],
        live=not args.image,
        stream_every=0.5,
        time_limit=120,
        title="SafeRoute · Prototipo académico",
        description=("Clasificador de 10 comportamientos. Test independiente: "
                     "65,17% accuracy, F1 macro 62,58%. Recall conducción normal: 10,98%. "
                     "No es un sistema de seguridad certificado. Demostración controlada; "
                     "no utilizar durante la conducción real."),
        flagging_mode="never",
    )
    if args.share:
        password = secrets.token_urlsafe(16)
        print("Usuario: demo | Clave temporal:", password, flush=True)
        demo.launch(share=True, auth=("demo", password))
    else:
        demo.launch(share=False)


if __name__ == "__main__":
    main()
