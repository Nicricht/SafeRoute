"""Hybrid academic demo: keep the evaluated CNN unchanged, observe facial signals.

Run from root: python app/hybrid_demo.py --self-test
Then: python app/hybrid_demo.py --share
Fallback: python app/app.py --share
"""
import argparse
import secrets
import time
import threading
import urllib.request
from pathlib import Path

import numpy as np
import gradio as gr
from app import ROOT, load_verified_model, classify, read_split, batches, sha256

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def load_face():
    import mediapipe as mp
    path = ROOT / "reports" / "assets" / "face_landmarker.task"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".download")
        print("Downloading pinned official MediaPipe model...", flush=True)
        urllib.request.urlretrieve(MODEL_URL, temp)
        if sha256(temp) != MODEL_HASH:
            temp.unlink()
            raise ValueError("Face model hash mismatch")
        temp.replace(path)
    if sha256(path) != MODEL_HASH:
        raise ValueError("Face model hash mismatch")
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True)
    detector = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    print("FACE LANDMARKER LOADED", flush=True)
    return mp, detector


def observe(mp, detector, image):
    rgb = np.ascontiguousarray(image, dtype=np.uint8)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    count = len(result.face_landmarks)
    if count != 1:
        return {"faces": count}
    if not result.face_blendshapes or not result.facial_transformation_matrixes:
        return {"faces": count, "valid": False}
    values = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
    matrix = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return {"faces": count, "valid": False}
    # Remove scale/shear to obtain a proper rotation, not an estimate of gaze.
    u, _, vh = np.linalg.svd(matrix[:3, :3])
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vh)
    rotation = u @ correction @ vh
    left, right = values.get("eyeBlinkLeft"), values.get("eyeBlinkRight")
    if left is None or right is None or not np.isfinite([left, right]).all():
        return {"faces": count, "valid": False}
    return {"faces": count, "valid": True, "rotation": rotation.tolist(),
            "blink_left": left, "blink_right": right}


def new_state():
    return {"reference": None, "latest": None, "time": None, "signal": None,
            "since": None, "frames": 0}


def calibrate(state):
    state = dict(state or new_state())
    last = state.get("latest")
    if not last or state["time"] is None or time.monotonic()-state["time"] > 2:
        return state, "Inicia la cámara y mantén el rostro visible antes de calibrar."
    if last.get("faces") != 1 or not last.get("valid"):
        return state, "Se requiere un solo rostro visible y medición válida."
    state.update(reference=last["rotation"], signal=None, since=None, frames=0)
    return state, "Referencia registrada. Mantenla para esta cámara y persona."


def assess(obs, state, now):
    state = dict(state or new_state())
    last_time = state.get("time")
    gap = last_time is None or now-last_time > 1.5 or now < last_time
    state.update(latest=obs, time=now)
    if obs.get("faces") != 1 or not obs.get("valid"):
        state.update(signal=None, since=None, frames=0)
        reason = "Rostro no visible" if obs.get("faces") == 0 else (
            "Varios rostros; no identificamos al conductor" if obs.get("faces", 0)>1 else "Medición facial no disponible")
        return "INDETERMINADO · " + reason, reason, state
    left, right = obs["blink_left"], obs["blink_right"]
    reference = state.get("reference")
    angle = None
    if reference is not None:
        delta = np.asarray(reference).T @ np.asarray(obs["rotation"])
        angle = float(np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2, -1, 1))))
    detail = f"Un rostro | Cierre ocular estimado: izq {left:.2f}, der {right:.2f}"
    detail += "\nCambio angular de cabeza: " + (f"{angle:.1f} grados" if angle is not None else "sin referencia")
    if reference is None:
        state.update(signal=None, since=None, frames=0)
        return "INDETERMINADO · Calibra la postura inicial", detail, state
    signal = "Cierre ocular bilateral estimado" if min(left,right) >= 0.75 else (
        "Cambio de orientación de cabeza" if angle >= 25 else None)
    if signal is None:
        state.update(signal=None, since=None, frames=0)
        return "Sin señal facial persistente (no confirma atención)", detail, state
    if gap or state.get("signal") != signal or state.get("since") is None:
        state.update(signal=signal, since=now, frames=1)
    else:
        state["frames"] += 1
    duration = max(0, now-state["since"])
    detail += f"\nPersistencia observada: {duration:.1f} s; {state['frames']} muestras."
    if duration >= 1.5 and state["frames"] >= 3:
        return "AVISO EXPERIMENTAL · " + signal, detail, state
    return "Observando señal · " + signal, detail, state


def self_test(mp, detector, model):
    blank = np.zeros((224,224,3), dtype=np.uint8)
    obs = observe(mp, detector, blank)
    assert obs["faces"] == 0, "Blank frame should not contain a face"
    assert assess(obs, new_state(), 0)[0].startswith("INDETERMINADO")
    identity = np.eye(3).tolist()
    neutral = {"faces":1,"valid":True,"rotation":identity,"blink_left":0.1,"blink_right":0.1}
    state = new_state()
    state["reference"] = identity
    for t in (1,1.5,2):
        label, _, state = assess(neutral,state,t)
        assert label.startswith("Sin señal")
    closed = {**neutral,"blink_left":0.9,"blink_right":0.9}
    for t in (2.5,3,3.5,4):
        label, _, state = assess(closed,state,t)
    assert label.startswith("AVISO")
    assert assess(closed,state,9)[0].startswith("Observando")
    assert assess({"faces":2},state,10)[0].startswith("INDETERMINADO")
    probe, _ = next(batches(read_split("val").iloc[:1], 1))
    image = probe[0].astype(np.uint8)
    print("CNN:", classify(model,image)[0],flush=True)
    actual = observe(mp, detector, image)
    print("FACE TEST: validation sample faces =",actual["faces"],flush=True)
    print("HYBRID SELF-TEST PASSED (synthetic temporal rules and runtime; camera pending)",flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--share",action="store_true")
    args = p.parse_args()
    model = load_verified_model()
    mp, detector = load_face()
    self_test(mp,detector,model)
    if args.self_test:
        detector.close()
        return

    # Keep only numerical session state in RAM, never frame data.
    # Controls bypass the long-lived streaming queue, with short atomic updates.
    sessions = {}
    state_lock = threading.Lock()

    def session_key(request):
        if not request or not request.session_hash:
            raise ValueError("Missing session identifier")
        return request.session_hash

    def get_state(key):
        now = time.monotonic()
        for old in list(sessions):
            if now - sessions[old][0] > 600:
                del sessions[old]
        if key not in sessions and len(sessions) >= 32:
            del sessions[min(sessions, key=lambda k: sessions[k][0])]
        state = sessions.get(key, (now, new_state()))[1]
        sessions[key] = (now, state)
        return state

    def calibrate_now(request: gr.Request):
        with state_lock:
            key = session_key(request)
            state, message = calibrate(get_state(key))
            sessions[key] = (time.monotonic(), state)
        return message

    def reset_now(request: gr.Request):
        with state_lock:
            sessions[session_key(request)] = (time.monotonic(), new_state())
        return "Referencia eliminada"

    def process(image, request: gr.Request):
        key = session_key(request)
        if image is None:
            with state_lock:
                sessions[key] = (time.monotonic(), new_state())
            return "INDETERMINADO · Sin imagen","Esperando cámara","Sin imagen",{}
        started = time.monotonic()
        try:
            obs = observe(mp,detector,image)
            with state_lock:
                status, detail, state = assess(obs,get_state(key),time.monotonic())
                sessions[key] = (time.monotonic(),state)
        except Exception as error:
            print("FACE ERROR:",type(error).__name__,flush=True)
            with state_lock:
                sessions[key] = (time.monotonic(),new_state())
            status,detail = "INDETERMINADO · MediaPipe no disponible","Usa el respaldo CNN si persiste"
        cnn, scores, _ = classify(model,image)
        detail += f"\nProcesamiento total: {(time.monotonic()-started)*1000:.0f} ms"
        return status,detail,cnn,scores

    with gr.Blocks(title="SafeRoute · Prototipo híbrido") as demo:
        gr.Markdown("# SafeRoute | Monitor visual experimental\n"
                    "Demostración controlada. CNN evaluada: 65,17% accuracy, F1 macro 62,58%. "
                    "Las señales faciales son independientes y aún no validadas como detector de distracciones. "
                    "No usar durante la conducción real. No introducir video sin consentimiento.")
        with gr.Row():
            with gr.Column(scale=2):
                camera = gr.Image(sources=["webcam"],streaming=True,type="numpy",label="Cámara física u OBS")
                gr.Markdown("Con la cámara activa, mantén un solo rostro en postura neutral y pulsa calibrar. "
                            "Reinicia la referencia al cambiar cámara o persona.")
                with gr.Row():
                    calibrate_btn = gr.Button("Calibrar postura neutral",variant="primary")
                    reset_btn = gr.Button("Reiniciar referencia")
                calibration = gr.Textbox(label="Calibración",interactive=False)
            with gr.Column(scale=2):
                status = gr.Textbox(label="Señales faciales y estado experimental",interactive=False)
                detail = gr.Textbox(label="Mediciones observadas",lines=4,interactive=False)
                with gr.Accordion("Detalles técnicos de la CNN (no activa avisos)",open=False):
                    cnn = gr.Textbox(label="CNN: predicción tentativa",interactive=False)
                    scores = gr.Label(num_top_classes=3,label="Puntuaciones de las 10 clases")
        camera.stream(process,[camera],[status,detail,cnn,scores],
                      time_limit=120,stream_every=0.5,concurrency_limit=1)
        calibrate_btn.click(calibrate_now,None,calibration,queue=False,show_progress="hidden")
        reset_btn.click(reset_now,None,calibration,queue=False,show_progress="hidden")
    if args.share:
        password = secrets.token_urlsafe(16)
        print("Usuario: demo | Clave temporal:",password,flush=True)
        demo.launch(share=True,auth=("demo",password))
    else:
        demo.launch(share=False)


if __name__ == "__main__":
    main()
