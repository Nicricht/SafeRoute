"""Experimental DMS: distinguish head rotation, relative iris displacement, and eye closure.

Run from root: python app/dms_demo.py --self-test
Then: python app/dms_demo.py --share
Fallback: python app/app.py --share
"""
import argparse
import base64
import io
import inspect
from demo_auth import demo_auth
import time
import threading
import urllib.request
from pathlib import Path

import numpy as np
import gradio as gr
from PIL import Image
from app import ROOT, load_verified_model, classify, read_split, batches, sha256

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_HASH = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# Stationary-demo hypotheses only; not validated limits for transport safety.
STREAM_INTERVAL_S = 0.25
EYE_ALERT_S = 1.0
HEAD_GAZE_ALERT_S = 1.5
MIN_ALERT_SAMPLES = 3
SETUP_SECONDS = 4.0
SETUP_TIMEOUT = 18.0
HEAD_ONLY_AFTER_S = 10.0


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


def eye_ratio(landmarks, indices, width, height):
    # Soukupova & Cech EAR geometry in image pixels, not normalized axes.
    points = np.array([[landmarks[i].x * width, landmarks[i].y * height]
                       for i in indices], dtype=float)
    if not np.isfinite(points).all():
        return None
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal < 5:
        return None
    return float((np.linalg.norm(points[1]-points[5])
                  + np.linalg.norm(points[2]-points[4])) / (2*horizontal))


def iris_position(landmarks, corners, center, width, height):
    """Relative iris position in the local eye plane, NOT gaze angle or road zone."""
    if len(landmarks) <= center:
        return None
    pts = np.array([[landmarks[i].x*width, landmarks[i].y*height]
                    for i in (*corners,center)], dtype=float)
    if not np.isfinite(pts).all() or np.any(pts < 0) or np.any(pts[:,0] >= width) or np.any(pts[:,1] >= height):
        return None
    a,b,iris = pts
    axis = b-a
    size = np.linalg.norm(axis)
    if size < 20:
        return None
    horizontal = axis/size
    vertical = np.array([-horizontal[1],horizontal[0]])
    shift = iris-(a+b)/2
    result = np.array([shift@horizontal,shift@vertical])/size
    if abs(result[0]) > 0.55 or abs(result[1]) > 0.35:
        return None
    return result.tolist()


def iris_pair(obs):
    try:
        pair = np.asarray(obs.get("iris"),dtype=float)
        return pair if pair.shape==(2,2) and np.isfinite(pair).all() else None
    except (ValueError,TypeError):
        return None


def relative_iris_signal(obs, reference):
    pair = iris_pair(obs)
    if pair is None or reference is None:
        return None, None
    delta = pair-np.asarray(reference,dtype=float)
    if np.any(np.abs(delta[0]-delta[1]) > 0.09):
        return None, delta.tolist()
    # Both eyes must support the same axis/sign. Dimensionless thresholds,
    # fixed experimental values, not degrees or certified gaze zones.
    shifted = any((np.all(delta[:,i]>=threshold) or np.all(delta[:,i]<=-threshold))
                  for i,threshold in enumerate((0.14,0.10)))
    return bool(shifted),delta.tolist()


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
    landmarks = result.face_landmarks[0]
    h,w = rgb.shape[:2]
    ear_left = eye_ratio(landmarks, (362,385,387,263,373,380), w,h)
    ear_right = eye_ratio(landmarks, (33,160,158,133,153,144), w,h)
    iris = [iris_position(landmarks,(33,133),468,w,h),
            iris_position(landmarks,(362,263),473,w,h)]
    return {"faces": count, "valid": True, "rotation": rotation.tolist(),
            "blink_left": left, "blink_right": right,
            "ear_left": ear_left, "ear_right": ear_right, "iris":iris}


def new_state():
    return {"reference": None, "eye_reference": None, "iris_reference": None, "latest": None, "time": None, "signal": None,
            "since": None, "frames": 0, "calibration_samples": [], "sample_number": 0, "setup_started": None, "head_samples": []}


def angle_between(a,b):
    delta = np.asarray(a).T @ np.asarray(b)
    return float(np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2, -1, 1))))


def calibration_candidate(obs):
    if obs.get("faces") != 1 or not obs.get("valid"):
        return False
    eyes = [obs.get("ear_left"), obs.get("ear_right")]
    return (all(v is not None and 0.15 <= v <= 0.65 for v in eyes)
            and max(obs["blink_left"],obs["blink_right"]) < 0.65
            and iris_pair(obs) is not None)


def calibrate(state, now=None):
    state = dict(state or new_state())
    now = time.monotonic() if now is None else now
    last = state.get("latest")
    if not last or state["time"] is None or now-state["time"] > 2:
        return state, "Inicia la cámara y mantén el rostro visible antes de calibrar."
    if not calibration_candidate(last):
        return state, "Mira de frente con ambos ojos abiertos; vuelve a intentar."
    samples = [(t,o) for t,o in state.get("calibration_samples",[])
               if 0 <= now-t <= 4 and angle_between(last["rotation"],o["rotation"]) <= 12]
    if len(samples) < 4 or samples[-1][0]-samples[0][0] < 1.5:
        return state, f"Faltan muestras estables ({len(samples)}/4 como mínimo). Mantén la postura normal y vuelve a intentar."
    eyes = np.array([[o["ear_left"],o["ear_right"]] for _,o in samples])
    median = np.median(eyes,axis=0)
    # Reject excessively variable references rather than lowering the detection threshold.
    if np.any((np.percentile(eyes,75,axis=0)-np.percentile(eyes,25,axis=0))/median > 0.30):
        return state, "Referencia ocular inestable; mejora la iluminación y vuelve a calibrar."
    irises = np.array([iris_pair(o) for _,o in samples])
    iris_median = np.median(irises,axis=0)
    if np.any(np.percentile(irises,75,axis=0)-np.percentile(irises,25,axis=0)>0.07):
        return state, "Referencia de iris inestable. Mira un punto fijo, mejora luz y vuelve a calibrar."
    state.update(reference=last["rotation"], eye_reference=median.tolist(),
                 iris_reference=iris_median.tolist(),signal=None, since=None, frames=0)
    return state, f"Referencia facial y ocular registrada ({len(samples)} muestras)."


def start_setup(now):
    # Explicit user confirmation: never learn an arbitrary pose automatically.
    state = new_state()
    state["setup_started"] = now
    return state


def head_reference(state, now):
    # Accept only stable visible face for a limited orientation-only mode.
    last = state.get("latest")
    if not last or last.get("faces") != 1 or not last.get("valid") or state.get("time") is None or now-state["time"] > 2:
        return None
    samples = [(t,o) for t,o in state.get("head_samples", [])
               if 0 <= now-t <= 4 and angle_between(last["rotation"],o["rotation"]) <= 8]
    if len(samples) < 4 or samples[-1][0]-samples[0][0] < 1.5:
        return None
    return last["rotation"]


def guided_setup(state, now):
    started = state.get("setup_started")
    if started is None:
        return state, None, None
    if now - started >= SETUP_TIMEOUT:
        state["setup_started"] = None
        return state, "INDETERMINADO · Configuración no completada", "No se obtuvo una referencia estable. Mejora la luz, coloca la cámara más frontal y pulsa Preparar cámara."
    samples = state.get("calibration_samples", [])
    if now - started >= SETUP_SECONDS:
        candidate, message = calibrate(state, now=now)
        if candidate.get("reference") is not None:
            candidate["setup_started"] = None
            return candidate, "INDETERMINADO · Configuración lista", "Cámara lista. Monitoreo activo en el siguiente fotograma."
        if now-started >= HEAD_ONLY_AFTER_S:
            rotation = head_reference(state, now)
            if rotation is not None:
                state.update(reference=rotation, eye_reference=None, iris_reference=None,
                             setup_started=None, signal=None, since=None, frames=0)
                return state, "INDETERMINADO · Configuración limitada", "Cámara lista: solo orientación de cabeza. Ojos y mirada no disponibles. Cambia el ángulo para habilitarlos."
        return state, "INDETERMINADO · Configurando cámara", message
    elapsed = min(4, int(now - started))
    return state, "INDETERMINADO · Configurando cámara", f"Mira hacia la vía frontal, ojos abiertos ({elapsed}/4 s; {len(samples)} muestras)."


def assess(obs, state, now):
    state = dict(state or new_state())
    last_time = state.get("time")
    gap = last_time is None or now-last_time > 1.5 or now < last_time
    history = [] if gap else [(t,o) for t,o in state.get("calibration_samples",[]) if now-t <= 4]
    if calibration_candidate(obs):
        history.append((now,obs))
    elif obs.get("faces") != 1 or not obs.get("valid"):
        history = []
    head_history = [] if gap else [(t,o) for t,o in state.get("head_samples",[]) if now-t <= 4]
    if obs.get("faces") == 1 and obs.get("valid"):
        head_history.append((now,obs))
    else:
        head_history = []
    state.update(latest=obs, time=now, calibration_samples=history[-12:], head_samples=head_history[-16:], sample_number=state.get("sample_number",0)+1)
    if obs.get("faces") != 1 or not obs.get("valid"):
        state.update(signal=None, since=None, frames=0)
        reason = "Rostro no visible" if obs.get("faces") == 0 else (
            "Varios rostros; no identificamos al conductor" if obs.get("faces", 0)>1 else "Medición facial no disponible")
        return "INDETERMINADO · " + reason, reason, state
    left, right = obs["blink_left"], obs["blink_right"]
    reference = state.get("reference")
    angle = None
    if reference is not None:
        angle = angle_between(reference,obs["rotation"])
    detail = f"Fotograma procesado #{state['sample_number']} | Un rostro | Cierre ocular estimado: izq {left:.2f}, der {right:.2f}"
    detail += "\nCambio angular de cabeza: " + (f"{angle:.1f} grados" if angle is not None else "sin referencia")
    if reference is None:
        state.update(signal=None, since=None, frames=0)
        return "INDETERMINADO · Calibra la postura inicial", detail, state
    eyes = [obs.get("ear_left"), obs.get("ear_right")]
    base = state.get("eye_reference")
    ratios = None
    if base is not None and all(v is not None and np.isfinite(v) for v in eyes):
        ratios = [v/b for v,b in zip(eyes,base)]
        detail += f"\nApertura ocular relativa: izq {ratios[0]:.0%}, der {ratios[1]:.0%} de referencia"
        detail += f"\nEAR actual: {eyes[0]:.3f} / {eyes[1]:.3f} | Referencia: {base[0]:.3f} / {base[1]:.3f}"
    eye_closed = angle < 20 and ratios is not None and max(ratios) <= 0.60
    gaze_available = angle < 15 and ratios is not None and min(ratios) >= 0.75
    gaze,delta = relative_iris_signal(obs,state.get("iris_reference")) if gaze_available else (None,None)
    if delta is not None:
        detail += "\nDesplazamiento relativo del iris (ancho del ojo): "+str(np.round(delta,3).tolist())
    signal = ("Cierre ocular bilateral estimado" if eye_closed else
              "Cambio de orientación de cabeza" if angle >= 25 else
              "Desplazamiento ocular estimado" if gaze is True else None)
    if signal is None and gaze is None:
        state.update(signal=None, since=None, frames=0)
        if base is None:
            return "INDETERMINADO · Solo orientación de cabeza", detail, state
        return "INDETERMINADO · Mirada no estimable con esta imagen", detail, state
    if signal is None:
        state.update(signal=None, since=None, frames=0)
        return "Sin señal facial persistente (no confirma atención)", detail, state
    if gap or state.get("signal") != signal or state.get("since") is None:
        state.update(signal=signal, since=now, frames=1)
    else:
        state["frames"] += 1
    duration = max(0, now-state["since"])
    detail += f"\nPersistencia observada: {duration:.1f} s; {state['frames']} muestras."
    threshold = EYE_ALERT_S if signal=="Cierre ocular bilateral estimado" else HEAD_GAZE_ALERT_S
    if duration >= threshold and state["frames"] >= MIN_ALERT_SAMPLES:
        return "AVISO EXPERIMENTAL · " + signal, detail, state
    return "Observando señal · " + signal, detail, state


def self_test(mp, detector, model):
    blank = np.zeros((224,224,3), dtype=np.uint8)
    obs = observe(mp, detector, blank)
    assert obs["faces"] == 0, "Blank frame should not contain a face"
    assert assess(obs, new_state(), 0)[0].startswith("INDETERMINADO")
    identity = np.eye(3).tolist()
    neutral = {"faces":1,"valid":True,"rotation":identity,"blink_left":0.1,"blink_right":0.1,"ear_left":0.30,"ear_right":0.30,"iris":[[0.0,0.0],[0.0,0.0]]}
    state = new_state()
    for t in (0,0.5,1,1.5,2):
        _, _, state = assess(neutral,state,t)
    state, message = calibrate(state,now=2)
    assert message.startswith("Referencia facial y ocular registrada")
    assert np.allclose(state["eye_reference"],[0.30,0.30])
    assert "Faltan muestras estables" in calibrate(assess(neutral,new_state(),2)[2],now=2)[1]
    state = new_state()
    state["reference"] = identity
    state["eye_reference"] = [0.30,0.30]
    state["iris_reference"] = [[0.0,0.0],[0.0,0.0]]
    for t in (1,1.5,2):
        label, _, state = assess(neutral,state,t)
        assert label.startswith("Sin señal")
    closed = {**neutral,"blink_left":0.64,"blink_right":0.42,"ear_left":0.12,"ear_right":0.14}
    for t in (2.5,3,3.5,4):
        label, _, state = assess(closed,state,t)
    assert label.startswith("AVISO")
    assert assess(closed,state,9)[0].startswith("Observando")
    assert assess({"faces":2},state,10)[0].startswith("INDETERMINADO")
    assert assess({**neutral,"ear_left":None},state,10)[0].startswith("INDETERMINADO")
    theta = np.radians(35)
    turned = {**neutral,"rotation":[[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]]}
    for t in (11,11.5,12,12.5,13):
        label, _, state = assess(turned,state,t)
    assert label == "AVISO EXPERIMENTAL · Cambio de orientación de cabeza"
    assert assess(neutral,state,13.5)[0].startswith("Sin señal")
    shifted = {**neutral,"iris":[[0.16,0.0],[0.17,0.0]]}
    for t in (14,14.5,15,15.5,16):
        label, _, state = assess(shifted,state,t)
    assert label == "AVISO EXPERIMENTAL · Desplazamiento ocular estimado"
    label,_,state=assess(neutral,state,16.5)
    assert label.startswith("Sin señal")
    label,_,state=assess(shifted,state,17)
    assert label.startswith("Observando")
    label,_,state=assess(neutral,state,17.5)
    assert label.startswith("Sin señal")
    ambiguous={**neutral,"iris":[[0.16,0.0],[-0.16,0.0]]}
    assert assess(ambiguous,state,18)[0].startswith("INDETERMINADO")
    assert assess({"faces":0},state,18.5)[0].startswith("INDETERMINADO")
    # Exact transition boundaries with synthetic observations at 4 Hz.
    for obs_case, limit in ((closed, EYE_ALERT_S), (turned, HEAD_GAZE_ALERT_S),
                            (shifted, HEAD_GAZE_ALERT_S)):
        calibrated = {**new_state(), "reference": identity, "eye_reference": [0.30, 0.30],
                      "iris_reference": [[0.0, 0.0], [0.0, 0.0]]}
        for i in range(int(limit / STREAM_INTERVAL_S) + 1):
            elapsed = i * STREAM_INTERVAL_S
            label, _, calibrated = assess(obs_case, calibrated, 20 + elapsed)
            expected = "AVISO" if elapsed >= limit else "Observando"
            assert label.startswith(expected), (label, elapsed, limit)
        assert assess(neutral, calibrated, 22)[0].startswith("Sin señal")
        # Two frames, even if separated by the persistence threshold, are not sufficient.
        calibrated = {**new_state(), "reference": identity, "eye_reference": [0.30, 0.30],
                      "iris_reference": [[0.0, 0.0], [0.0, 0.0]]}
        _, _, calibrated = assess(obs_case, calibrated, 30)
        assert assess(obs_case, calibrated, 30 + limit)[0].startswith("Observando")
    # Guided setup must wait for explicit consent, never learn a missing face,
    # and remain uncalibrated until the four-second setup interval has passed.
    setup = start_setup(40)
    for i in range(17):
        t = 40 + i * 0.25
        _, _, setup = assess(neutral, setup, t)
        setup, setup_status, _ = guided_setup(setup, t)
        if i < 16:
            assert setup["reference"] is None and "Configurando" in setup_status
    assert setup["reference"] is not None and setup["setup_started"] is None
    failed = start_setup(50)
    _, _, failed = assess({"faces":0}, failed, 68)
    failed, failed_status, _ = guided_setup(failed, 68)
    assert failed["reference"] is None and "no completada" in failed_status
    limited = start_setup(70)
    no_iris = {**neutral, "iris": [None,None]}
    for i in range(41):
        t = 70 + i * 0.25
        _, _, limited = assess(no_iris, limited, t)
        limited, limited_status, _ = guided_setup(limited, t)
    assert "limitada" in limited_status and limited["reference"] is not None
    assert limited["eye_reference"] is None and limited["iris_reference"] is None
    assert "Solo orientación" in assess(no_iris, limited, 80.25)[0]
    for t in (81,81.5,82,82.5):
        label, _, limited = assess(turned, limited, t)
    assert label.startswith("AVISO")
    print("GUIDED CAMERA SETUP PASSED (full and head-only synthetic modes)", flush=True)
    print("DMS EARLY WARNING TIMING PASSED (synthetic only)", flush=True)
    print("DMS SIGNAL RULES PASSED (synthetic iris, head, closure, recovery)",flush=True)
    probe, _ = next(batches(read_split("val").iloc[:1], 1))
    image = probe[0].astype(np.uint8)
    print("CNN:", classify(model,image)[0],flush=True)
    actual = observe(mp, detector, image)
    print("FACE TEST: validation sample faces =",actual["faces"],flush=True)
    print("DMS SELF-TEST PASSED (synthetic temporal rules and runtime; camera pending)",flush=True)



# Presentation only: the raw DMS decisions and CNN scores remain independent.
UI_CSS = """
.gradio-container {
    background: #0c1422 !important;
    color: #eaf0f7 !important;
    --body-background-fill: #0c1422;
    --body-text-color: #eaf0f7;
    --block-background-fill: #142033;
    --block-border-color: #304057;
    --block-label-text-color: #c5d0df;
    --input-background-fill: #101b2b;
    --input-text-color: #eaf0f7;
    --input-border-color: #304057;
    --color-accent: #36d6a1;
    --button-primary-background-fill: #36d6a1;
    --button-primary-text-color: #081b18;
    --button-secondary-background-fill: #25364b;
    --button-secondary-text-color: #eaf0f7;
}
#sr-shell {max-width: 1140px; margin: 0 auto; padding: 24px 10px; gap: 16px;}
#sr-brand {padding: 8px 4px 18px; border-bottom: 1px solid #2c394d;}
#sr-brand h1 {color: #eaf0f7; font-size: 36px; margin: 0; letter-spacing: -1.5px;}
#sr-brand h1 span {color: #36d6a1;}
#sr-brand p {color: #b4c1d3; font-size: 16px; margin: 5px 0;}
#sr-camera {border: 1px solid #304057; border-radius: 18px; overflow: hidden; background: #101b2b;}
#sr-status {background: transparent !important; border: 0 !important; padding: 0 !important;}
.sr-state {min-height: 220px; display: flex; flex-direction: column; align-items: center;
    justify-content: center; text-align: center; gap: 12px; background: #142033;
    border: 1px solid #304057; border-radius: 18px; padding: 30px 16px;}
.sr-symbol {font-size: 46px; line-height: 1; font-weight: 700;}
.sr-title {font-size: clamp(23px, 3vw, 33px); font-weight: 750; line-height: 1.15;}
.sr-message {color: #d0dbea; font-size: 16px; max-width: 340px; line-height: 1.5;}
.sr-idle {color: #b9c6d8;} .sr-ok {color: #36d6a1;}
.sr-watch {color: #ffcf76;} .sr-alert {color: #ff8490;}
#sr-calibration textarea {font-size: 14px;}
#sr-footer {font-size: 13px; color: #b4c1d3; text-align: center; padding: 8px;}
#sr-shell button {min-height: 44px; border-radius: 10px;}
#sr-shell button.primary, #sr-shell button.primary:hover {background: #36d6a1 !important; color: #081b18 !important;}
#sr-shell #sr-technical {min-width:0 !important; max-width:100%; overflow:hidden !important;}
#sr-technical button, #sr-technical button *, #sr-technical summary, #sr-technical summary * {color:#eaf0f7 !important;}
#sr-technical textarea, #sr-technical label, #sr-calibration label, #sr-calibration label span {color:#eaf0f7 !important;}
#sr-technical .wrap, #sr-technical .block {min-width:0 !important; max-width:100%;}
#sr-camera label, #sr-camera .label-wrap {background:#142033 !important;color:#eaf0f7 !important;}
#sr-camera label span, #sr-camera .label-wrap span {color:#eaf0f7 !important;}
#sr-help p {font-size: 14px; color: #c5d0df;}
@media (max-width: 600px) {#sr-shell {padding: 12px 0;} #sr-status-column {order:-1;} #sr-status .sr-state {min-height: 175px !important; padding:16px !important; gap:8px !important;} #sr-status svg {width:44px !important;height:44px !important;} }
"""


def status_panel(status):
    # Fixed text only. Inline styles keep the signal readable even when
    # Gradio's HTML component applies its own typography and color rules.
    palettes = {
        "alert": ("#ff8594", "#381b29", "#ff8594", "ALERTA EXPERIMENTAL"),
        "watch": ("#ffd166", "#382c18", "#ffd166", "AVISO TEMPRANO"),
        "ok": ("#59e0af", "#15352e", "#59e0af", "MONITOREO ACTIVO"),
        "idle": ("#e2e8f0", "#263345", "#94a3b8", "SIN EVALUACIÓN"),
    }
    if status.startswith(("AVISO", "Observando")):
        kind = "alert" if status.startswith("AVISO") else "watch"
        if "Cierre ocular" in status:
            title = "Cierre ocular prolongado" if kind == "alert" else "Cierre de ojos observado"
            message = "Señal estimada de cierre de ambos ojos. Abre los ojos." if kind == "alert" else "Abre los ojos. Señal inicial estimada."
            glyph = "eye"
        elif "orientación de cabeza" in status:
            title = "Cabeza girada"
            message = "Vuelve a mirar al frente." if kind == "alert" else "Vuelve a mirar al frente. Señal inicial."
            glyph = "head"
        elif "Desplazamiento ocular" in status:
            title = "Cambio de mirada estimado"
            message = "Vuelve a mirar al punto frontal." if kind == "alert" else "Vuelve a mirar al punto frontal. Señal inicial."
            glyph = "gaze"
        else:
            title, message, glyph = "Señal facial", "Revisa la postura.", "warn"
    elif status.startswith("Sin señal"):
        kind, title, message, glyph = "ok", "Sin señales persistentes", "No se confirma que estés atento.", "check"
    elif "Configurando cámara" in status:
        kind, title, message, glyph = "idle", "Preparando cámara", "Mantén la mirada hacia el frente con los ojos abiertos.", "camera"
    elif "Configuración limitada" in status or "Solo orientación de cabeza" in status:
        kind, title, message, glyph = "idle", "Solo seguimiento de cabeza", "No se pueden medir los ojos ni la mirada con esta cámara.", "head"
    elif "Configuración lista" in status:
        kind, title, message, glyph = "idle", "Cámara preparada", "Iniciando monitoreo.", "check"
    elif "Configuración no completada" in status:
        kind, title, message, glyph = "idle", "No se pudo preparar la cámara", "Mejora la iluminación y vuelve a intentar.", "camera"
    elif "Conexión interrumpida" in status:
        kind, title, message, glyph = "idle", "Sin video reciente", "Comprueba la conexión o reinicia la cámara.", "camera"
    elif "Calibra" in status:
        kind, title, message, glyph = "idle", "Calibra tu postura", "Mira hacia la vía y pulsa Preparar cámara.", "camera"
    elif "Rostro no visible" in status:
        kind, title, message, glyph = "idle", "Rostro no detectado", "Ajusta la cámara o la iluminación.", "camera"
    elif "Varios rostros" in status:
        kind, title, message, glyph = "idle", "Más de un rostro", "Solo una persona frente a la cámara.", "camera"
    elif "Mirada no estimable" in status:
        kind, title, message, glyph = "idle", "Mirada no detectable", "Mira al frente y mejora la luz.", "eye"
    elif any(x in status for x in ("Sin imagen", "Esperando cámara", "Sin fotogramas")):
        kind, title, message, glyph = "idle", "Inicia la cámara", "Activa la cámara para comenzar.", "camera"
    else:
        kind, title, message, glyph = "idle", "No podemos evaluar la señal", "Revisa la cámara y vuelve a calibrar.", "warn"
    icons = {
        "eye": '<path d="M3 12s3.5-6 9-6 9 6 9 6-3.5 6-9 6-9-6-9-6Z"/><path d="m4 4 16 16"/>',
        "head": '<path d="M13 3a7 7 0 0 0-7 7v3l-2 3h4v4h7v-4a7 7 0 0 0-2-13Z"/><path d="M17 5h5v5m0-5-5 5"/>',
        "gaze": '<path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12Z"/><circle cx="15" cy="12" r="2.5"/>',
        "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
        "camera": '<rect x="3" y="6" width="18" height="13" rx="3"/><circle cx="12" cy="12" r="3"/><path d="M8 6l2-3h4l2 3"/>',
        "warn": '<path d="M12 3 2 21h20L12 3Z"/><path d="M12 9v5m0 3h.01"/>',
    }
    fg, bg, border, tag = palettes[kind]
    # No inference or safety claims are added to the underlying experimental signal.
    return (
        f'<div class="sr-state sr-{kind}" role="status" aria-live="polite" '
        f'style="box-sizing:border-box;width:100%;min-height:260px;display:flex;flex-direction:column;'
        f'align-items:center;justify-content:center;gap:14px;text-align:center;padding:28px 16px;'
        f'background:{bg};border:3px solid {border};border-radius:18px;color:{fg} !important;overflow-wrap:anywhere;">'
        f'<div style="color:{fg} !important;font-size:13px;font-weight:800;letter-spacing:1.5px;">{tag}</div>'
        f'<svg aria-hidden="true" width="76" height="76" viewBox="0 0 24 24" fill="none" '
        f'stroke="{fg}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" '
        f'style="width:76px;height:76px;flex-shrink:0;color:{fg};">{icons[glyph]}</svg>'
        f'<div style="color:{fg} !important;font-size:clamp(25px,3vw,36px);font-weight:800;line-height:1.15;">{title}</div>'
        f'<div style="color:#f1f5f9 !important;font-size:17px;line-height:1.5;max-width:340px;">{message}</div></div>'
    )


def ui_self_test():
    cases = [
        ("Sin señal facial persistente (no confirma atención)", "sr-ok", "No se confirma", "#59e0af"),
        ("Observando señal · Cambio de orientación de cabeza", "sr-watch", "Cabeza girada", "#ffd166"),
        ("AVISO EXPERIMENTAL · Cambio de orientación de cabeza", "sr-alert", "Cabeza girada", "#ff8594"),
        ("AVISO EXPERIMENTAL · Cierre ocular bilateral estimado", "sr-alert", "Cierre ocular prolongado", "#ff8594"),
        ("AVISO EXPERIMENTAL · Desplazamiento ocular estimado", "sr-alert", "Cambio de mirada estimado", "#ff8594"),
        ("Observando señal · Cierre ocular bilateral estimado", "sr-watch", "Cierre de ojos observado", "#ffd166"),
        ("Observando señal · Desplazamiento ocular estimado", "sr-watch", "Cambio de mirada estimado", "#ffd166"),
        ("INDETERMINADO · Rostro no visible", "sr-idle", "Rostro no detectado", "#94a3b8"),
        ("INDETERMINADO · Calibra la postura inicial", "sr-idle", "Calibra tu postura", "#94a3b8"),
        ("INDETERMINADO · Mirada no estimable con esta imagen", "sr-idle", "Mirada no detectable", "#94a3b8"),
        ("INDETERMINADO · Sin imagen", "sr-idle", "Inicia la cámara", "#94a3b8"),
        ("INDETERMINADO · MediaPipe no disponible", "sr-idle", "No podemos evaluar", "#94a3b8"),
    ]
    for raw, css, title, border in cases:
        rendered = status_panel(raw)
        assert css in rendered and title in rendered and f"border:3px solid {border}" in rendered, raw
        assert 'role="status"' in rendered and "<svg" in rendered
    print("UI STATUS MAPPING PASSED (12 states)", flush=True)



# Alternative capture path: the browser's native camera, without Gradio webcam streaming.
MOBILE_START_JS = r"""
async (_unused) => {
    const find = id => document.getElementById(id) ||
        document.querySelector("gradio-app")?.shadowRoot?.getElementById(id);
    const video = find("sr-phone-video");
    if (!video) return ["interface"];
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) return ["https"];
    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            audio: false, video: {facingMode: {ideal: "user"}, width: {ideal: 640}, height: {ideal: 480}}
        });
        video.muted = true;
        video.playsInline = true;
        video.srcObject = stream;
        await video.play();
        return ["ok"];
    } catch (error) {
        if (stream) stream.getTracks().forEach(t => t.stop());
        video.srcObject = null;
        return [error.name || "camera"];
    }
}
"""
MOBILE_FRAME_JS = r"""
(_unused) => {
    const video = document.getElementById("sr-phone-video") ||
        document.querySelector("gradio-app")?.shadowRoot?.getElementById("sr-phone-video");
    if (!video || !video.srcObject || video.readyState < 2 || !video.videoWidth || video.paused) return [""];
    if (!video.srcObject.getVideoTracks().some(t => t.readyState === "live" && t.enabled)) return [""];
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
    return [canvas.toDataURL("image/jpeg", 0.72)];
}
"""
MOBILE_STOP_JS = r"""
() => {
    const video = document.getElementById("sr-phone-video") ||
        document.querySelector("gradio-app")?.shadowRoot?.getElementById("sr-phone-video");
    if (video?.srcObject) {
        video.srcObject.getTracks().forEach(t => t.stop());
        video.srcObject = null;
    }
    return [];
}
"""


def decode_mobile_frame(payload):
    prefix = "data:image/jpeg;base64,"
    if not isinstance(payload, str) or not payload.startswith(prefix) or len(payload) > 600_000:
        raise ValueError("Invalid mobile frame")
    raw = base64.b64decode(payload[len(prefix):], validate=True)
    with Image.open(io.BytesIO(raw)) as photo:
        if photo.format != "JPEG" or max(photo.size) > 640 or min(photo.size) < 1:
            raise ValueError("Unexpected mobile frame size")
        return np.array(photo.convert("RGB"))


def mobile_decoder_test():
    buf = io.BytesIO()
    Image.new("RGB", (32,24)).save(buf, format="JPEG")
    payload = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    assert decode_mobile_frame(payload).shape == (24,32,3)
    for invalid in ("", "data:image/png;base64,AAA", "data:image/jpeg;base64,!!!"):
        try:
            decode_mobile_frame(invalid)
        except ValueError:
            continue
        raise AssertionError("Invalid mobile frame accepted")
    print("MOBILE FRAME DECODER PASSED", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--share",action="store_true")
    args = p.parse_args()
    model = load_verified_model()
    mp, detector = load_face()
    self_test(mp,detector,model)
    ui_self_test()
    mobile_decoder_test()
    if args.self_test:
        detector.close()
        return

    # Keep only numerical session state in RAM, never frame data.
    # Controls bypass the long-lived streaming queue, with short atomic updates.
    sessions = {}
    state_lock = threading.Lock()
    # Two camera streams may be admitted, but shared inference is serialized per frame.
    inference_lock = threading.Lock()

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

    def calibrate_now(request: gr.Request, mobile=False):
        with state_lock:
            key = session_key(request) + (':phone' if mobile else '')
            now = time.monotonic()
            state = get_state(key)
            if state.get("time") is None or now - state["time"] > 3:
                return "Primero activa la cámara y espera a que llegue el video.", status_panel("INDETERMINADO · Sin imagen")
            sessions[key] = (now, start_setup(now))
        return "Preparando: mantén la mirada hacia la vía durante 4 segundos.", status_panel("INDETERMINADO · Configurando cámara")

    def reset_now(request: gr.Request, mobile=False):
        with state_lock:
            sessions[session_key(request) + (':phone' if mobile else '')] = (time.monotonic(), new_state())
        return "Pulsa Preparar cámara cuando estés listo.", status_panel("INDETERMINADO · Calibra la postura inicial")

    def process(image, cnn_enabled, request: gr.Request, mobile=False):
        key = session_key(request) + (':phone' if mobile else '')
        if image is None:
            with state_lock:
                sessions[key] = (time.monotonic(), new_state())
            return status_panel("INDETERMINADO · Sin imagen"),"Esperando cámara","Sin imagen",{},"Primero activa la cámara."
        started = time.monotonic()
        setup_message = gr.skip()
        try:
            with inference_lock:
                obs = observe(mp,detector,image)
            with state_lock:
                now = time.monotonic()
                status, detail, state = assess(obs,get_state(key),now)
                state, setup_status, message = guided_setup(state, now)
                if setup_status is not None:
                    status, setup_message = setup_status, message
                sessions[key] = (now,state)
        except Exception as error:
            print("FACE ERROR:",type(error).__name__,flush=True)
            with state_lock:
                sessions[key] = (time.monotonic(),new_state())
            status,detail = "INDETERMINADO · MediaPipe no disponible","Reinicia la cámara si persiste"
            setup_message = "No se pudo analizar el rostro."
        face_ms = (time.monotonic()-started)*1000
        # The independent CNN is not required to produce facial warnings.
        # Keep it optional so it cannot slow the default monitoring path.
        if cnn_enabled:
            try:
                with inference_lock:
                    cnn, scores, _ = classify(model,image)
            except Exception as error:
                print("CNN ERROR:",type(error).__name__,flush=True)
                cnn, scores = "CNN no disponible", {}
        else:
            cnn, scores = "CNN pausada para priorizar avisos faciales", {}
        detail += f"\nProcesamiento facial: {face_ms:.0f} ms | Total servidor: {(time.monotonic()-started)*1000:.0f} ms"
        return status_panel(status),status+"\n"+detail,cnn,scores,setup_message

    def watchdog(request: gr.Request):
        # Do not leave an old green/red card visible when streaming stops.
        with state_lock:
            entry = sessions.get(session_key(request))
            last = entry[1].get("time") if entry else None
            if last is not None and time.monotonic() - last <= 3:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            if entry and entry[1].get("setup_started") is not None and time.monotonic() - entry[1]["setup_started"] < 3:
                return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
            if entry and entry[1].get("setup_started") is not None and time.monotonic() - entry[1]["setup_started"] < SETUP_TIMEOUT:
                return status_panel("INDETERMINADO · Conexión interrumpida"), "Sin fotogramas recientes", "Sin imagen", {}, "Esperando video. Comprueba la conexión."
            if entry and (last is not None or entry[1].get("setup_started") is not None):
                sessions[session_key(request)] = (time.monotonic(), new_state())
                return status_panel("INDETERMINADO · Conexión interrumpida"), "Sin fotogramas recientes", "Sin imagen", {}, "Reconecta la cámara y vuelve a prepararla."
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()

    def phone_prepare(request: gr.Request):
        return calibrate_now(request, mobile=True)

    def phone_start(result, request: gr.Request):
        reset_now(request, mobile=True)
        messages = {
            "NotAllowedError": "Permiso de cámara bloqueado. Revisa los permisos del navegador y del teléfono.",
            "NotFoundError": "El navegador no encuentra una cámara.",
            "NotReadableError": "Cámara ocupada. Cierra otras aplicaciones y vuelve a intentar.",
            "OverconstrainedError": "La cámara no admite la configuración solicitada.",
            "https": "Abre el enlace HTTPS directamente en Chrome o Safari.",
            "interface": "No se encontró el visor. Recarga la página.",
        }
        ok = result == "ok"
        return (gr.Timer(value=0.5, active=ok),
                "Cámara iniciada. Cuando veas tu rostro, pulsa Preparar cámara." if ok else messages.get(result, "No se pudo iniciar la cámara. Prueba otro navegador."),
                status_panel("INDETERMINADO · Calibra la postura inicial" if ok else "INDETERMINADO · Sin imagen"))

    def phone_stop(request: gr.Request):
        reset_now(request, mobile=True)
        return gr.Timer(value=0.5, active=False), "Cámara detenida.", status_panel("INDETERMINADO · Sin imagen")

    def phone_frame(payload, request: gr.Request):
        try:
            image = decode_mobile_frame(payload)
        except (ValueError, OSError):
            reset_now(request, mobile=True)
            return status_panel("INDETERMINADO · Conexión interrumpida"), "No llegan imágenes. Comprueba la cámara o reiníciala."
        panel, _, _, _, message = process(image, False, request, mobile=True)
        return panel, message

    def snapshot_test(image):
        # A still image cannot establish persistence or trigger a DMS warning.
        if image is None:
            return "Selecciona o toma una foto para probar la conexión."
        try:
            with inference_lock:
                obs = observe(mp, detector, image)
            if obs.get("faces") == 1 and obs.get("valid"):
                return "Foto recibida. Se detectó un rostro. El análisis en vivo requiere activar la cámara."
            return "Foto recibida, pero no se pudo medir un único rostro. Mejora la luz o el encuadre."
        except Exception as error:
            print("SNAPSHOT ERROR:", type(error).__name__, flush=True)
            return "Foto recibida, pero el análisis facial no está disponible."

    # Prefer the selfie camera on phones and a moderate capture resolution.
    # Ideal constraints do not require a specific camera or exact resolution.
    constraints = {"facingMode": {"ideal": "user"}, "width": {"ideal": 640},
                   "height": {"ideal": 480}, "frameRate": {"ideal": 15}}
    camera_options = {}
    image_parameters = inspect.signature(gr.Image.__init__).parameters
    if "webcam_options" in image_parameters and hasattr(gr, "WebcamOptions"):
        camera_options["webcam_options"] = gr.WebcamOptions(constraints=constraints)
    elif "webcam_constraints" in image_parameters:
        camera_options["webcam_constraints"] = constraints

    # Gradio 5 puts CSS in Blocks; Gradio 6 puts it in launch.
    blocks_options = {}
    launch_options = {}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_options["css"] = UI_CSS
    else:
        launch_options["css"] = UI_CSS
    with gr.Blocks(title="SafeRoute | Seguridad vial", **blocks_options) as demo:
        with gr.Column(elem_id="sr-shell"):
            gr.HTML('<header id="sr-brand"><h1>Safe<span>Route</span></h1>'
                    '<p>Asistente experimental de seguridad vial</p></header>')
            with gr.Row(equal_height=False, elem_id="sr-monitor-row"):
                with gr.Column(scale=3, min_width=290, elem_id="sr-camera-column"):
                    camera = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                      label="Cámara del conductor", elem_id="sr-camera", **camera_options)
                    gr.Markdown("1. Activa la cámara. 2. Pulsa **Preparar cámara** y mira hacia la vía durante 4 segundos. Repite al cambiar de cámara o persona.",
                                elem_id="sr-help")
                    with gr.Row():
                        calibrate_btn = gr.Button("Preparar cámara", variant="primary")
                        reset_btn = gr.Button("Reiniciar")
                    calibration = gr.Textbox(value="Activa la cámara para empezar", label="Preparación",
                                             interactive=False, elem_id="sr-calibration")
                with gr.Column(scale=2, min_width=280, elem_id="sr-status-column"):
                    status = gr.HTML(value=status_panel("INDETERMINADO · Esperando cámara"), elem_id="sr-status")
                    with gr.Accordion("Detalles del sistema", open=False, elem_id="sr-technical"):
                        detail = gr.Textbox(label="Mediciones faciales", lines=5, interactive=False)
                        gr.Markdown("**CNN experimental:** accuracy 65,17%; F1 macro 62,58%. "
                                    "La CNN no activa avisos y no confirma atención ni seguridad.")
                        cnn_enabled = gr.Checkbox(label="Activar clasificación CNN (puede aumentar la latencia)", value=False)
                        cnn = gr.Textbox(label="Predicción tentativa", interactive=False)
                        scores = gr.Label(num_top_classes=3, label="Puntuaciones del modelo")
            with gr.Accordion("Modo celular alternativo", open=False):
                gr.Markdown("Detén la cámara principal antes de usar este modo. Abre la página directamente en el navegador y pulsa Iniciar cámara móvil.")
                gr.HTML('<video id="sr-phone-video" autoplay playsinline muted '
                        'style="width:100%;max-height:380px;object-fit:contain;background:#080e18;border-radius:12px"></video>')
                with gr.Row():
                    phone_on = gr.Button("Iniciar cámara móvil", variant="primary")
                    phone_off = gr.Button("Detener cámara móvil")
                phone_cal = gr.Button("Preparar cámara móvil")
                phone_note = gr.Textbox(value="Cámara móvil detenida.", label="Conexión", interactive=False)
                phone_status = gr.HTML(value=status_panel("INDETERMINADO · Sin imagen"))
                phone_input = gr.Textbox(visible=False)
                phone_timer = gr.Timer(value=0.5, active=False)
            with gr.Accordion("¿No funciona la cámara? Prueba con una foto", open=False):
                gr.Markdown("Toma o carga una foto autorizada. Esta prueba verifica recepción y detección facial; no genera alertas.")
                snapshot = gr.Image(sources=["upload", "webcam"], streaming=False, type="numpy", label="Foto de prueba", **camera_options)
                snapshot_btn = gr.Button("Comprobar foto")
                snapshot_result = gr.Textbox(label="Resultado de conexión", interactive=False)
            gr.HTML('<footer id="sr-footer">Demostración experimental · No usar durante la conducción real. '
                    'Utiliza únicamente imágenes con consentimiento.</footer>')
        camera.stream(process, [camera, cnn_enabled], [status, detail, cnn, scores, calibration],
                      time_limit=120, stream_every=STREAM_INTERVAL_S, concurrency_limit=2, show_progress="hidden")
        calibrate_btn.click(calibrate_now, None, [calibration, status], queue=False, show_progress="hidden")
        snapshot_btn.click(snapshot_test, snapshot, snapshot_result, queue=False, show_progress="hidden")
        reset_btn.click(reset_now, None, [calibration, status], queue=False, show_progress="hidden")
        phone_on.click(phone_start, phone_input, [phone_timer, phone_note, phone_status],
                       js=MOBILE_START_JS, queue=False, show_progress="hidden")
        phone_off.click(phone_stop, None, [phone_timer, phone_note, phone_status],
                        js=MOBILE_STOP_JS, queue=False, show_progress="hidden")
        phone_cal.click(phone_prepare, None, [phone_note, phone_status], queue=False, show_progress="hidden")
        phone_timer.tick(phone_frame, phone_input, [phone_status, phone_note],
                         js=MOBILE_FRAME_JS, queue=False, trigger_mode="once", show_progress="hidden")
        timer = gr.Timer(1.0)
        timer.tick(watchdog, None, [status, detail, cnn, scores, calibration], queue=False, show_progress="hidden")
    if args.share:
        demo.launch(share=True, auth=demo_auth(), **launch_options)
    else:
        demo.launch(share=False, **launch_options)


if __name__ == "__main__":
    main()
