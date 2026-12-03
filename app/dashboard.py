"""SafeRoute demonstration dashboard. Keeps the verified V1 CNN and facial rules.
Run python app/dashboard.py --share. No experimental V2 fusion deployed.
"""
import argparse
import html
import threading
import time
from collections import deque

import gradio as gr
import numpy as np
from hybrid_demo import load_face, load_verified_model, self_test, observe, assess, calibrate, new_state, classify
from demo_auth import demo_auth

COOLDOWN=5.0
STALE=3.0

def tone():
    rate=16000
    t=np.arange(int(rate*.32))/rate
    envelope=np.minimum(1,np.minimum(t/.025,(.32-t)/.025))
    return rate,(np.sin(2*np.pi*740*t)*envelope*6500).astype(np.int16)

def fresh():
    return {"face":new_state(),"times":deque(maxlen=120),"latency":deque(maxlen=120),
            "last":None,"active":None,"last_sound":None,"events":deque(maxlen=50),"count":0}

def record(s,status,now):
    active=status if status.startswith("AVISO EXPERIMENTAL") else None
    onset=active is not None and active!=s["active"]
    s["active"]=active
    if not onset:
        return False
    s["count"]+=1
    s["events"].append((time.strftime("%H:%M:%S"),active))
    if s["last_sound"] is None or now-s["last_sound"]>=COOLDOWN:
        s["last_sound"]=now
        return True
    return False

def panel(status):
    if status.startswith("AVISO"):
        color="#fca5a5"; bg="#451a1a"; title="AVISO PREVENTIVO"
    elif status.startswith("Sin señal"):
        color="#86efac"; bg="#12352b"; title="MONITOREO ACTIVO"
    else:
        color="#fde68a"; bg="#3d3017"; title="VERIFICAR"
    return (f'<div role="status" style="padding:24px;border-radius:16px;background:{bg};color:{color};">'
            f'<div style="font-size:13px;letter-spacing:2px">{title}</div>'
            f'<div style="font-size:23px;font-weight:700;margin-top:12px">{html.escape(status)}</div>'
            '<div style="font-size:13px;margin-top:12px">Prototipo experimental · no certifica atención.</div></div>')

def telemetry(s):
    ts=list(s["times"]); ms=list(s["latency"])
    fps=(len(ts)-1)/(ts[-1]-ts[0]) if len(ts)>1 and ts[-1]>ts[0] else None
    return (f"Muestras recientes: {len(ts)} | FPS procesados: {fps:.2f}" if fps is not None else
            f"Muestras recientes: {len(ts)} | FPS: esperando") + (
            f" | p95 servidor: {np.percentile(ms,95):.0f} ms" if ms else "") + f" | Avisos: {s['count']}"

def event_text(s):
    return "\n".join(f"{t} | {v}" for t,v in reversed(s["events"])) or "Sin avisos registrados."

def rule_test():
    s=fresh()
    assert record(s,"AVISO EXPERIMENTAL · Giro",1)
    assert not record(s,"AVISO EXPERIMENTAL · Giro",2)
    assert not record(s,"Sin señal",3)
    assert not record(s,"AVISO EXPERIMENTAL · Giro",4)
    assert not record(s,"Sin señal",6)
    assert record(s,"AVISO EXPERIMENTAL · Giro",7)
    assert s["count"]==3
    rate,wave=tone()
    assert rate==16000 and wave.dtype==np.int16 and len(wave)>0
    print("DASHBOARD RULES PASSED",flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--share",action="store_true")
    args=parser.parse_args()
    model=load_verified_model()
    mp,detector=load_face()
    self_test(mp,detector,model)
    rule_test()
    if args.self_test:
        detector.close()
        return
    lock=threading.Lock()
    sessions={}
    def state(req):
        if not req or not req.session_hash:
            raise ValueError("Missing session")
        k=req.session_hash
        now=time.monotonic()
        for old in list(sessions):
            if now-sessions[old][0]>600:
                del sessions[old]
        if k not in sessions and len(sessions)>=32:
            del sessions[min(sessions,key=lambda x:sessions[x][0])]
        s=sessions.get(k,(now,fresh()))[1]
        sessions[k]=(now,s)
        return s

    def process(image,sound_enabled,request:gr.Request):
        if image is None:
            return panel("INDETERMINADO · Sin cámara"),"Esperando imagen","Sin imagen",{},gr.skip(),"Sin datos","Sin avisos"
        started=time.monotonic()
        try:
            obs=observe(mp,detector,image)
            cnn,scores,_=classify(model,image)
        except Exception as ex:
            print("PROCESS ERROR",type(ex).__name__,flush=True)
            with lock:
                s=state(request);s["face"]=new_state();s["active"]=None;s["last"]=None
            return panel("INDETERMINADO · Error de procesamiento"),"Reinicia la fuente de cámara","No disponible",{},gr.skip(),"Sin datos",event_text(s)
        now=time.monotonic()
        with lock:
            s=state(request)
            if s["last"] is not None and now-s["last"]>STALE:
                s["face"]=new_state();s["active"]=None;s["times"].clear();s["latency"].clear()
            status,detail,s["face"]=assess(obs,s["face"],now)
            s["last"]=now
            s["times"].append(now);s["latency"].append((now-started)*1000)
            signal=record(s,status,now)
            return panel(status),detail,cnn,scores,tone() if signal and sound_enabled else gr.skip(),telemetry(s),event_text(s)

    def calibration(request:gr.Request):
        with lock:
            s=state(request)
            s["face"],msg=calibrate(s["face"])
            s["active"]=None
        return msg

    def reset(request:gr.Request):
        with lock:
            s=state(request)
            s["face"]=new_state();s["active"]=None
        return "Referencia eliminada. Calibra de nuevo."

    def watchdog(request:gr.Request):
        with lock:
            s=state(request)
            if s["last"] is not None and time.monotonic()-s["last"]<=STALE:
                return gr.skip(),gr.skip(),gr.skip(),gr.skip(),gr.skip()
            s["face"]=new_state();s["active"]=None;s["last"]=None
            s["times"].clear();s["latency"].clear()
            return panel("INDETERMINADO · Sin fotogramas recientes"),"Activa o reinicia la cámara.","Sin flujo activo", "Sin imagen",{}

    with gr.Blocks(title="SafeRoute | Monitor preventivo") as demo:
        gr.Markdown("# SafeRoute · Monitor preventivo\n"
                    "Prototipo académico SIC 2026. Solo pruebas estacionarias y contenido autorizado. "
                    "La CNN de diez clases es experimental; no dispara avisos. No usar durante conducción real.")
        with gr.Row():
            with gr.Column(scale=3):
                camera=gr.Image(sources=["webcam"],streaming=True,type="numpy",label="Cámara física / OBS Virtual Camera")
                gr.Markdown("Activa la cámara. Mira de frente con los ojos abiertos durante 4 segundos. Calibra al cambiar de persona o fuente.")
                with gr.Row():
                    cal=gr.Button("Calibrar",variant="primary")
                    rst=gr.Button("Reiniciar referencia")
                msg=gr.Textbox(label="Referencia",interactive=False)
            with gr.Column(scale=2):
                status=gr.HTML(panel("INDETERMINADO · Activa la cámara"))
                telemetry_box=gr.Textbox(label="Rendimiento observado (servidor, no red)",interactive=False)
                sound_enabled=gr.Checkbox(value=False,label="Habilitar sonido de aviso")
                test_sound=gr.Button("Probar sonido")
                audio=gr.Audio(label="Aviso sonoro experimental",autoplay=True,interactive=False)
                with gr.Accordion("Mediciones faciales",open=True):
                    detail=gr.Textbox(lines=5,label="Último fotograma procesado",interactive=False)
                with gr.Accordion("Predicción CNN · no activa alertas",open=False):
                    cnn=gr.Textbox(label="Predicción tentativa",interactive=False)
                    scores=gr.Label(num_top_classes=3,label="Puntuaciones")
        with gr.Accordion("Avisos de esta sesión · sin video ni identidad",open=False):
            history=gr.Textbox(lines=5,interactive=False,label="Últimos 50 avisos; se pierden al reiniciar el servidor")
        with gr.Accordion("Evaluación del modelo",open=False):
            gr.Markdown("**V1 · test independiente:** 2.423 imágenes, 3 conductores. Accuracy 65,17%; F1 macro 62,58%; recall C0 10,98%. Meta 85% no alcanzada. V2 exploratoria: la fusión no mejoró las diez clases y no se usa aquí.")
        camera.stream(process,[camera,sound_enabled],[status,detail,cnn,scores,audio,telemetry_box,history],
                      stream_every=.25,time_limit=120,concurrency_limit=1)
        cal.click(calibration,None,msg,queue=False,show_progress="hidden")
        rst.click(reset,None,msg,queue=False,show_progress="hidden")
        test_sound.click(tone,None,audio,queue=False)
        timer=gr.Timer(1.0)
        timer.tick(watchdog,None,[status,detail,telemetry_box,cnn,scores],queue=False,show_progress="hidden")
    demo.launch(share=args.share,auth=demo_auth() if args.share else None)

if __name__=="__main__":
    main()
