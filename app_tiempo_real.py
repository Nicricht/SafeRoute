import os
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from app_final import modelo, columnas, caracteristicas, Monitor, analizar


def nueva_sesion():
    return {
        "muestras": [],
        "inicio": None,
        "base": None,
        "ultimo": None,
        "monitor": Monitor(),
        "ultimo_estado": None
    }


def dibujar_overlay(imagen, estado, calibrando=False, texto_extra=""):
    if imagen is None:
        return None

    frame = imagen.copy()
    h, w = frame.shape[:2]

    colores = {
        "Normal": (60, 170, 90),
        "Advertencia": (255, 210, 0),
        "Alerta": (255, 0, 0),
        "Indeterminado": (140, 140, 140),
        "Calibrando": (0, 120, 255),
        "Listo": (60, 170, 90),
    }

    color = colores.get(estado, (140, 140, 140))

    grosor = 12
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, grosor)

    barra_h = 80
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, barra_h), color, -1)
    alpha = 0.78
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    texto = estado.upper()
    escala = max(1.0, w / 900)
    grosor_texto = 3

    (tw, th), _ = cv2.getTextSize(
        texto, cv2.FONT_HERSHEY_SIMPLEX, escala, grosor_texto
    )

    tx = max(20, (w - tw) // 2)
    ty = 50
    cv2.putText(
        frame, texto, (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX, escala,
        (255, 255, 255), grosor_texto, cv2.LINE_AA
    )

    if texto_extra:
        escala2 = max(0.8, w / 1400)
        (tw2, th2), _ = cv2.getTextSize(
            texto_extra, cv2.FONT_HERSHEY_SIMPLEX, escala2, 2
        )
        tx2 = max(20, (w - tw2) // 2)
        ty2 = min(h - 30, barra_h + 45)
        cv2.putText(
            frame, texto_extra, (tx2, ty2),
            cv2.FONT_HERSHEY_SIMPLEX, escala2,
            color, 2, cv2.LINE_AA
        )

    return frame


def tarjeta_simple(estado):
    colores = {
        "Normal": ("#0f9d58", "#e8f5e9", "NORMAL"),
        "Advertencia": ("#f4b400", "#fff8e1", "ADVERTENCIA"),
        "Alerta": ("#db4437", "#fdecea", "ALERTA"),
        "Indeterminado": ("#5f6368", "#f1f3f4", "SIN ROSTRO"),
        "Calibrando": ("#1a73e8", "#e8f0fe", "CALIBRANDO"),
        "Listo": ("#0f9d58", "#e8f5e9", "LISTO"),
    }

    borde, fondo, texto = colores.get(
        estado, ("#5f6368", "#f1f3f4", estado.upper())
    )

    return f"""
    <div data-sr-estado="{estado}" style="
        border: 6px solid {borde};
        background: {fondo};
        border-radius: 24px;
        padding: 26px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
        margin-top: 10px;
    ">
        <div style="font-size:42px; font-weight:900; color:{borde};">
            {texto}
        </div>
    </div>
    """


def procesar(imagen, sesion):
    if sesion is None:
        sesion = nueva_sesion()

    valores = None
    if imagen is not None:
        valores = caracteristicas(imagen)

    ahora = time.monotonic()
    anterior = sesion["ultimo"]
    sesion["ultimo"] = ahora

    if valores is None:
        sesion["monitor"].actualizar(None, ahora)

        if sesion["base"] is None:
            sesion["muestras"] = []
            sesion["inicio"] = None

        estado = "Indeterminado"
        vista = dibujar_overlay(imagen, estado, texto_extra="Sin rostro")
        return tarjeta_simple(estado), sesion

    if sesion["base"] is None:
        if anterior is None or ahora - anterior > 2:
            sesion["muestras"] = []
            sesion["inicio"] = None

        if sesion["inicio"] is None:
            sesion["inicio"] = ahora

        sesion["muestras"].append(valores)
        segundos = ahora - sesion["inicio"]

        if segundos >= 3 and len(sesion["muestras"]) >= 10:
            sesion["base"] = np.median(sesion["muestras"], axis=0)
            sesion["muestras"] = []
            estado = "Listo"
            vista = dibujar_overlay(imagen, estado, texto_extra="Calibracion completada")
            return tarjeta_simple(estado), sesion

        estado = "Calibrando"
        vista = dibujar_overlay(
            imagen,
            estado,
            texto_extra=f"Mira al frente {min(segundos, 3):.1f}/3 s"
        )
        return tarjeta_simple(estado), sesion

    X = pd.DataFrame(
        [np.asarray(valores) - sesion["base"]],
        columns=columnas
    )

    zona = modelo.predict(X)[0]
    estado = sesion["monitor"].actualizar(zona, ahora)

    vista = dibujar_overlay(imagen, estado)
    return tarjeta_simple(estado), sesion


def reiniciar():
    return tarjeta_simple("Calibrando"), None


def comprobar_conexion(sesion):
    if not sesion or sesion["ultimo"] is None:
        return "⚪ Cámara sin mediciones"

    if time.monotonic() - sesion["ultimo"] > 2:
        return "⚪ Sin datos recientes"

    return "🟢 Recibiendo fotogramas"


import inspect
CSS = '\n#sr-camara {\n    position: relative;\n    border: 6px solid #64748b !important;\n    border-radius: 16px !important;\n}\n.gradio-container:has([data-sr-estado="Normal"]) #sr-camara {border-color:#15803d !important;}\n.gradio-container:has([data-sr-estado="Normal"]) #sr-camara::after {content:"NORMAL";background:#15803d;\n        position:absolute;\n        top:0;left:0;right:0;\n        color:white;\n        text-align:center;\n        font-size:28px;\n        font-weight:900;\n        padding:8px;\n        z-index:10;\n        pointer-events:none;\n    }\n    .gradio-container:has([data-sr-estado="Advertencia"]) #sr-camara {border-color:#eab308 !important;}\n.gradio-container:has([data-sr-estado="Advertencia"]) #sr-camara::after {content:"ADVERTENCIA";background:#eab308;\n        position:absolute;\n        top:0;left:0;right:0;\n        color:white;\n        text-align:center;\n        font-size:28px;\n        font-weight:900;\n        padding:8px;\n        z-index:10;\n        pointer-events:none;\n    }\n    .gradio-container:has([data-sr-estado="Alerta"]) #sr-camara {border-color:#ff0000 !important;}\n.gradio-container:has([data-sr-estado="Alerta"]) #sr-camara::after {content:"ALERTA";background:#ff0000;\n        position:absolute;\n        top:0;left:0;right:0;\n        color:white;\n        text-align:center;\n        font-size:28px;\n        font-weight:900;\n        padding:8px;\n        z-index:10;\n        pointer-events:none;\n    }\n    .gradio-container:has([data-sr-estado="Indeterminado"]) #sr-camara {border-color:#64748b !important;}\n.gradio-container:has([data-sr-estado="Indeterminado"]) #sr-camara::after {content:"INDETERMINADO";background:#64748b;\n        position:absolute;\n        top:0;left:0;right:0;\n        color:white;\n        text-align:center;\n        font-size:28px;\n        font-weight:900;\n        padding:8px;\n        z-index:10;\n        pointer-events:none;\n    }\n    '
opciones = {"css": CSS}
css_launch = "css" in inspect.signature(gr.Blocks.launch).parameters
with gr.Blocks(**({} if css_launch else opciones),
    title="SafeRoute",
    delete_cache=(60, 60)
) as app:

    gr.Markdown("# 🚘 SafeRoute")
    gr.Markdown(
        "Monitor experimental de atención visual. Utilizar solamente en condiciones controladas."
    )

    with gr.Tab("🔴 Tiempo real"):
        sesion = gr.State(None)

        camara = gr.Image(
            sources=["webcam"],
            type="numpy",
            streaming=True,
            elem_id="sr-camara",
            label="Cámara en directo"
        )


        resultado = gr.HTML(
            value=tarjeta_simple("Calibrando")
        )

        conexion = gr.Textbox(
            label="Conexión",
            interactive=False
        )

        boton = gr.Button("Recalibrar")

        camara.stream(
            procesar,
            inputs=[camara, sesion],
            outputs=[resultado, sesion],
            stream_every=0.2,
            show_progress="hidden",
            time_limit=60,
            concurrency_limit=1,
            concurrency_id="vision"
        )

        boton.click(
            reiniciar,
            outputs=[resultado, sesion],
            queue=False
        )

        reloj = gr.Timer(1)
        reloj.tick(
            comprobar_conexion,
            inputs=sesion,
            outputs=conexion,
            queue=False
        )

    with gr.Tab("Analizar videos"):
        calibracion = gr.File(label="Video de calibración", type="filepath")
        video = gr.File(label="Video del conductor", type="filepath")
        demo = gr.Checkbox(value=True, label="Usar demostración DMD")
        ejecutar = gr.Button("Analizar")
        resumen = gr.Textbox(label="Resultados")
        tabla = gr.Dataframe(label="Análisis temporal")

        ejecutar.click(
            analizar,
            inputs=[calibracion, video, demo],
            outputs=[resumen, tabla],
            concurrency_limit=1,
            concurrency_id="vision"
        )

app.queue().launch(**(opciones if css_launch else {}),
    server_name="127.0.0.1",
    server_port=7860,
    share=True,
    auth=("nicolas", os.environ["SAFEROUTE_PASSWORD"]),
    blocked_paths=[
        str(Path("data").resolve()),
        str(Path("models").resolve()),
        str(Path(".git").resolve())
    ]
)
