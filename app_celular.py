import os
import time
import secrets
import inspect
import threading
import urllib.request

import cv2
import numpy as np
import pandas as pd
import uvicorn

from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from app_final import modelo, columnas, caracteristicas
from core.alertas import Monitor
from gradio.networking import setup_tunnel

PASSWORD = os.environ["SAFEROUTE_PASSWORD"]
if not PASSWORD:
    raise RuntimeError("Contraseña obligatoria")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
sesiones = {}
lock = threading.Lock()


def nueva():
    return {
        "base": None,
        "muestras": [],
        "inicio": None,
        "ultimo": None,
        "monitor": Monitor(),
        "seen": time.monotonic()
    }


LOGIN = """
<!DOCTYPE html>
<html lang="es">
<meta name="viewport" content="width=device-width, initial-scale=1">
<body style="background:#101827;color:white;font-family:Arial;padding:25px">
<h1>SafeRoute</h1>
<form method="post" action="/login">
<p>Ingresa tu contraseña</p>
<input name="password" type="password" required
style="padding:15px;width:85%;font-size:20px">
<br><br>
<button style="padding:15px;font-size:20px">Ingresar</button>
</form>
</body>
</html>
"""

HTML = """
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SafeRoute</title>

<style>
* {box-sizing:border-box}
body {
    background:#101827;
    color:white;
    font-family:Arial,sans-serif;
    margin:0;
    padding:15px;
    text-align:center;
}
main {max-width:720px;margin:auto}
h1 {font-size:32px;margin:10px}
#marco {
    position:relative;
    border:7px solid #64748b;
    border-radius:20px;
    overflow:hidden;
    background:#000;
    min-height:200px;
}
video {
    display:block;
    width:100%;
    max-height:65vh;
    object-fit:contain;
    transform:scaleX(-1);
}
#estado {
    position:absolute;
    top:0;
    left:0;
    right:0;
    padding:15px;
    font-size:clamp(23px,7vw,40px);
    font-weight:900;
    background:#64748b;
    pointer-events:none;
}
button {
    padding:15px;
    margin:6px;
    border:0;
    border-radius:12px;
    font-size:17px;
    font-weight:bold;
    background:#2563eb;
    color:white;
}
button:disabled {opacity:.45}
#detalle {min-height:45px;color:#cbd5e1}
</style>
</head>

<body>
<main>
<h1>🚘 SafeRoute</h1>

<div id="marco">
    <video id="video" autoplay muted playsinline></video>
    <div id="estado">CÁMARA DETENIDA</div>
</div>

<p id="detalle">Presiona Iniciar cámara</p>

<button id="iniciar">Iniciar cámara</button>
<button id="recalibrar" disabled>Recalibrar</button>
<button id="detener" disabled>Detener</button>

<p style="font-size:12px">
Prototipo experimental. Pruebas únicamente sin conducir.
</p>
<canvas id="canvas" hidden></canvas>
</main>

<script>
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const estado = document.getElementById("estado");
const marco = document.getElementById("marco");
const detalle = document.getElementById("detalle");
const iniciar = document.getElementById("iniciar");
const detener = document.getElementById("detener");
const recalibrar = document.getElementById("recalibrar");

let stream = null;
let activo = false;
let generacion = 0;
let ultimaRespuesta = 0;

const colores = {
    NORMAL:"#00a63c",
    ADVERTENCIA:"#ffcc00",
    ALERTA:"#ff0000",
    INDETERMINADO:"#64748b",
    CALIBRANDO:"#2563eb"
};

function mostrar(nombre, mensaje="") {
    const color = colores[nombre] || "#64748b";
    estado.textContent = nombre;
    estado.style.backgroundColor = color;
    estado.style.color =
        nombre === "ADVERTENCIA" ? "#111" : "#fff";
    marco.style.borderColor = color;
    detalle.textContent = mensaje;
}

async function peticion(url, opciones={}) {
    const controller = new AbortController();
    const timer = setTimeout(()=>controller.abort(), 6000);

    try {
        const r = await fetch(url, {
            ...opciones,
            signal:controller.signal,
            cache:"no-store"
        });

        if (!r.ok) throw new Error("Servidor: " + r.status);
        return await r.json();
    } finally {
        clearTimeout(timer);
    }
}

async function comenzar() {
    iniciar.disabled = true;
    mostrar("CALIBRANDO", "Activando cámara frontal");

    try {
        if (!navigator.mediaDevices?.getUserMedia)
            throw new Error("Cámara no disponible en este navegador");

        stream = await navigator.mediaDevices.getUserMedia({
            video:{
                facingMode:{ideal:"user"},
                width:{ideal:640},
                height:{ideal:480}
            },
            audio:false
        });

        video.srcObject = stream;
        await video.play();

        await peticion("/reset",{method:"POST"});

        activo = true;
        generacion++;
        ultimaRespuesta = Date.now();
        detener.disabled = false;
        recalibrar.disabled = false;

        mostrar("CALIBRANDO","Mira al frente");
        procesar(generacion);

    } catch(e) {
        parar();
        mostrar("INDETERMINADO",e.name + ": " + e.message);
    }
}

async function procesar(id) {
    if (!activo || id !== generacion) return;

    try {
        if (video.readyState >= 2 && video.videoWidth > 0) {

            const escala = Math.min(
                1,640 / Math.max(video.videoWidth,video.videoHeight)
            );

            canvas.width = Math.round(video.videoWidth * escala);
            canvas.height = Math.round(video.videoHeight * escala);

            canvas.getContext("2d").drawImage(
                video,0,0,canvas.width,canvas.height
            );

            const imagen = await new Promise(resolve =>
                canvas.toBlob(resolve,"image/jpeg",0.75)
            );

            if (!imagen) throw new Error("Fotograma vacío");

            const datos = await peticion("/frame",{
                method:"POST",
                headers:{"Content-Type":"image/jpeg"},
                body:imagen
            });

            if (!activo || id !== generacion) return;

            ultimaRespuesta = Date.now();
            mostrar(datos.estado,datos.detalle);
        }
    } catch(e) {
        if (activo && id === generacion)
            mostrar("INDETERMINADO",e.message);
    }

    if (activo && id === generacion)
        setTimeout(()=>procesar(id),150);
}

function parar() {
    activo = false;
    generacion++;

    if (stream) {
        stream.getTracks().forEach(t=>t.stop());
        stream = null;
    }

    video.srcObject = null;
    iniciar.disabled = false;
    detener.disabled = true;
    recalibrar.disabled = true;

    mostrar("CÁMARA DETENIDA");
}

iniciar.onclick = comenzar;
detener.onclick = parar;
recalibrar.onclick = async ()=>{
    parar();
    await comenzar();
};

setInterval(()=>{
    if(activo && Date.now()-ultimaRespuesta > 2000)
        mostrar("INDETERMINADO","Sin datos recientes del servidor");
},500);

window.addEventListener("pagehide",parar);
</script>
</body>
</html>
"""


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
def inicio(request: Request):
    token = request.cookies.get("sr_session")

    with lock:
        sesion = sesiones.get(token)
        valido = (
            sesion is not None
            and time.monotonic() - sesion["seen"] < 7200
        )

    return HTMLResponse(
        HTML if valido else LOGIN,
        headers={"Cache-Control": "no-store"}
    )


@app.post("/login")
def login(password: str = Form(...)):

    if not secrets.compare_digest(
        password.encode(), PASSWORD.encode()
    ):
        time.sleep(1)
        return HTMLResponse(
            LOGIN + "<p>Contraseña incorrecta</p>",
            status_code=401
        )

    token = secrets.token_urlsafe(32)

    with lock:
        ahora = time.monotonic()

        for k in list(sesiones):
            if ahora - sesiones[k]["seen"] > 7200:
                sesiones.pop(k, None)

        sesiones[token] = nueva()

    respuesta = RedirectResponse("/", status_code=303)

    respuesta.set_cookie(
        "sr_session", token,
        httponly=True,
        secure=True,
        samesite="strict",
        max_age=7200
    )

    return respuesta


def obtener_sesion(token):
    sesion = sesiones.get(token)

    if not sesion or time.monotonic() - sesion["seen"] > 7200:
        raise HTTPException(401, "Inicia sesión nuevamente")

    sesion["seen"] = time.monotonic()
    return sesion


@app.post("/reset")
def reset(request: Request):
    token = request.cookies.get("sr_session")

    with lock:
        obtener_sesion(token)
        sesiones[token] = nueva()

    return {"ok": True}


def inferir(token, contenido):

    with lock:
        s = obtener_sesion(token)

        imagen = cv2.imdecode(
            np.frombuffer(contenido, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        valores = None

        if imagen is not None:
            rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            valores = caracteristicas(rgb)

        ahora = time.monotonic()
        anterior = s["ultimo"]
        s["ultimo"] = ahora

        if valores is None or not np.isfinite(valores).all():

            s["monitor"].actualizar(None, ahora)

            if s["base"] is None:
                s["muestras"] = []
                s["inicio"] = None

            return {
                "estado": "INDETERMINADO",
                "detalle": "Rostro sin medición"
            }

        if s["base"] is None:

            if anterior is None or ahora - anterior > 2:
                s["inicio"] = None
                s["muestras"] = []

            if s["inicio"] is None:
                s["inicio"] = ahora

            s["muestras"].append(valores)
            segundos = ahora - s["inicio"]

            if segundos >= 3 and len(s["muestras"]) >= 10:
                s["base"] = np.median(s["muestras"], axis=0)
                s["muestras"] = []

            else:
                return {
                    "estado": "CALIBRANDO",
                    "detalle": "Mira al frente"
                }

        X = pd.DataFrame(
            [np.asarray(valores) - s["base"]],
            columns=columnas
        )

        zona = modelo.predict(X)[0]
        estado = s["monitor"].actualizar(zona, ahora)

        mensaje = ""

        if anterior is not None and ahora - anterior > 0.75:
            mensaje = "Intervalo elevado entre mediciones"

        return {
            "estado": estado.upper(),
            "detalle": mensaje
        }


@app.post("/frame")
async def frame(request: Request):

    token = request.cookies.get("sr_session")

    if not token:
        raise HTTPException(401)

    contenido = bytearray()

    async for bloque in request.stream():
        contenido.extend(bloque)

        if len(contenido) > 500000:
            raise HTTPException(413, "Imagen demasiado grande")

    return await run_in_threadpool(
        inferir, token, bytes(contenido)
    )


def publicar():

    for _ in range(60):
        try:
            urllib.request.urlopen(
                "http://127.0.0.1:7861/health",
                timeout=1
            ).close()
            break
        except Exception:
            time.sleep(1)
    else:
        print("ERROR: servidor no disponible", flush=True)
        return

    argumentos = {
        "local_host": "127.0.0.1",
        "local_port": 7861,
        "share_token": secrets.token_urlsafe(32),
        "share_server_address": None,
        "share_server_tls_certificate": None
    }

    parametros = inspect.signature(setup_tunnel).parameters

    try:
        url = setup_tunnel(**{
            k: v for k, v in argumentos.items()
            if k in parametros
        })

        url = url.replace("http://", "https://", 1)

        print("\nSAFEROUTE CELULAR:", url, flush=True)

    except Exception as e:
        print("ERROR DEL TUNEL:", e, flush=True)


if __name__ == "__main__":

    threading.Thread(
        target=publicar, daemon=True
    ).start()

    uvicorn.run(app, host="127.0.0.1", port=7861)
