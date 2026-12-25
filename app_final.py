import sys
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import joblib
import gradio as gr

from core.gaze import caracteristicas
from core.alertas import Monitor

artefacto = joblib.load("models/saferoute_final.joblib")

modelo = artefacto["modelo"]
columnas = artefacto["columnas"]

TRADUCCION = {
    "front": "Frente",
    "front_right": "Frente derecha",
    "left": "Izquierda",
    "right": "Derecha",
    "left_mirror": "Retrovisor izquierdo",
    "right_mirror": "Retrovisor derecho",
    "center_mirror": "Retrovisor central",
    "infotainment": "Pantalla / radio",
    "steering_wheel": "Volante"
}


def extraer(ruta, inicio=0, duracion=120):

    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS)

    try:
        if not cap.isOpened() or fps <= 0:
            raise ValueError("Video invalido")

        salto = max(1, round(fps / 5))
        n = 0

        while cap.grab():

            tiempo = n / fps

            if tiempo >= inicio + duracion:
                break

            if tiempo >= inicio and n % salto == 0:

                ok, imagen = cap.retrieve()
                valores = None

                if ok:
                    rgb = cv2.cvtColor(
                        imagen, cv2.COLOR_BGR2RGB
                    )
                    valores = caracteristicas(rgb)

                yield tiempo, valores

            n += 1

    finally:
        cap.release()


def calibrar_video(ruta):

    muestras = []

    for _, valores in extraer(ruta, duracion=10):

        if valores is not None:
            muestras.append(valores)

        if len(muestras) >= 10:
            break

    if len(muestras) < 10:
        raise ValueError("Calibracion insuficiente")

    return np.median(muestras, axis=0)


def demo_dmd():

    df = pd.read_csv("data/processed/dmd_final.csv")

    prueba = pd.read_csv(
        "data/processed/dmd_predicciones_test.csv"
    )

    for sesion, grupo in prueba.groupby("sesion"):

        referencia = df[
            (df["sesion"] == sesion) &
            (df["zona"] == "front") &
            (df["estado"] == "valido")
        ].sort_values("tiempo").head(10)

        if len(referencia) < 10:
            continue

        posteriores = grupo[
            grupo["tiempo"] > referencia["tiempo"].max()
        ].sort_values("tiempo")

        if posteriores.empty:
            continue

        base = referencia[columnas].median().to_numpy()

        ruta = next(
            Path("data/raw/dmd").rglob(sesion + ".json"),
            None
        )

        if ruta is None:
            continue

        datos = json.loads(ruta.read_text())["openlabel"]

        video = ruta.parent / Path(
            datos["streams"]["face_camera"]["uri"]
        ).name

        if video.is_file():
            inicio = float(posteriores.iloc[0]["tiempo"])
            return video, base, inicio

    raise ValueError("No se encontro una sesion DMD utilizable")


def analizar(calibracion, video, usar_demo):

    try:

        if usar_demo:
            video, base, inicio = demo_dmd()
            duracion = 30
        else:
            if not calibracion or not video:
                raise ValueError("Debe cargar ambos videos")

            base = calibrar_video(calibracion)
            inicio = 0
            duracion = 120

        monitor = Monitor()
        registros = []

        for tiempo, valores in extraer(
            video, inicio, duracion
        ):

            if valores is None:
                zona = None

            else:
                X = pd.DataFrame(
                    [np.asarray(valores) - base],
                    columns=columnas
                )

                zona = modelo.predict(X)[0]

            estado = monitor.actualizar(zona, tiempo)

            registros.append([
                round(tiempo, 2),
                TRADUCCION.get(zona, "Sin medicion"),
                estado
            ])

        tabla = pd.DataFrame(
            registros,
            columns=["Tiempo (s)", "Zona", "Estado"]
        )

        if tabla.empty:
            raise ValueError("No se obtuvieron resultados")

        resumen = (
            "SAFEROUTE - RESULTADOS\n\n"
            + "Modelo: " + artefacto["metricas"]["modelo"]
            + "\nMuestras: " + str(len(tabla))
            + "\n\n" + tabla["Estado"].value_counts().to_string()
            + "\n\nPrototipo academico."
            + "\nLas alertas son experimentales."
        )

        return resumen, tabla

    except Exception as e:
        return f"Error: {e}", pd.DataFrame(
            columns=["Tiempo (s)", "Zona", "Estado"]
        )


if __name__ == "__main__":

    if "--smoke" in sys.argv:

        resumen, tabla = analizar(None, None, True)

        print(resumen)
        print(tabla.head(15))

        assert not tabla.empty
        assert tabla["Zona"].ne("Sin medicion").any()

        print("\nINTEGRACION OK")

    else:

        app = gr.Interface(
            fn=analizar,
            inputs=[
                gr.File(
                    label="Video de calibracion mirando al frente",
                    type="filepath"
                ),
                gr.File(
                    label="Video del conductor",
                    type="filepath"
                ),
                gr.Checkbox(
                    value=True,
                    label="Usar demostracion DMD"
                )
            ],
            outputs=[
                gr.Textbox(
                    label="Resultados",
                    lines=12
                ),
                gr.Dataframe(
                    label="Analisis temporal"
                )
            ],
            title="SafeRoute | Inteligencia Artificial",
            description=(
                "Monitor experimental de atencion visual. "
                "Para probar con datos reales existentes, "
                "active la demostracion DMD."
            )
        )

        app.launch(
            server_name="127.0.0.1",
            server_port=7860,
            share=True,
            auth=("nicolas", __import__("os").environ["SAFEROUTE_PASSWORD"]),
            blocked_paths=[str(Path("data").resolve()), str(Path("models").resolve()), str(Path(".git").resolve())]
        )
