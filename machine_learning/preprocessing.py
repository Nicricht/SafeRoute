import cv2
from core.vision import angulos
from pathlib import Path
import pandas as pd
from core.calibration import calibrar, corregir

def extraer(ruta):
    video = cv2.VideoCapture(str(ruta))
    fps = video.get(cv2.CAP_PROP_FPS)

    if not video.isOpened() or fps <= 0:
        video.release()
        raise ValueError(f"Video invalido: {ruta}")

    salto = max(1, round(fps / 5))
    contador = 0

    while True:
        ok, img = video.read()

        if not ok:
            break

        if contador % salto == 0:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resultado = angulos(img)

            if resultado is not None:
                yield contador / fps, resultado

        contador += 1

    video.release()

def generar_dataset():
    filas = []

    for clase, label in [("normal", 0), ("distraido", 1)]:

        for ruta in Path(f"data/raw/{clase}").glob("*.mp4"):

            sesion = ruta.stem.split("_")[0]

            muestras = [
                a for t, a in extraer(f"data/raw/calibracion/{sesion}.mp4")
            ]

            if len(muestras) < 10:
                raise ValueError(f"Calibracion insuficiente: {sesion}")

            base = calibrar(muestras)

            for tiempo, actual in extraer(ruta):

                yaw, pitch, roll = corregir(actual, base)

                filas.append([sesion, ruta.name, tiempo,
                              yaw, pitch, roll, label])

    if not filas:
        raise ValueError("No hay datos para guardar")

    df = pd.DataFrame(filas, columns=[
        "sesion", "video", "tiempo",
        "yaw", "pitch", "roll", "label"
    ])

    df.to_csv("data/processed/dataset.csv", index=False)

    print(df.head())
    print(df.shape)

if __name__ == "__main__":
    generar_dataset()
