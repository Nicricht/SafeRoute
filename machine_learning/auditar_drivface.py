from pathlib import Path
import cv2
import pandas as pd
from core.vision import angulos

filas = []

for ruta in Path("data/raw/drivface").rglob("*.jpg"):

    partes = ruta.stem.split("_")
    sujeto = partes[1]
    clase = partes[-1].strip()

    img = cv2.imread(str(ruta))
    resultado = None

    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resultado = angulos(img)

    detectado = resultado is not None

    if resultado is None:
        resultado = [None, None, None]

    filas.append([
        ruta.name, sujeto, clase,
        *resultado, detectado
    ])

df = pd.DataFrame(filas, columns=[
    "imagen", "sujeto", "clase",
    "yaw", "pitch", "roll", "detectado"
])

df.to_csv("data/processed/drivface.csv", index=False)

print(df.head())
print("Total:", len(df))
print("Detectados:", df["detectado"].sum())
print("Porcentaje:", df["detectado"].mean() * 100)
