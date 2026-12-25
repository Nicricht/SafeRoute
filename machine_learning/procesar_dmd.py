import json
from pathlib import Path
import cv2
import pandas as pd
from core.gaze import caracteristicas

columnas = [
    "yaw", "pitch", "roll",
    "ojo_d_x", "ojo_d_y", "apertura_d",
    "ojo_i_x", "ojo_i_y", "apertura_i"
]

filas = []

for ruta in sorted(Path("data/raw/dmd").rglob("*gaze.json")):

    dmd = json.loads(ruta.read_text())["openlabel"]
    streams = dmd["streams"]

    face = streams["face_camera"]
    video = ruta.parent / Path(face["uri"]).name

    shifts = [
        streams[k]["stream_properties"]["sync"]["frame_shift"]
        for k in ["face_camera", "body_camera", "hands_camera"]
    ]

    if shifts[0] != 0:
        raise ValueError("Revisar referencia de sincronizacion")

    offset = -min(shifts)

    etiquetas = {}
    parpadeos = set()

    for accion in dmd["actions"].values():
        tipo = accion["type"]

        for intervalo in accion["frame_intervals"]:
            inicio = intervalo["frame_start"]
            fin = intervalo["frame_end"]

            for n in range(inicio, fin + 1):
                if tipo.startswith("gaze_zone/"):
                    zona = tipo.split("/")[1]

                    if n in etiquetas and etiquetas[n] != zona:
                        raise ValueError("Etiquetas incompatibles")

                    etiquetas[n] = zona

                if tipo == "blinks/blinking":
                    parpadeos.add(n)

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = face["stream_properties"]["total_frames"]

    if not cap.isOpened() or fps <= 0:
        raise ValueError("Video invalido")

    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != total:
        cap.release()
        raise ValueError("Cantidad de frames incompatible")

    salto = max(1, round(fps / 5))
    sujeto = ruta.name.split("_")[1]
    n = 0

    print("Procesando:", sujeto, flush=True)

    try:
        while True:
            ok, img = cap.read()

            if not ok:
                break

            if n % salto == 0:
                frame = n + offset
                zona = etiquetas.get(frame, "sin_etiqueta")

                estado = "valido"
                valores = None

                if zona in ["not_valid", "sin_etiqueta"]:
                    estado = zona
                elif frame in parpadeos:
                    estado = "parpadeo"
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    valores = caracteristicas(img)

                    if valores is None:
                        estado = "sin_medicion"

                filas.append([
                    sujeto, ruta.stem, frame, frame/fps,
                    zona, estado,
                    *(valores if valores is not None else [None]*9)
                ])

            n += 1
    finally:
        cap.release()

    if n != total:
        raise ValueError("Lectura incompleta del video")

df = pd.DataFrame(filas, columns=[
    "sujeto", "sesion", "frame", "tiempo",
    "zona", "estado", *columnas
])

df.to_csv("data/processed/dmd.csv", index=False)

print("Total:", len(df))
print(df["estado"].value_counts())
print(pd.crosstab(df["zona"], df["estado"]))
