import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from core.gaze import caracteristicas

COLUMNAS = [
    "yaw", "pitch", "roll",
    "ojo_d_x", "ojo_d_y", "apertura_d",
    "ojo_i_x", "ojo_i_y", "apertura_i"
]

ZONAS = {
    "front", "front_right", "left", "right",
    "left_mirror", "right_mirror", "center_mirror",
    "infotainment", "steering_wheel"
}

filas = []
auditoria = []

archivos = sorted(Path("data/raw/dmd").rglob("*gaze.json"))

if not archivos:
    raise RuntimeError("No se encontraron anotaciones DMD")

for i, ruta in enumerate(archivos, 1):
    # CHECKPOINTS
    cache = Path("data/processed/dmd_checkpoints")
    cache.mkdir(parents=True, exist_ok=True)

    checkpoint = cache / (ruta.stem + ".json")

    if checkpoint.exists():
        previo = json.loads(checkpoint.read_text())
        filas.extend(previo["filas"])
        auditoria.append(previo["auditoria"])
        print("RECUPERADO:", ruta.name, flush=True)
        continue

    cap = None
    registros = []

    print(f"\nProcesando {i}/{len(archivos)}: {ruta.name}", flush=True)

    try:
        d = json.loads(ruta.read_text())["openlabel"]
        streams = d["streams"]
        face = streams["face_camera"]

        shifts = [
            int(streams[k]["stream_properties"]["sync"]["frame_shift"])
            for k in ["face_camera", "body_camera", "hands_camera"]
        ]

        if shifts[0] != 0:
            raise ValueError("Referencia facial diferente de cero")

        offset = -min(shifts)

        video = ruta.parent / Path(face["uri"]).name
        sujeto = ruta.name.split("_")[1]

        total = int(face["stream_properties"]["total_frames"])

        etiquetas = {}
        parpadeos = set()

        for accion in d["actions"].values():
            tipo = accion["type"]

            for intervalo in accion.get("frame_intervals", []):
                inicio = intervalo["frame_start"]
                fin = intervalo["frame_end"]

                for n in range(inicio, fin + 1):
                    if tipo.startswith("gaze_zone/"):
                        zona = tipo.split("/")[-1]
                        etiquetas.setdefault(n, set()).add(zona)

                    elif tipo == "blinks/blinking":
                        parpadeos.add(n)

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if not cap.isOpened() or fps <= 0:
            raise ValueError("No se pudo abrir el video")

        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != total:
            raise ValueError("Cantidad de frames facial incompatible")

        salto = max(1, round(fps / 5))
        n = 0

        while cap.grab():

            if n % salto == 0:
                frame = n + offset
                zonas = etiquetas.get(frame, set())

                zona = next(iter(zonas)) if len(zonas) == 1 else "sin_etiqueta"
                valores = None

                if len(zonas) > 1:
                    estado = "etiquetas_incompatibles"

                elif zona not in ZONAS:
                    estado = zona

                elif frame in parpadeos:
                    estado = "parpadeo"

                else:
                    ok, imagen = cap.retrieve()

                    if ok:
                        rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
                        valores = caracteristicas(rgb)

                    estado = "valido" if valores is not None else "sin_medicion"

                registros.append([
                    sujeto, ruta.stem, n, frame, n / fps,
                    zona, estado,
                    *(valores if valores is not None else [None] * 9)
                ])

            n += 1

        if n != total:
            raise ValueError(f"Lectura incompleta: {n}/{total}")

        validos = sum(r[6] == "valido" for r in registros)

        if validos == 0:
            raise ValueError("Grabacion sin muestras validas")

        filas.extend(registros)

        auditoria.append({
            "archivo": ruta.name,
            "estado": "procesado",
            "offset": offset,
            "muestras": len(registros),
            "validos": validos
        })

        temporal = checkpoint.with_suffix(".tmp")

        temporal.write_text(json.dumps({
            "filas": registros,
            "auditoria": auditoria[-1]
        }))

        temporal.replace(checkpoint)

        print("GUARDADO:", checkpoint, flush=True)

        print("VALIDOS:", validos, flush=True)

    except (ValueError, KeyError, OSError, cv2.error) as e:
        auditoria.append({
            "archivo": ruta.name,
            "estado": "excluido",
            "motivo": str(e)
        })
        print("EXCLUIDO:", e, flush=True)

    finally:
        if cap is not None:
            cap.release()

pd.DataFrame(auditoria).to_csv(
    "data/processed/dmd_auditoria_final.csv", index=False
)

if not filas:
    raise RuntimeError("No se obtuvieron muestras")

df = pd.DataFrame(filas, columns=[
    "sujeto", "sesion", "frame_video", "frame_json",
    "tiempo", "zona", "estado", *COLUMNAS
])

df.to_csv("data/processed/dmd_final.csv", index=False)

validos = df[df["estado"] == "valido"]

print("\n=== EXTRACCION FINALIZADA ===")
print("Grabaciones procesadas:", df["sesion"].nunique())
print("Participantes validos:", validos["sujeto"].nunique())
print("Registros:", len(df))
print("Validos:", len(validos))
print(df["estado"].value_counts())
print(pd.crosstab(df["zona"], df["estado"]))
