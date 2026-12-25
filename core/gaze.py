import numpy as np
import cv2
from core.vision import analizar

def caracteristicas(img):
    resultado = analizar(img)

    if not resultado.face_landmarks or not resultado.facial_transformation_matrixes:
        return None

    puntos = resultado.face_landmarks[0]
    h, w = img.shape[:2]

    p = np.array([[v.x*w, v.y*h] for v in puntos])

    matriz = resultado.facial_transformation_matrixes[0]
    rotacion = np.array(matriz[:3, :3], dtype=float)

    pitch, yaw, roll = cv2.RQDecomp3x3(rotacion)[0]

    def ojo(a, b, iris, arriba, abajo):
        eje = p[b] - p[a]
        ancho = np.linalg.norm(eje)

        if ancho < 1:
            return [np.nan] * 3

        u = eje / ancho
        v = np.array([-u[1], u[0]])

        centro = (p[a] + p[b]) / 2
        diferencia = p[iris] - centro

        x = np.dot(diferencia, u) / ancho
        y = np.dot(diferencia, v) / ancho
        apertura = np.linalg.norm(p[arriba] - p[abajo]) / ancho

        return [x, y, apertura]

    valores = [
        yaw, pitch, roll,
        *ojo(33, 133, 468, 159, 145),
        *ojo(362, 263, 473, 386, 374)
    ]

    return valores if np.isfinite(valores).all() else None
