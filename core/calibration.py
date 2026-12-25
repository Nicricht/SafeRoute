import numpy as np

def calibrar(muestras):
    return np.median(muestras, axis=0)

def corregir(actual, base):
    return np.array(actual) - base

def zona(actual, posiciones):
    distancias = {}

    for nombre, referencia in posiciones.items():
        distancias[nombre] = np.linalg.norm(np.array(actual) - referencia)

    cercana = min(distancias, key=distancias.get)

    if distancias[cercana] > 10:
        return "fuera_de_zona"

    return cercana
