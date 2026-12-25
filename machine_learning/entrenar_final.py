import json
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    GroupShuffleSplit, GroupKFold, cross_val_predict
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, f1_score,
    balanced_accuracy_score,
    classification_report, confusion_matrix
)

columnas = [
    "yaw", "pitch", "roll",
    "ojo_d_x", "ojo_d_y", "apertura_d",
    "ojo_i_x", "ojo_i_y", "apertura_i"
]

df = pd.read_csv(
    "data/processed/dmd_final.csv",
    dtype={"sujeto": str}
)

df = df[df["estado"] == "valido"].copy()
df = df.dropna(subset=columnas)
df = df[np.isfinite(df[columnas]).all(axis=1)]

partes = []

for sesion, grupo in df.groupby("sesion"):

    grupo = grupo.sort_values("tiempo").copy()

    referencia = grupo[grupo["zona"] == "front"].head(10)

    if len(referencia) < 10:
        print("Sesion sin calibracion:", sesion)
        continue

    base = referencia[columnas].median()

    grupo = grupo.drop(referencia.index)
    grupo[columnas] = grupo[columnas] - base

    partes.append(grupo)

datos = pd.concat(partes, ignore_index=True)

X = datos[columnas]
y = datos["zona"]
grupos = datos["sujeto"]

clases = sorted(y.unique())

assert len(clases) == 9

divisor = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=42
)

for train, test in divisor.split(X, y, grupos):

    if (
        set(y.iloc[train]) == set(clases)
        and set(y.iloc[test]) == set(clases)
    ):
        break
else:
    raise RuntimeError("Particion insuficiente")

X_train = X.iloc[train]
X_test = X.iloc[test]

y_train = y.iloc[train]
y_test = y.iloc[test]

g_train = grupos.iloc[train]
g_test = grupos.iloc[test]

assert not set(g_train) & set(g_test)

print("X:", X.shape)
print("y:", y.shape)
print("Train:", len(train))
print("Test:", len(test))

print("Conductores train:", sorted(g_train.unique()))
print("Conductores test:", sorted(g_test.unique()))

modelos = {
    "Naive Bayes": GaussianNB(),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=2
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(class_weight="balanced")
    )
}

cv = GroupKFold(n_splits=min(4, g_train.nunique()))

resultados = []

for nombre, modelo in modelos.items():

    print("\nEvaluando:", nombre, flush=True)

    pred = cross_val_predict(
        modelo,
        X_train,
        y_train,
        groups=g_train,
        cv=cv
    )

    resultados.append({
        "modelo": nombre,
        "accuracy": accuracy_score(y_train, pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_train, pred
        ),
        "f1_macro": f1_score(
            y_train, pred,
            labels=clases,
            average="macro",
            zero_division=0
        )
    })

tabla = pd.DataFrame(resultados).sort_values(
    "f1_macro", ascending=False
)

print("\n=== COMPARACION DE MODELOS ===")
print(tabla.to_string(index=False))

tabla.to_csv(
    "data/processed/dmd_comparacion_final.csv",
    index=False
)

ganador = tabla.iloc[0]["modelo"]

modelo = modelos[ganador]
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)

metricas = {
    "modelo": ganador,
    "accuracy": float(accuracy_score(y_test, pred)),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, pred)
    ),
    "f1_macro": float(
        f1_score(
            y_test, pred,
            labels=clases,
            average="macro",
            zero_division=0
        )
    ),
    "muestras_train": len(train),
    "muestras_test": len(test),
    "conductores_train": sorted(g_train.unique()),
    "conductores_test": sorted(g_test.unique()),
    "clases": clases
}

reporte = classification_report(
    y_test, pred, labels=clases,
    zero_division=0
)

matriz = confusion_matrix(
    y_test, pred, labels=clases
)

print("\n=== RESULTADOS FINALES ===")
print(json.dumps(metricas, indent=2))
print(reporte)
print(matriz)

Path("data/processed/dmd_metricas_final.json").write_text(
    json.dumps(metricas, indent=2)
)

Path("data/processed/dmd_reporte_final.txt").write_text(
    reporte
)

pd.DataFrame(
    matriz, index=clases, columns=clases
).to_csv("data/processed/dmd_matriz_confusion.csv")

salida = datos.iloc[test][[
    "sujeto", "sesion", "tiempo", "zona"
]].copy()

salida["prediccion"] = pred

salida.to_csv(
    "data/processed/dmd_predicciones_test.csv",
    index=False
)

joblib.dump({
    "modelo": modelo,
    "columnas": columnas,
    "metricas": metricas
}, "models/saferoute_final.joblib")

guardado = joblib.load("models/saferoute_final.joblib")

assert np.array_equal(
    guardado["modelo"].predict(X_test), pred
)

print("\nMODELO GUARDADO Y CARGADO CORRECTAMENTE")
