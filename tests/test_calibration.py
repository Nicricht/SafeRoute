
from core.calibration import calibrar, corregir, zona

posiciones = {
    "frente": [0, 0, 0],
    "izquierdo": [-25, 2, 0],
    "derecho": [40, 3, 0],
    "central": [15, -10, 0]
}

def test_calibrar():
    assert calibrar([[-30, 2, 1]]).tolist() == [-30, 2, 1]

def test_corregir():
    assert corregir([-30, 2, 1], [-30, 2, 1]).tolist() == [0, 0, 0]

def test_frente():
    assert zona([0, 0, 0], posiciones) == "frente"

def test_izquierdo():
    assert zona([-23, 2, 0], posiciones) == "izquierdo"

def test_fuera():
    assert zona([80, 0, 0], posiciones) == "fuera_de_zona"
