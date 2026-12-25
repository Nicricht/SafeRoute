import pytest
from core.alertas import Monitor
from core.calibration import calibrar, corregir


def test_frente():
    assert Monitor().actualizar("front", 0) == "Normal"


@pytest.mark.parametrize("zona", [
    "left_mirror",
    "right_mirror",
    "center_mirror"
])
def test_espejos(zona):
    m = Monitor()
    m.actualizar(zona, 0)
    assert m.actualizar(zona, 0.5) == "Normal"


def test_advertencia():
    m = Monitor()
    for t in [0, 0.5, 1]:
        estado = m.actualizar("infotainment", t)
    assert estado == "Advertencia"


def test_alerta():
    m = Monitor()
    for t in [0, 0.5, 1, 1.5, 2]:
        estado = m.actualizar("infotainment", t)
    assert estado == "Alerta"


def test_recuperacion():
    m = Monitor()
    for t in [0, 0.5, 1, 1.5, 2]:
        m.actualizar("left", t)
    assert m.actualizar("front", 2.5) == "Normal"


def test_sin_rostro():
    assert Monitor().actualizar(None, 0) == "Indeterminado"


def test_interrupcion():
    m = Monitor()
    m.actualizar("left", 0)
    assert m.actualizar("left", 5) == "Normal"


def test_perdida_medicion():
    m = Monitor()
    m.actualizar("left", 0)
    m.actualizar("left", 0.5)
    m.actualizar(None, 1)
    assert m.actualizar("left", 1.5) == "Normal"


@pytest.mark.parametrize("angulo", [-30, 30])
def test_diagonal(angulo):
    base = calibrar([[angulo, 0, 0]] * 10)
    actual = corregir([angulo, 0, 0], base)
    assert actual.tolist() == [0, 0, 0]
