import pytest
from core.alertas import Monitor


@pytest.mark.parametrize("zona", [
    "left_mirror",
    "right_mirror",
    "center_mirror"
])
def test_tiempos_retrovisores(zona):

    monitor = Monitor()

    for t in [0, 0.5, 1, 1.5, 1.99]:
        assert monitor.actualizar(zona, t) == "Normal"

    for t in [2, 2.5, 2.99]:
        assert monitor.actualizar(zona, t) == "Advertencia"

    assert monitor.actualizar(zona, 3) == "Alerta"

    assert monitor.actualizar("front", 3.5) == "Normal"
