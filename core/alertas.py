class Monitor:

    ESPEJOS = {
        "left_mirror",
        "right_mirror",
        "center_mirror"
    }

    ZONAS = ESPEJOS | {
        "front", "front_right", "left",
        "right", "infotainment", "steering_wheel"
    }

    def __init__(self):
        self.inicio = None
        self.ultimo = None

    def actualizar(self, zona, tiempo):

        if self.ultimo is not None:
            diferencia = tiempo - self.ultimo

            if diferencia > 0.75 or diferencia < 0:
                self.inicio = None

        self.ultimo = tiempo

        if zona not in self.ZONAS:
            self.inicio = None
            return "Indeterminado"

        if zona == "front":
            self.inicio = None
            return "Normal"

        if self.inicio is None:
            self.inicio = tiempo

        duracion = tiempo - self.inicio

        if duracion >= (3 if zona in self.ESPEJOS else 2):
            return "Alerta"

        if duracion >= (2 if zona in self.ESPEJOS else 1):
            return "Advertencia"

        return "Normal"
