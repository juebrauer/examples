class Raum:

    def __init__(self, n, f):
        self.name = n
        self.flaeche = f

    def zeige_infos(self):
        print("Hier alle Rauminfos:")
        print(f"Raumnummer: {self.name}")
        print(f"Fläche    : {self.flaeche}")


class Vorlesungsraum(Raum):

    def __init__(self, n, f, tafel, beamer, gestuft):
        Raum.__init__(self, n, f)
        self.hat_tafel = tafel
        self.hat_beamer = beamer
        self.ist_gestuft = gestuft

    def zeige_infos(self):
        Raum.zeige_infos(self)
        print(f"Tafel  : {self.hat_tafel}")
        print(f"Beamer : {self.hat_beamer}")
        print(f"Gestuft: {self.ist_gestuft}")


r1 = Vorlesungsraum("S0.12b", 70.5, True, True, False)

r2 = Vorlesungsraum("S0.11", 81, True, True, True)
