# Qt-Mini-Beispiel: Zufällige Linien zeichnen

Das Fenster ist eine eigene Klasse namens `Fenster`. Jeder Klick auf
**Zufällige Linie zeichnen** fügt unterhalb des Buttons eine weitere Linie
hinzu: Beide Endpunkte, die RGB-Farbe und die Dicke (1 bis 10 Pixel) werden
zufällig gewählt. Bisherige Linien bleiben erhalten.

## Bauen und starten

Voraussetzungen unter Ubuntu installieren:

```bash
sudo apt install make g++ pkg-config qt6-base-dev
```

Im Terminal in den Ordner `093_qt_examples/ex04` wechseln und ausführen:

```bash
make
./zufallslinien
```

Mit `make clean` wird die Programmdatei entfernt.

## Die drei C++-Dateien

- `main.cpp` startet die Anwendung, erstellt ein `Fenster` und zeigt es an.
- `Fenster.h` deklariert die Fensterklasse, den Button und die Liste der Linien.
  Die kleine Struktur `Linie` speichert Endpunkte und Zeichenstift zusammen.
- `Fenster.cpp` richtet das Fenster ein, erzeugt zufällige Linien und zeichnet sie.

## Die wichtigsten neuen Stellen

`QObject::connect` verbindet das Signal `clicked` des Buttons mit der Methode
`linieHinzufuegen()`. Wie in `ex02` brauchen wir dafür weder `Q_OBJECT` noch
einen zusätzlichen Qt-Codegenerierungsschritt.

`QRandomGenerator::global()` liefert den Zufallszahlengenerator von Qt.
`bounded(a, b)` erzeugt eine ganze Zahl ab `a` und kleiner als `b`.
Für die drei Farbkanäle verwenden wir jeweils `bounded(256)`, also 0 bis 255.
Die Koordinaten richten sich nach der aktuellen Fenstergröße. Der Bereich
für den Button bleibt frei; die Mindestgröße sichert gültige Zufallsbereiche.

`QLine` beschreibt eine Linie durch zwei Endpunkte. `QPen` legt Farbe und
Dicke fest. Beide Werte werden in einem `std::vector<Linie>` gespeichert.

`update()` fordert ein Neuzeichnen an. Qt ruft anschließend `paintEvent()`
auf. Dort zeichnet ein `QPainter` zuerst den weißen Hintergrund und danach
alle gespeicherten Linien. `Antialiasing` glättet die Kanten.

Wir zeichnen also in `paintEvent()`, weil Qt das Fenster auch selbstständig
neu zeichnen kann, etwa nach dem Vergrößern oder Wiederherstellen. Durch das
Speichern verschwinden die Linien dabei nicht. Ihre Pixelkoordinaten bleiben
unverändert: Beim Verkleinern können Teile außerhalb des Fensters liegen;
beim erneuten Vergrößern werden sie wieder sichtbar.
