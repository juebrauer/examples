# Qt-Mini-Beispiel: Analoge Uhr

Das Fenster zeigt die aktuelle lokale Uhrzeit als analoge Uhr:

- Schwarzer Zeiger: Stunden
- Grüner Zeiger: Minuten
- Roter Zeiger: Sekunden

Die Uhr wird jede Sekunde neu gezeichnet. Ihre Größe passt sich dem Fenster an.

## Bauen und starten

Voraussetzungen unter Ubuntu installieren:

```bash
sudo apt install make g++ pkg-config qt6-base-dev
```

Im Terminal in den Ordner `093_qt_examples/ex05` wechseln und ausführen:

```bash
make
./analoge_uhr
```

Mit `make clean` wird die Programmdatei entfernt.

## Die drei C++-Dateien

- `main.cpp` startet die Anwendung, erstellt ein `Fenster` und zeigt es an.
- `Fenster.h` deklariert die Fensterklasse und den Timer.
- `Fenster.cpp` richtet den Timer ein und zeichnet die Uhr.

## Die wichtigsten neuen Stellen

`QTimer` sendet nach `start(1000)` etwa jede Sekunde das Signal `timeout`.
`QObject::connect` verbindet dieses Signal mit der Methode
`uhrAktualisieren()`. Diese fordert mit `update()` ein Neuzeichnen an.
Wie in den anderen Beispielen brauchen wir kein `Q_OBJECT`.

`QTime::currentTime()` liefert die aktuelle lokale Uhrzeit. In `paintEvent()`
liest die Uhr diese Zeit und zeichnet mit `QPainter` das Zifferblatt und die
drei Zeiger auf einen weißen Hintergrund.

`translate()` verschiebt den Ursprung in die Fenstermitte. `scale()` passt die
Zeichnung an die kleinere Fensterseite an. Dadurch bleibt das Zifferblatt rund.

Jeder Zeiger ist zunächst eine Linie vom Mittelpunkt nach oben. `rotate()`
dreht sie im Uhrzeigersinn: 6 Grad pro Sekunde beziehungsweise Minute und
30 Grad pro Stunde. Beim Stundenzeiger fließen auch die Minuten ein, beim
Minutenzeiger die Sekunden. So stehen die Zeiger auch zwischen den Markierungen.

`save()` merkt sich den Zustand des Painters vor jeder Drehung. `restore()`
stellt ihn wieder her, damit die nächste Drehung unabhängig davon erfolgt.
