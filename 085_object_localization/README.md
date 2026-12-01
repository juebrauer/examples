# CNN-Demo: Objektlokalisierung mit Klassen-Anfrage

Ein kleines PySide6-Beispiel für Studierende: Das Netz erhält **ein Bild und
eine gewünschte Klasse** und schätzt `(x1, y1, x2, y2)` einer achsenparallelen
Bounding Box. Zusätzlich gibt es einen Präsenzwert, weil die gesuchte Klasse
auch fehlen darf. Eine Box kann auch bei gedrehten Formen achsenparallel sein.

## Starten

```bash
cd 085_object_localization
python -m pip install -r requirements.txt
python main.py
```

Es werden keine Datensätze oder Modellgewichte heruntergeladen. Das Training
läuft auf der CPU; eine GPU ist nicht nötig. Das Modell bleibt im Arbeitsspeicher.

## Bedienung

1. Mit **Neues Modell trainieren** ein zufällig initialisiertes CNN trainieren.
   Standard: 2.500 Bilder und 35 Epochen. Die Laufzeit hängt von der CPU ab.
2. Die Tabelle zeigt den Trainingsfehler und die Qualität auf 256 separaten
   Validierungsbildern. Schon nach jeder fertigen Epoche lässt sich testen.
3. **Neues, ungesehenes Testbild** erzeugt ein unabhängiges Bild. Die Auswahl
   **Gesuchte Klasse** fragt dasselbe Bild nach Dreieck, Kreis oder Rechteck ab.
4. Orange zeigt die geschätzte Box, grün gestrichelt die tatsächliche Box.
   Die grüne Box lässt sich ausblenden. Bei Präsenzwert < 0,5 wird die
   vorhergesagte Box ausgeblendet und die Klasse als fehlend gemeldet.
5. **Training stoppen** behält den letzten vollständig trainierten Epochenstand.
   Ein erneuter Start trainiert ein neues Modell von Anfang an.

## Aufbau

| Datei | Aufgabe |
| --- | --- |
| `data.py` | Zufallsbilder, Labels und Box-Überlappung (IoU) |
| `model.py` | CNN, Verlustfunktion, Training und Vorhersage; ohne Qt |
| `ui.py` | Oberfläche, Box-Darstellung und Training im Hintergrundthread |
| `main.py` | Einstiegspunkt |
| `test_demo.py` | Prüfungen für Labels, Klassen-Anfragen und Qt-Lebenszyklus |

### Daten

Die Bilder sind 64 × 64 Pixel groß und enthalten maximal je ein Dreieck,
einen Kreis und ein Rechteck. Jede Klasse wird mit Wahrscheinlichkeit 15 %
weggelassen; auch ein leeres Bild ist möglich. Größen, Positionen, Grautöne
und Winkel variieren. Die Grautöne sind unabhängig von der Klasse: Das Netz
muss die Form auswerten. Bei einem Kreis ist die Orientierung nicht sichtbar.

Für einen übersichtlichen Einstieg überdecken sich die Formen nicht. Falls
nach 100 Platzierungsversuchen kein Platz gefunden wird, fehlt die Form ebenfalls.
Die Zielbox kommt direkt aus der tatsächlich gezeichneten Pixelmaske.
`x2` und `y2` bezeichnen die exklusiven rechten/unteren Grenzen; der mögliche
Koordinatenbereich im UI ist 0 bis 64, der Ursprung liegt links oben.

Training und Validierung verwenden unterschiedliche feste Zufalls-Seeds.
Interaktive Testbilder verwenden einen eigenen zufälligen Seed. Zusätzlich
werden ihre Bild-Hashes gegen sämtliche Trainings- und Validierungsbilder
geprüft, damit keine identische Szene als interaktives Testbild erscheint.

### Modell und Training

```text
Bild [1,64,64] → 3 × (Conv → ReLU → MaxPool) → Flatten → 256 Merkmale
                                                                         ↓
                                                        Linear → ReLU → Linear
                                                                         ↓
                                                  3 Kandidaten mit je 5 Werten
                                                                         ↓
Klassen-ID → One-Hot-Vektor [3] ───────────────────────→ gewünschten auswählen
                                                                         ↓
                                                   4 Boxwerte + 1 Präsenz-Logit
```

`Flatten` bewahrt räumliche Information. Das ist bei einer Koordinatenschätzung
wichtig. Drei Kandidaten machen die Zuordnung zu den Klassen beim Lernen
einfacher als ein gemeinsamer Regressionskopf mit angehängter Klassen-ID.
Der öffentliche Modellaufruf `model(images, class_ids)` erhält beide Inputs
und liefert nur die jeweils angefragte Box mit Präsenz-Logit zurück.
Eine Sigmoid-Funktion begrenzt die Boxwerte auf `[0, 1]`; Min/Max
ordnet die beiden Ecken. Das UI multipliziert die Werte mit der Bildgröße.

Jedes Trainingsbild wird nach allen drei Klassen gefragt. Der CNN-Encoder
wird dabei nur einmal pro Bild ausgeführt. Die Gradienten stammen aus
`20 × mittlerer quadratischer Boxfehler + binärer Präsenz-Kreuzentropie`.
Fehlende Formen tragen nur zum Präsenzfehler bei. Adam aktualisiert die Gewichte.

Die UI erhält nach jeder Epoche eine unabhängige Modellkopie. Dadurch greift
die Inferenz nicht auf Gewichte zu, die der Trainings-Thread gerade verändert.

**Val-IoU** misst die mittlere Box-Überlappung bei tatsächlich vorhandenen
Objekten, unabhängig vom Präsenzwert. **Val-Präsenz** misst die korrekte
Vorhanden/Fehlt-Entscheidung über alle Klassen-Anfragen. IoU = 1 bedeutet
identische Boxen, IoU = 0 keine Überlappung. Präsenzwerte sind keine kalibrierten
Sicherheiten. Frühe oder kurze Trainingsläufe können falsche Boxen liefern.

Das Beispiel ist eine einfache Regression für diese synthetische Bildwelt,
kein Detektor für Fotos oder mehrere Objekte derselben Klasse.

Ein geprüfter Lauf mit den Standardwerten erreichte nach 35 Epochen 61,4 %
Val-IoU und 98,6 % Val-Präsenz. Auf 300 zusätzlich erzeugten Bildern mit Seed
987654 waren es 62,5 % IoU und 98,0 % Präsenzgenauigkeit. Das zeigt brauchbare,
aber noch ungenaue Boxen; mehr Trainingsbilder lassen sich im UI einstellen.
Geprüfte Umgebung: Python 3.12.3, PyTorch 2.9.1 und PySide6 6.9.1.

## Prüfungen ohne sichtbares Fenster

```bash
QT_QPA_PLATFORM=offscreen python -m unittest -v test_demo.py
```
