# Nordpol-Lieferservice

Ein einfaches Bestellformular für Weihnachtsessen und Süßes. Nach dem Klick auf
**Bestellung abschicken** erscheint die Bestellung im Terminal. Name und
Lieferadresse müssen ausgefüllt sein. Es handelt sich um eine Simulation;
es wird nichts an einen echten Lieferdienst gesendet.

## Bauen und starten

Voraussetzungen unter Ubuntu installieren:

```bash
sudo apt install make g++ pkg-config qt6-base-dev
```

Im Ordner `093_qt_examples/ex03` ausführen:

```bash
make
./nordpol_lieferservice
```

Das Terminal geöffnet lassen, um die Bestellung zu sehen. `make clean` entfernt
die Programmdatei.

## Aufbau

- `main.cpp` erstellt die Anwendung und zeigt das Fenster.
- `Fenster.h` und `Fenster.cpp` enthalten die Oberfläche und reagieren auf den Klick.
- `Bestellung.h` und `Bestellung.cpp` enthalten die Klasse `Bestellung` mit ihren
  Daten und der Methode `ausgeben()`. Diese Klasse kennt keine Widgets.
- `Makefile` übersetzt die drei CPP-Dateien gemeinsam.

Die Daten der Bestellung sind bewusst einfache öffentliche Mitgliedsvariablen.
Das hält den Einstieg kurz und macht die Übertragung aus den Widgets sichtbar.
`ausgeben() const` bedeutet, dass die Ausgabe die Bestellung nicht verändert.

## Gezeigte Qt-Widgets

| Qt-Klasse | Aufgabe im Beispiel |
| --- | --- |
| `QWidget` | Fenster als eigene Klasse |
| `QLabel` | Überschrift, Feldbeschriftungen und Status |
| `QLineEdit` | Einzeilige Eingabe für Name und Adresse |
| `QComboBox` | Auswahl von Weihnachtsessen und Süßem |
| `QSpinBox` | Anzahl der Portionen zwischen 1 und 20 |
| `QCheckBox` | Zwei unabhängig wählbare Extras |
| `QGroupBox` | Sichtbare Gruppe für die Lieferart |
| `QRadioButton` | Genau eine der beiden Lieferarten |
| `QDateEdit` | Lieferdatum mit aufklappbarem Kalender |
| `QTextEdit` | Mehrzeilige Bemerkung |
| `QPushButton` | Bestellung abschicken |
| `QMessageBox` | Hinweis bei fehlendem Namen oder fehlender Adresse |

## Layouts statt fester Koordinaten

`QVBoxLayout` ordnet Elemente untereinander an. `QFormLayout` ordnet jeweils
Beschriftung und Eingabefeld nebeneinander an. So passt sich das Formular beim
Vergrößern des Fensters an. Layouts sind keine sichtbaren Widgets.

Die Layouts und die Überschrift werden mit `new` angelegt. Qt verwaltet sie
über ihre Elternobjekte und räumt sie beim Schließen auf. Die Eingabewidgets
sind wie in `ex02` Mitgliedsvariablen der Fensterklasse; dafür ist kein eigenes
`delete` nötig.

## Was passiert beim Abschicken?

1. `QObject::connect` verbindet den Klick mit `bestellungAbschicken()`.
2. Die Methode prüft Name und Lieferadresse.
3. Sie erstellt ein Objekt der Klasse `Bestellung`.
4. Sie liest die Widgets aus, etwa mit `text()`, `currentText()`, `value()`
   oder `isChecked()`, und speichert die Werte in der Bestellung.
5. `bestellung.ausgeben()` schreibt alle Angaben mit `std::cout` ins Terminal.

Das Formular bleibt ausgefüllt, damit man Werte ändern und erneut abschicken
kann. Eigene Signale und das `Q_OBJECT`-Makro werden hier noch nicht benötigt.
