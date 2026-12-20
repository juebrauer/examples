# Mini-Beispiel: Ein Fenster und ein Button mit Qt

Die App zeigt ein Fenster mit einem Button **Sage was!**. Jeder Klick darauf
ruft die Hilfsfunktion `sageWas()` auf, die **Frohe Weihnachten!** im Terminal
ausgibt. Das Fenster bleibt dabei geöffnet. Der gesamte C++-Code steht in
`main.cpp`. Eigene Klassen sind für dieses Beispiel nicht nötig.

## Bauen und starten

Voraussetzungen unter Linux: `make`, `g++`, `pkg-config` und die Entwicklungsdateien
von Qt 6 (Modul Widgets).

Im Terminal in diesen Ordner (`093_qt_examples/ex01`) wechseln und ausführen:

```bash
make
./qt_mini_beispiel
```

Das `Makefile` enthält den `g++`-Befehl, der `main.cpp` in das ausführbare Programm
`qt_mini_beispiel` übersetzt. `make` baut es nur neu, wenn sich `main.cpp` oder
das `Makefile` geändert hat. Mit `make clean` lässt sich das Programm entfernen.

`pkg-config` liefert die benötigten Optionen für die Qt-Header und Bibliotheken.
Make setzt diese Optionen durch `$(shell ...)` in den Compiler-Aufruf ein.

## Die wichtigsten Bausteine

- `QApplication` verwaltet die Anwendung und verarbeitet ihre Ereignisse.
- `QWidget` dient hier als Fenster.
- `QPushButton` erstellt einen Button. `&fenster` macht ihn zum Kind des Fensters.
- `QObject::connect` verbindet das Signal `clicked` des Buttons mit der
  Hilfsfunktion `sageWas()`: Bei jedem Klick gibt sie den Weihnachtsgruß über
  `std::cout` im Terminal aus.
- `show()` zeigt das Fenster an; `app.exec()` startet die Ereignisschleife.

Die Position und Größe des Buttons sind bewusst fest vorgegeben, um den Code
kurz zu halten.
