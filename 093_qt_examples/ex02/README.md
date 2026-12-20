# Qt-Mini-Beispiel: Eine eigene Fensterklasse

Wie in `ex01` gibt jeder Klick auf **Sage was!** den Text **Frohe Weihnachten!**
im Terminal aus. Hier ist das Fenster eine eigene Klasse namens `Fenster`.

## Bauen und starten

Voraussetzungen unter Ubuntu installieren:

```bash
sudo apt install make g++ pkg-config qt6-base-dev
```

Im Terminal in den Ordner `093_qt_examples/ex02` wechseln und ausführen:

```bash
make
./qt_klassen_beispiel
```

Mit `make clean` wird die Programmdatei entfernt. Das Makefile übersetzt beide
CPP-Dateien gemeinsam. Wenn sich eine der Quelldateien, der Header oder das
Makefile ändert, baut `make` das Programm neu.

## Die drei C++-Dateien

- `main.cpp` startet die Anwendung, erstellt ein `Fenster` und zeigt es an.
- `Fenster.h` deklariert die Klasse: ihren Konstruktor, die Methode `sageWas()`
  und den Button als Mitgliedsvariable. Der Include-Guard (`#ifndef` bis
  `#endif`) verhindert mehrfaches Einbinden der Klassendeklaration.
- `Fenster.cpp` enthält den Konstruktor und die Methode `sageWas()`.

## Die wichtigsten neuen Stellen

`class Fenster : public QWidget` bedeutet, dass unsere Klasse von `QWidget`
erbt. Dadurch kann sie dessen Methoden wie `resize()` und `show()` verwenden.

`Fenster::Fenster()` ist der Konstruktor. Er wird beim Erstellen des Objekts
`Fenster fenster;` automatisch ausgeführt und richtet die Oberfläche ein.

Mit `: button("Sage was!", this)` wird der Button in der Initialisierungsliste
des Konstruktors erstellt. `this` ist ein Zeiger auf das aktuelle Fenster und
macht es zum übergeordneten Widget des Buttons. Der Button ist eine normale
Mitgliedsvariable; ein eigenes `new` oder `delete` ist hier nicht nötig.

`QObject::connect(&button, &QPushButton::clicked, this, &Fenster::sageWas)`
verbindet den Klick mit der Methode unseres Fensterobjekts. `sageWas()` ist
`private`, weil sie nur innerhalb der Klasse verwendet werden soll.

Für diese Verbindung mit einer gewöhnlichen Mitgliedsfunktion brauchen wir
kein `Q_OBJECT`-Makro und keinen zusätzlichen Qt-Codegenerierungsschritt.
Position und Größe des Buttons bleiben wie in `ex01` fest vorgegeben.
