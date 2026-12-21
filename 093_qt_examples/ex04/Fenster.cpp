#include "Fenster.h"

#include <QColor>
#include <QPainter>
#include <QRandomGenerator>

Fenster::Fenster()
    : button("Zufällige Linie zeichnen", this)
{
    setWindowTitle("Zufällige Linien mit Qt");
    resize(640, 480);
    setMinimumSize(320, 200);

    button.setGeometry(20, 20, 240, 40);

    QObject::connect(&button, &QPushButton::clicked,
                     this, &Fenster::linieHinzufuegen);
}

void Fenster::linieHinzufuegen()
{
    QRandomGenerator *zufall = QRandomGenerator::global();

    // bounded(a, b) liefert ganze Zahlen von a bis einschließlich b - 1.
    // Unter dem Button und mit etwas Abstand zum Fensterrand zeichnen.
    int x1 = zufall->bounded(10, width() - 10);
    int y1 = zufall->bounded(80, height() - 10);
    int x2 = zufall->bounded(10, width() - 10);
    int y2 = zufall->bounded(80, height() - 10);

    // Zwei verschiedene Endpunkte sorgen dafür, dass es eine Linie wird.
    while (x1 == x2 && y1 == y2) {
        x2 = zufall->bounded(10, width() - 10);
        y2 = zufall->bounded(80, height() - 10);
    }

    int rot = zufall->bounded(256);
    int gruen = zufall->bounded(256);
    int blau = zufall->bounded(256);
    int dicke = zufall->bounded(1, 11); // 1 bis 10 Pixel.

    Linie linie;
    linie.koordinaten = QLine(x1, y1, x2, y2);
    linie.stift = QPen(QColor(rot, gruen, blau), dicke);
    linien.push_back(linie);

    // Qt auffordern, das Fenster neu zu zeichnen.
    update();
}

void Fenster::paintEvent(QPaintEvent *)
{
    // Ein QPainter auf einem Widget gehört in dessen paintEvent().
    QPainter painter(this);
    painter.fillRect(rect(), Qt::white);
    painter.setRenderHint(QPainter::Antialiasing);

    // Alle gespeicherten Linien bei jedem Neuzeichnen wieder darstellen.
    for (const Linie &linie : linien) {
        painter.setPen(linie.stift);
        painter.drawLine(linie.koordinaten);
    }
}
