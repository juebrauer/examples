#include "Fenster.h"

#include <QPainter>
#include <QTime>

Fenster::Fenster()
{
    setWindowTitle("Analoge Uhr mit Qt");
    resize(400, 400);
    setMinimumSize(200, 200);

    // Jede Sekunde ein Neuzeichnen der Uhr anfordern.
    QObject::connect(&timer, &QTimer::timeout,
                     this, &Fenster::uhrAktualisieren);
    timer.start(1000);
}

void Fenster::uhrAktualisieren()
{
    update();
}

void Fenster::paintEvent(QPaintEvent *)
{
    QPainter painter(this);
    painter.fillRect(rect(), Qt::white);
    painter.setRenderHint(QPainter::Antialiasing);

    // Der Ursprung liegt in der Fenstermitte. Einheitliche Skalierung
    // sorgt dafür, dass die Uhr auch in einem breiten Fenster rund bleibt.
    int seite = qMin(width(), height());
    painter.translate(width() / 2.0, height() / 2.0);
    painter.scale(seite / 220.0, seite / 220.0);

    painter.setPen(QPen(Qt::black, 2));
    painter.drawEllipse(QPointF(0, 0), 100, 100);

    // 60 Striche am Zifferblatt, davon zwölf längere Stundenmarkierungen.
    painter.save();
    for (int i = 0; i < 60; ++i) {
        int laenge = (i % 5 == 0) ? 10 : 4;
        painter.drawLine(0, -95, 0, -95 + laenge);
        painter.rotate(6);
    }
    painter.restore();

    QTime zeit = QTime::currentTime();

    // Stundenzeiger: schwarz und kurz. Minuten werden mitberücksichtigt.
    painter.save();
    painter.rotate(30.0 * (zeit.hour() % 12 + zeit.minute() / 60.0));
    painter.setPen(QPen(Qt::black, 6, Qt::SolidLine, Qt::RoundCap));
    painter.drawLine(0, 0, 0, -50);
    painter.restore();

    // Minutenzeiger: grün und etwas länger.
    painter.save();
    painter.rotate(6.0 * (zeit.minute() + zeit.second() / 60.0));
    painter.setPen(QPen(Qt::green, 4, Qt::SolidLine, Qt::RoundCap));
    painter.drawLine(0, 0, 0, -72);
    painter.restore();

    // Sekundenzeiger: rot, dünn und am längsten.
    painter.save();
    painter.rotate(6.0 * zeit.second());
    painter.setPen(QPen(Qt::red, 2, Qt::SolidLine, Qt::RoundCap));
    painter.drawLine(0, 0, 0, -82);
    painter.restore();

    painter.setPen(Qt::NoPen);
    painter.setBrush(Qt::black);
    painter.drawEllipse(QPointF(0, 0), 3, 3);
}
