#ifndef FENSTER_H
#define FENSTER_H

#include <QLine>
#include <QPen>
#include <QPushButton>
#include <QWidget>
#include <vector>

// Unsere eigene Fensterklasse erbt von QWidget.
class Fenster : public QWidget
{
public:
    Fenster();

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    void linieHinzufuegen();

    // Jede Linie merkt sich ihre Endpunkte und ihren Zeichenstift.
    struct Linie
    {
        QLine koordinaten;
        QPen stift;
    };

    QPushButton button;
    std::vector<Linie> linien;
};

#endif
