#ifndef FENSTER_H
#define FENSTER_H

#include <QTimer>
#include <QWidget>

// Unsere eigene Fensterklasse erbt von QWidget.
class Fenster : public QWidget
{
public:
    Fenster();

protected:
    void paintEvent(QPaintEvent *event) override;

private:
    void uhrAktualisieren();
    QTimer timer;
};

#endif
