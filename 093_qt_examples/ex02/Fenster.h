#ifndef FENSTER_H
#define FENSTER_H

#include <QPushButton>
#include <QWidget>

// Unsere eigene Fensterklasse erbt von QWidget.
class Fenster : public QWidget
{
public:
    Fenster();

private:
    void sageWas();
    QPushButton button;
};

#endif
