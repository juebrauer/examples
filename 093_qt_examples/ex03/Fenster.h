#ifndef FENSTER_H
#define FENSTER_H

#include <QCheckBox>
#include <QComboBox>
#include <QDateEdit>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QTextEdit>
#include <QWidget>

class Fenster : public QWidget
{
public:
    Fenster();

private:
    void bestellungAbschicken();

    QLineEdit name;
    QLineEdit adresse;
    QComboBox hauptgericht;
    QSpinBox portionen;
    QComboBox suesses;
    QCheckBox extraPlaetzchen;
    QCheckBox geschenkverpackung;
    QRadioButton rentierschlitten;
    QRadioButton expressSchlitten;
    QDateEdit lieferdatum;
    QTextEdit bemerkung;
    QPushButton abschicken;
    QLabel status;
};

#endif
