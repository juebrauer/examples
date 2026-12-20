#ifndef BESTELLUNG_H
#define BESTELLUNG_H

#include <QDate>
#include <QString>

// Die Bestellung speichert nur Daten. Sie kennt das Fenster nicht.
class Bestellung
{
public:
    QString name;
    QString adresse;
    QString hauptgericht;
    int portionen = 1;
    QString suesses;
    bool extraPlaetzchen = false;
    bool geschenkverpackung = false;
    QString lieferart;
    QDate lieferdatum;
    QString bemerkung;

    void ausgeben() const;
};

#endif
