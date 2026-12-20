#include "Bestellung.h"
#include <iostream>

void Bestellung::ausgeben() const
{
    std::cout << "\n=== Neue Bestellung beim Nordpol-Lieferservice ===\n"
              << "Name: " << name.toStdString() << '\n'
              << "Lieferadresse: " << adresse.toStdString() << '\n'
              << "Weihnachtsessen: " << hauptgericht.toStdString() << '\n'
              << "Portionen: " << portionen << '\n'
              << "Süßes: " << suesses.toStdString() << '\n'
              << "Extra Plätzchen: " << (extraPlaetzchen ? "Ja" : "Nein") << '\n'
              << "Geschenkverpackung: " << (geschenkverpackung ? "Ja" : "Nein") << '\n'
              << "Lieferart: " << lieferart.toStdString() << '\n'
              << "Lieferdatum: " << lieferdatum.toString("dd.MM.yyyy").toStdString() << '\n'
              << "Bemerkung: " << bemerkung.toStdString() << '\n'
              << "================================================\n" << std::flush;
}
