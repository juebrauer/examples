#include "Raum.h"

#include <iostream>
#include <string>

/*
Raum::Raum()
{

}
*/

Raum::Raum(std::string nummer, double flaeche)
{
    this->nummer = nummer;
    this->flaeche = flaeche;
}

std::string Raum::get_nummer()
{
    return this->nummer;
}

void Raum::zeige_infos()
{
    std::cout << "Hier alle Rauminfos:" << std::endl;
    std::cout << "Raumnummer: " << this->nummer  << std::endl;
    std::cout << "Fläche    : " << this->flaeche << std::endl;
}
