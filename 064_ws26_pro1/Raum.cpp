#include "Raum.h"

#include <iostream>
#include <string>

Raum::Raum(std::string n, double f)
{
    this->nummer = n;
    this->flaeche = f;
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
