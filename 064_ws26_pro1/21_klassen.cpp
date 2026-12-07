#include <iostream>
#include <string>

#include "Raum.h"



class Vorlesungsraum : public Raum
{
    private:
        bool hat_tafel;
        bool hat_beamer;
        bool ist_gestuft;

    public:
        Vorlesungsraum(std::string n,
                       double f,
                       bool tafel,
                       bool beamer,
                       bool gestuft) :
                            Raum(n,f),
                            hat_tafel(tafel),
                            hat_beamer(beamer),
                            ist_gestuft(gestuft)
        {
            
        }


        void zeige_infos()
        {
            Raum::zeige_infos();
            std::cout << this->get_nummer();
            std::cout << "Tafel  : " << this->hat_tafel   << std::endl;
            std::cout << "Beamer : " << this->hat_beamer  << std::endl;
            std::cout << "Gestuft: " << this->ist_gestuft << std::endl;
        }
};



int main()
{
    std::cout << "Hello World!\n";

    int a = 123;
    float b = 2.34;

    std::cout << a << " " << b << std::endl;

    Raum lager("L001", 18.5);

    Vorlesungsraum r1("S0.12b", 70.5, true, true, false);

    r1.zeige_infos();

}