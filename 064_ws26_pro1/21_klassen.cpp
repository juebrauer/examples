#include <iostream>
#include <string>

#include "Raum.h"



class Vorlesungsraum : public Raum
{
    private:
        bool hat_tafel;
        bool hat_beamer;
        bool ist_gestuft;
        Vorlesungsraum* ersatzraum;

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

        ~Vorlesungsraum()
        {
            std::cout << "Ich räume alle Resourcen auf"
                      << " für Raum " << get_nummer() << std::endl;
        }


        void zeige_infos()
        {
            Raum::zeige_infos();
            std::cout << "Tafel  : " << this->hat_tafel   << std::endl;
            std::cout << "Beamer : " << this->hat_beamer  << std::endl;
            std::cout << "Gestuft: " << this->ist_gestuft << std::endl;
            
        }

        void setze_ersatzraum(Vorlesungsraum* ptr_ersatzraum)
        {
            this->ersatzraum = ptr_ersatzraum;
        }

        void zeige_ersatzraum()
        {
            std::cout << "Ersatzraum:" << std::endl;
            std::cout << "----------------" << std::endl;
            if (this->ersatzraum != nullptr) 
                this->ersatzraum->zeige_infos();
            else
            {
                std::cout << "Es gibt keinen Ersatzraum!" << std::endl;
            }
            std::cout << "----------------" << std::endl;
        }
};




int main()
{
    Vorlesungsraum* r1 = new Vorlesungsraum("S0.12b", 70.5, true, true, false);

    Vorlesungsraum* r2 = new Vorlesungsraum("S0.11", 100.2, true,true,true);
    
    r1->setze_ersatzraum(r2);
    r1->zeige_infos();
    r1->zeige_ersatzraum();

    
    //delete r1;
    //delete r2;

    
}