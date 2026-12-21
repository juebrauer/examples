#include <string>

class Raum
{
    // Zugriffspezifizierer (access specifier):
    private:

        std::string nummer;
        double flaeche;

        
    public:

        //Raum();

        // Konstruktor der Klasse Raum
        Raum(std::string nummer, double flaeche);

        std::string get_nummer();

        void zeige_infos();
};
