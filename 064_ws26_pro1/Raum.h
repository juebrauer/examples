#include <string>

class Raum
{
    // Zugriffspezifizierer (access specifier):
    private:

        std::string nummer;
        double flaeche;

        
    public:

        // Konstruktor der Klasse Raum
        Raum(std::string n, double f);

        std::string get_nummer();

        void zeige_infos();
};
