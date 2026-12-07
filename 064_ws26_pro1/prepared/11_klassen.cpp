// g++ -std=c++11 -Wall -Wextra -pedantic 11_klassen.cpp -o 11_klassen

#include <iostream>
#include <string>

class Raum
{
private:
    std::string nummer;
    double flaeche;

public:
    // Konstruktor: heißt wie die Klasse, hat keinen Rückgabetyp und wird beim
    // Erzeugen eines Objekts automatisch aufgerufen.
    Raum(std::string neueNummer, double neueFlaeche)
        : nummer(neueNummer), flaeche(neueFlaeche)
    {
        // Die Initialisierungsliste nach ':' gibt den Membern ihre Startwerte.
        std::cout << "Konstruktor Raum: " << nummer << "\n";
    }

    // Destruktor: ~Klassenname, ohne Parameter und ohne Rückgabetyp.
    // Wird automatisch aufgerufen, wenn die Lebensdauer des Objekts endet.
    // virtual sorgt auch beim späteren Löschen über einen Raum-Zeiger dafür,
    // dass der Destruktor einer abgeleiteten Klasse zuerst aufgerufen wird.
    virtual ~Raum()
    {
        std::cout << "Destruktor Raum: " << nummer << "\n";
    }
    
    // const am Ende bedeutet: Die Methode verändert das Objekt nicht.
    void zeigeInfo() const
    {
        std::cout << "Raum " << nummer << ", Flaeche: " << flaeche << " m²\n";
    }

    std::string getNummer() const
    {
        return nummer;
    }
};

// 2. Vererbung: Ein Vorlesungsraum IST EIN Raum.
// public Raum: Die öffentlichen Methoden von Raum bleiben öffentlich nutzbar.
class Vorlesungsraum : public Raum
{
private:
    int sitzplaetze;

public:
    Vorlesungsraum(std::string neueNummer, double neueFlaeche, int neueSitzplaetze)
        : Raum(neueNummer, neueFlaeche), sitzplaetze(neueSitzplaetze)
    {
        std::cout << "Konstruktor Vorlesungsraum: " << getNummer() << "\n";
    }

    // override: Der Compiler prüft, dass wir einen virtuellen Destruktor
    // der Basisklasse überschreiben.
    ~Vorlesungsraum() override
    {
        std::cout << "Destruktor Vorlesungsraum: " << getNummer() << "\n";
    }

    void zeigeSitzplaetze() const
    {
        std::cout << "Sitzplaetze: " << sitzplaetze << "\n";
    }
};

// 3. Ein Buero IST ebenfalls EIN Raum, hat aber andere zusätzliche Daten.
class Buero : public Raum
{
private:
    std::string mitarbeiter;

public:
    Buero(std::string neueNummer, double neueFlaeche, std::string neuerMitarbeiter)
        : Raum(neueNummer, neueFlaeche), mitarbeiter(neuerMitarbeiter)
    {
        std::cout << "Konstruktor Buero: " << getNummer() << "\n";
    }

    ~Buero() override
    {
        std::cout << "Destruktor Buero: " << getNummer() << "\n";
    }

    void zeigeMitarbeiter() const
    {
        std::cout << "Mitarbeiter: " << mitarbeiter << "\n";
    }

    // Eine Methode kann den Zustand des Objekts verändern (hier ohne const).
    void setMitarbeiter(std::string neuerMitarbeiter)
    {
        mitarbeiter = neuerMitarbeiter;
    }
};

int main()
{
    std::cout << "=== 1. Ein Objekt der Basisklasse erzeugen ===\n";
    Raum lager("L001", 18.5);
    lager.zeigeInfo(); // Mit dem Punkt greifen wir auf öffentliche Member zu.

    std::cout << "\n=== 2. Abgeleitete Objekte in einem eigenen Block ===\n";
    {
        Vorlesungsraum hoersaal("H101", 120.0, 80);
        Buero buero("B205", 22.0, "Frau Meier");

        std::cout << "\n--- Geerbte und eigene Methoden aufrufen ---\n";
        hoersaal.zeigeInfo();        // Von Raum geerbt.
        hoersaal.zeigeSitzplaetze(); // Nur in Vorlesungsraum definiert.

        buero.zeigeInfo();           // Ebenfalls von Raum geerbt.
        buero.zeigeMitarbeiter();    // Nur in Buero definiert.

        std::cout << "\n--- Einen Member ueber eine Methode aendern ---\n";
        buero.setMitarbeiter("Herr Schulz");
        buero.zeigeMitarbeiter();

        // buero.mitarbeiter = "Herr Schulz"; // Fehler: Member ist private.
        // buero.zeigeSitzplaetze();          // Fehler: kein Member von Buero.

        std::cout << "\n=== 3. Blockende: buero, dann hoersaal abbauen ===\n";
    }
    // Lokale Objekte werden in umgekehrter Reihenfolge ihrer Erzeugung zerstört.
    // Pro abgeleitetem Objekt: zuerst der abgeleitete Destruktor, dann ~Raum().

    std::cout << "\n=== 4. Ende von main: Jetzt wird lager abgebaut ===\n";
    return 0;
}

