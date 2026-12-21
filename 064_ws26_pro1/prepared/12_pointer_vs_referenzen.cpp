// Bauen:  g++ -std=c++11 -Wall -Wextra -pedantic 12_pointer_vs_referenzen.cpp -o 12_pointer_vs_referenzen
// Start:  ./12_pointer_vs_referenzen

#include <iostream>

int main()
{
    int a = 10;
    int b = 20;

    // Pointer: speichert die Adresse einer Variablen.
    // &a liefert die Adresse von a; *pointer greift auf den Wert dort zu.
    int* pointer = &a;

    // Referenz: ein weiterer Name fuer eine vorhandene Variable.
    // Hier gehoert das & zur Deklaration einer Referenz.
    int& referenz = a;

    std::cout << "Am Anfang: a = " << a << ", b = " << b << "\n";

    *pointer = 11;  // Aendert a ueber den Pointer.
    std::cout << "Nach *pointer = 11: a = " << a << "\n";

    referenz = 12;  // Aendert a ueber seinen weiteren Namen.
    std::cout << "Nach referenz = 12: a = " << a << "\n";

    // Ein Pointer kann danach auf eine andere Variable zeigen.
    pointer = &b;
    *pointer = 30;
    std::cout << "Pointer zeigt jetzt auf b: a = " << a
              << ", b = " << b << "\n";

    // Eine Referenz bleibt an die urspruengliche Variable gebunden!
    referenz = b;  // Kopiert den Wert von b nach a. Bindet NICHT an b um.
    b = 40;
    std::cout << "Nach referenz = b und b = 40: a = " << a
              << ", referenz = " << referenz << ", b = " << b << "\n";

    // Ein Pointer darf auch auf nichts zeigen.
    pointer = nullptr;
    if (pointer == nullptr) {
        std::cout << "Der Pointer zeigt jetzt auf nichts.\n";
    }
    // *pointer waere jetzt ungueltig: nullptr darf man nicht dereferenzieren.
    // Eine Referenz muss bei ihrer Deklaration an ein Objekt gebunden werden.

    return 0;
}
