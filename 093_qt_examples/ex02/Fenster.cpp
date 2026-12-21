#include "Fenster.h"
#include <iostream>

// Der Konstruktor richtet das Fenster und seinen Button ein.
Fenster::Fenster()
    : button("Sage was!", this)
{
    setWindowTitle("Mein Fenster jetzt als eigene Klasse");
    resize(300, 150);

    button.setGeometry(80, 50, 140, 40);

    // Bei jedem Klick wird die Methode sageWas() dieses Fensters aufgerufen.
    QObject::connect(&button, &QPushButton::clicked, this, &Fenster::sageWas);
}

void Fenster::sageWas()
{
    std::cout << "Frohe Weihnachten!" << std::endl;
}
