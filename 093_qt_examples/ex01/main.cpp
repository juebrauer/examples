#include <QApplication>
#include <QPushButton>
#include <QWidget>
#include <iostream>

/* 
Installation von Qt unter Ubuntu mit:
sudo apt update
sudo apt install g++ pkg-config qt6-base-dev

Dieses Beispiel dann bauen mit:
make
*/

void sageWas()
{
    std::cout << "Frohe Weihnachten!" << std::endl;
}

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);

    // Ein Fenster erstellen.
    QWidget fenster;
    fenster.setWindowTitle("Mein erstes Qt-Fenster");
    fenster.resize(300, 150);

    // Ein Button im Fenster: Position (80, 50), Größe 140 x 40 Pixel.
    QPushButton button("Sage was!", &fenster);
    button.setGeometry(80, 50, 140, 40);

    // Jeder Klick auf den Button ruft die Hilfsfunktion auf.
    QObject::connect(&button, &QPushButton::clicked,
                     &sageWas);

    fenster.show();
    return app.exec(); // Auf Ereignisse wie Mausklicks warten.
}
