#include <QApplication>
#include "Fenster.h"

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);

    Fenster fenster;
    fenster.show();

    return app.exec();
}
