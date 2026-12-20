#include "Fenster.h"
#include "Bestellung.h"

#include <QFormLayout>
#include <QGroupBox>
#include <QMessageBox>
#include <QVBoxLayout>

Fenster::Fenster()
{
    setWindowTitle("Nordpol-Lieferservice");
    resize(520, 650);

    // Ein Layout ordnet die Widgets an und passt sie an die Fenstergröße an.
    QVBoxLayout *layout = new QVBoxLayout(this);
    QLabel *titel = new QLabel("Weihnachtsessen und Süßes vom Nordpol", this);
    layout->addWidget(titel);

    QFormLayout *formular = new QFormLayout;
    layout->addLayout(formular);

    name.setObjectName("name");
    name.setPlaceholderText("Vor- und Nachname");
    formular->addRow("Name:", &name);

    adresse.setObjectName("adresse");
    adresse.setPlaceholderText("Straße, Hausnummer, PLZ und Ort");
    formular->addRow("Lieferadresse:", &adresse);

    hauptgericht.addItems({"Festtagsbraten mit Rotkohl", "Kartoffelsalat mit Würstchen",
                          "Pilzbraten mit Klößen (vegan)"});
    formular->addRow("Weihnachtsessen:", &hauptgericht);

    portionen.setRange(1, 20);
    portionen.setValue(1);
    formular->addRow("Portionen:", &portionen);

    suesses.addItems({"Nichts Süßes", "Lebkuchen", "Christstollen", "Marzipankartoffeln"});
    formular->addRow("Süßes:", &suesses);

    // Checkboxen lassen sich unabhängig voneinander auswählen.
    extraPlaetzchen.setText("Eine Tüte Plätzchen dazu");
    formular->addRow("Extras:", &extraPlaetzchen);
    geschenkverpackung.setText("Als Geschenk verpacken");
    formular->addRow("", &geschenkverpackung);

    // Radiobuttons mit demselben Eltern-Widget schließen sich gegenseitig aus.
    QGroupBox *liefergruppe = new QGroupBox("Lieferart", this);
    QVBoxLayout *lieferlayout = new QVBoxLayout(liefergruppe);
    rentierschlitten.setText("Rentierschlitten (Standard)");
    expressSchlitten.setText("Express-Schlitten");
    lieferlayout->addWidget(&rentierschlitten);
    lieferlayout->addWidget(&expressSchlitten);
    rentierschlitten.setChecked(true);
    layout->addWidget(liefergruppe);

    lieferdatum.setMinimumDate(QDate::currentDate());
    lieferdatum.setDate(QDate::currentDate());
    lieferdatum.setDisplayFormat("dd.MM.yyyy");
    lieferdatum.setCalendarPopup(true);
    formular->addRow("Lieferdatum:", &lieferdatum);

    bemerkung.setPlaceholderText("Zum Beispiel: Bitte an der Wichteltür klingeln.");
    bemerkung.setAcceptRichText(false);
    bemerkung.setMaximumHeight(90);
    formular->addRow("Bemerkung:", &bemerkung);

    abschicken.setObjectName("abschicken");
    abschicken.setText("Bestellung abschicken");
    layout->addWidget(&abschicken);
    status.setText("Simulation: Die Bestellung wird im Terminal ausgegeben.");
    status.setWordWrap(true);
    layout->addWidget(&status);

    QObject::connect(&abschicken, &QPushButton::clicked,
                     this, &Fenster::bestellungAbschicken);
}

void Fenster::bestellungAbschicken()
{
    // Eine kleine Prüfung, bevor wir die Bestellung erstellen.
    if (name.text().trimmed().isEmpty() || adresse.text().trimmed().isEmpty()) {
        QMessageBox::warning(this, "Angaben fehlen",
                             "Bitte Name und Lieferadresse eingeben.");
        return;
    }

    // Die Werte der Widgets in ein eigenes Bestellungsobjekt übertragen.
    Bestellung bestellung;
    bestellung.name = name.text().trimmed();
    bestellung.adresse = adresse.text().trimmed();
    bestellung.hauptgericht = hauptgericht.currentText();
    bestellung.portionen = portionen.value();
    bestellung.suesses = suesses.currentText();
    bestellung.extraPlaetzchen = extraPlaetzchen.isChecked();
    bestellung.geschenkverpackung = geschenkverpackung.isChecked();
    bestellung.lieferart = expressSchlitten.isChecked()
        ? "Express-Schlitten" : "Rentierschlitten (Standard)";
    bestellung.lieferdatum = lieferdatum.date();
    bestellung.bemerkung = bemerkung.toPlainText();

    bestellung.ausgeben();
    status.setText("Bestellung im Terminal ausgegeben. Frohe Weihnachten!");
}
