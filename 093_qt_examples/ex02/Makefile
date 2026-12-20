.PHONY: all clean

all: qt_klassen_beispiel

qt_klassen_beispiel: main.cpp Fenster.cpp Fenster.h Makefile
	g++ -std=c++17 main.cpp Fenster.cpp -o qt_klassen_beispiel $(shell pkg-config --cflags --libs Qt6Widgets)

clean:
	rm -f qt_klassen_beispiel
