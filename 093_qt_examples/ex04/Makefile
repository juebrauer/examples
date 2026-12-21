.PHONY: all clean

all: zufallslinien

zufallslinien: main.cpp Fenster.cpp Fenster.h Makefile
	g++ -std=c++17 -Wall -Wextra main.cpp Fenster.cpp -o zufallslinien $(shell pkg-config --cflags --libs Qt6Widgets)

clean:
	rm -f zufallslinien
