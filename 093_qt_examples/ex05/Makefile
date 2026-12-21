.PHONY: all clean

all: analoge_uhr

analoge_uhr: main.cpp Fenster.cpp Fenster.h Makefile
	g++ -std=c++17 -Wall -Wextra main.cpp Fenster.cpp -o analoge_uhr $(shell pkg-config --cflags --libs Qt6Widgets)

clean:
	rm -f analoge_uhr
