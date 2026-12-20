.PHONY: all clean

all: nordpol_lieferservice

nordpol_lieferservice: main.cpp Fenster.cpp Fenster.h \
                      Bestellung.cpp Bestellung.h Makefile
	g++ -std=c++17 -Wall -Wextra \
	    main.cpp Fenster.cpp Bestellung.cpp \
	    -o nordpol_lieferservice \
	    $(shell pkg-config --cflags --libs Qt6Widgets)

clean:
	rm -f nordpol_lieferservice
