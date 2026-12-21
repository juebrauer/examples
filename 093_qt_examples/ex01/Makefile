all: qt_mini_beispiel

qt_mini_beispiel: main.cpp Makefile
	echo "Ich baue jetzt das Programm qt_mini_beispiel"
	g++ -std=c++17 main.cpp -o qt_mini_beispiel $(shell pkg-config --cflags --libs Qt6Widgets)

clean:
	rm -f qt_mini_beispiel
