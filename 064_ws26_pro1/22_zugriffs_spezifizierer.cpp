#include <iostream>

class A {
    private: int v1;
    protected: int v2;
    public:
    
    int v3; 

    A() {
        std::cout << "Konstruktor A aufgerufen!" << std::endl;
    }

    void set_internal_value(int new_value_for_v1)
    {
        if (new_value_for_v1 > 0)
            this->v1 = new_value_for_v1;
        else
            std::cout << "Bitte nur positive Werte übergeben!" << std::endl;
    }

};

class B : public A {
    void f() {
        v2 = 17;
    }

    public:

    B() {
        std::cout << "Konstruktor B aufgerufen!" << std::endl;
    }

};

int main() {
    B b1;
}
