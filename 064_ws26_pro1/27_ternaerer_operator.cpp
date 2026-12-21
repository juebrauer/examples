#include <iostream>

class A
{
    
};


int main()
{
    A* p = new A();

    int a = p ? 42 : 43;
    
    printf("a=%d\n", a);

}