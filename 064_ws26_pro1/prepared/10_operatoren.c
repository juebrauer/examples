#include <stdio.h>

int main()
{
    int a,b;
    
    a = 42;
    b = a++;
    printf("a=%d\n", a);
    printf("b=%d\n", b);

    a = 42;
    b = ++a;
    printf("a=%d\n", a);
    printf("b=%d\n", b);

    a = 3;
    b = ++a * a++;
    printf("a=%d\n", a);
    printf("b=%d\n", b);

    a = 3;
    b = a++ * a++;
    printf("a=%d\n", a);
    printf("b=%d\n", b);
}