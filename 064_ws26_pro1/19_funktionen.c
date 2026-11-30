#include <stdio.h>

// Vorwärtsdeklaration / Forward declaration
int f1(int x);

int f2(int x)
{
    int ergebnis = x*x + f1(x);    
    return ergebnis;
}

int f1(int x)
{
    return 3;
}



int main()
{
    printf("f1(5)=%d\n", f1(5));

    printf("f2(5)=%d\n", f2(5));
}