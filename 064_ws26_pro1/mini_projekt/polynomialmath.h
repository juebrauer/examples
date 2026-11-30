#include "linearmath.h"

int f2(int x)
{
    int ergebnis;
    ergebnis = f1(x) + 5*x*x + 7*x*x*x;
    return ergebnis;
}