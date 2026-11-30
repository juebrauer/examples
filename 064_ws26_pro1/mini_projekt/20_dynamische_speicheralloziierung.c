#include <stdio.h>
#include <stdlib.h> // malloc

int main() {


   unsigned char* A = NULL;

   while (1) {

      printf("\nHow much MB do you want? ");
      unsigned int mb;
      scanf("%d", &mb);

      if (A != NULL)
      {
        printf("Alter Speicherblock wird freigegeben!\n");
        free(A);

      }

      if (mb == 0)
         break;

      // 1 KB = 1024 Bytes
      // 1 MB = 1024 KB = 1024 * 1024 Bytes
      unsigned int number_of_bytes_to_reserve = mb * 1024 * 1024;
      A = malloc(number_of_bytes_to_reserve);

      if (A == NULL) {
         printf("Out of memory!\n");
         exit(1);
      }
      else {
         printf("\tReserved %d MB of memory.\n", mb);
         printf("\tDas sind so viele Bytes: %u\n", number_of_bytes_to_reserve);
         printf("\tMemory starts at address %p\n", A);

         for (unsigned int i=0; i<number_of_bytes_to_reserve; i++)
         {
            A[i] = '@';    
         }
      }

      

   } // end while

}