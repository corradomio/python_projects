# Expert Pruning

come rimuovere experts?

1. statistiche sugli esperti
   1. statistica per ogni layer
   2. statistica per lingua
   3. statistica per task

ora si possono rimuovere nel seguente modo:

1. riuso degli esperti: quando un esperto viene selezionato, si ridirige ad un esperto gia' esistente cambiando l'indice dell'esperto
2. l'esperto viene sostituito con una versione low rank
3. l'esperto punta ad una matrice gia' esistente