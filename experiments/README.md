# Da Label Studio a GraphML

Dalla radice di AEC-bench, con Python 3.10 o successivo:

```sh
python experiments/label_studio_to_graphml.py \
  data/label-studio/checkpoint-complete-v3.json data/graphml
```

Il programma non modifica il JSON. Valida l'intero export prima di scrivere:
un errore bloccante produce un messaggio su stderr, codice di uscita `1` e
nessun nuovo GraphML. Nei messaggi, gli indici dei nodi partono da 1 ed
escludono le relazioni. Gli indici `result` indicano invece la posizione
della relazione nell'array completo, sempre a partire da 1.

L'output contiene un file `<nome-immagine>.graphml` per immagine. Eventuali
componenti disconnesse (ad esempio piani distinti) restano nello stesso grafo,
senza aggiungere archi. I file omonimi non vengono sovrascritti. Il grafo e'
non orientato: ogni coppia di nodi produce un solo arco, a prescindere dal verso
o dall'etichetta originale. Gli archi stanza-porta e stanza-`OpenSpace`
diventano `connected_to`; gli altri archi stanza-oggetto diventano `contains`.

Come in PID2Graph, i nodi hanno `label`, `xmin`, `ymin`, `xmax`, `ymax` (pixel
rispetto all'immagine originale) e gli archi hanno `edge_label`. Quando
presente, la superficie annotata viene conservata in `meta.text` come stringa
GraphML contenente l'array JSON originale.

## Aggiornare annotazioni su Label Studio

Impostare `LABEL_STUDIO_API_KEY` nel file `.env` nella radice di AEC-bench
con un Personal Access Token di Label Studio. Per un server diverso da
`http://localhost:8080`, impostare anche `LABEL_STUDIO_URL`.

```sh
python experiments/patch_label_studio.py data/label-studio/test.json
```

Il file deve essere un export JSON di Label Studio, con un task o un array
di task contenenti ID di task, progetto e annotazione. Lo script controlla
che progetto, dati del task e associazioni
delle annotazioni corrispondano al server prima di effettuare modifiche;
poi sostituisce il campo `result` di ogni annotazione. Non crea task o
annotazioni. Gli aggiornamenti multipli non sono atomici: in caso di errore,
quelli gia' eseguiti rimangono salvati.
