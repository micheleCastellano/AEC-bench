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
## Esperimento YOLO: rilevamento degli ambienti

YOLO11s predice bounding box e gli 11 tipi di ambiente di Label Studio, inclusi
`Outdoor` e `OpenToBelow`. Non usa OCR e non predice oggetti o archi. Le immagini
restano intere, con lo stesso letterbox bianco di AEC-bench (1024 px di default).

Dal container Linux con GPU NVIDIA visibile e PyTorch/torchvision CUDA gia
installati, eseguire dalla radice di AEC-bench:

```sh
python -m pip install -e . -r experiments/requirements-yolo-rooms.txt
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

split=by-verification  # oppure current
dataset="output/yolo-rooms/$split/data"
run="output/yolo-rooms/$split/train"

python -m experiments.yolo_rooms prepare --split "$split" --out "$dataset"
python -m experiments.yolo_rooms train --dataset "$dataset" --out "$run" --device 0
python -m experiments.yolo_rooms evaluate --dataset "$dataset" --weights "$run/weights/best.pt" \
  --out "output/yolo-rooms/$split/test" --device 0
```

Il training usa di default i pesi preaddestrati `yolo11s.pt` (scaricati al primo
uso, oppure forniti come file locale con `--model`), 100 epoche e batch 8.
Usa la validation per la scelta di `best.pt`; il test si usa solo con
`evaluate`. Le directory `--out` devono essere nuove. `splits.json` registra i
nomi delle immagini, lo stato di verifica, la risoluzione e il seed.

- `current`: stesso split AEC-bench per immagine, stratificato per fonte, seed 42
  (84 train, 18 validation, 18 test).
- `by-verification`: seed 42 e ripartizione 70/15/15 per immagine separatamente
  per i due gruppi di `doc/status.csv` (31/7/7 verificate e 53/11/11 non
  verificate), senza ulteriore stratificazione per fonte. I due train, le due
  validation e i due test vengono riuniti: si addestra un solo modello.

`metrics.json` riporta `room_AP` (solo localizzazione, ignora il tipo),
`room_mAP` (media per tipo) e `AP_by_class`, tutti a IoU 0,50, in scala 0-1.
Un tipo assente dalla ground truth del sottoinsieme ha AP `null` e non entra
nella media. Con `by-verification` il report include sia il test completo sia
le metriche sui due gruppi separati. Gli overlay PNG mostrano ground truth e
predizioni affiancate sul letterbox; per leggibilita mostrano solo predizioni
con confidenza almeno 0,25, mentre le metriche usano le predizioni da 0,001.

### Training locale su Windows

Dalla radice di AEC-bench, con la `.venv` del progetto gia configurata con
PyTorch e torchvision CUDA:

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\train_yolo_rooms.ps1
```

Lo script controlla la GPU, installa Ultralytics se manca, prepara lo split
`by-verification` e avvia il training (100 epoche, 1024 px, batch 2, GPU 0).
Per usare lo split originale e valutare il test dopo il training:

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\train_yolo_rooms.ps1 -Split current -Evaluate
```

Ogni esecuzione usa una nuova cartella in `output\yolo-rooms\<split>`, con il
checkpoint in `train\weights\best.pt` e, con `-Evaluate`, il report e gli
overlay in `test`. Se CUDA esaurisce la memoria, riprovare con `-Batch 1`.
