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
  per i due gruppi di `doc/other/status.csv` (31/7/7 verificate e 53/11/11 non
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

### Training locale su Linux

Dalla radice di AEC-bench, con la `.venv` del progetto gia configurata con
PyTorch e torchvision CUDA:

```sh
bash experiments/train_yolo_rooms.sh
```

Lo script usa esclusivamente `AEC-bench/.venv`. Se necessario, installa
Ultralytics in quell'ambiente e sostituisce OpenCV con la variante headless
quando manca il supporto di sistema richiesto dalla build standard.

Le opzioni corrispondono a quelle dello script PowerShell: `--split`,
`--epochs`, `--batch`, `--imgsz`, `--workers`, `--device` e `--model`.
`--evaluate` valuta il test dopo il training; per esempio:

```sh
bash experiments/train_yolo_rooms.sh --split current --evaluate
```

Usare `--help` per i valori predefiniti e i limiti degli argomenti.

### Esperimento YOLO + OCR

L'OCR è un post-processing locale: legge le immagini originali e usa il
[dizionario in codice](yolo_rooms_ocr_dictionary.py) per proporre un tipo
di ambiente. Una corrispondenza univoca e sufficientemente sicura prevale
su YOLO; in caso di conflitto o testo non utilizzabile resta la classe YOLO.
Riquadri e punteggi non cambiano; non serve riaddestrare il modello.

Con la `.venv` già configurata per YOLO, dalla radice di AEC-bench:

```bash
uv pip install --python .venv/bin/python -r experiments/requirements-yolo-rooms-ocr.txt
tessdata=.venv/share/aec-yolo-ocr/tessdata
mkdir -p "$tessdata"
for lang in eng fra fin; do
  curl -fLsS "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/$lang.traineddata" \
    -o "$tessdata/$lang.traineddata" || break
done

run=output/yolo-rooms/by-verification/20261228-100044-403
OMP_THREAD_LIMIT=1 .venv/bin/python -m experiments.yolo_rooms_ocr \
  --dataset "$run/data" --weights "$run/train/weights/best.pt" \
  --images data/all-images --out "$run/test-ocr" --device 0
```

Usare una nuova directory `--out` a ogni esecuzione; `--tessdata` permette
di indicare una directory diversa per i modelli linguistici. L'esperimento
salva metriche affiancate, audit delle decisioni e overlay delle due varianti.
Sul test la regola predefinita è **A**; `--association B` usa invece la
confidenza YOLO come primo spareggio a parità di intersezione col testo.
Il dizionario è informato dal test: il confronto è esplorativo.

#### Confronto delle regole di associazione sulla validation

Usare lo stesso setup OCR e lo stesso checkpoint, con un output separato:

```bash
run=output/yolo-rooms/by-verification/20261228-100044-403
OMP_THREAD_LIMIT=1 .venv/bin/python -m experiments.yolo_rooms_ocr_validation \
  --dataset "$run/data" --weights "$run/train/weights/best.pt" \
  --images data/all-images --out "$run/val-ocr-association" --device 0
```

Lo script usa solo `val`, con una passata YOLO e OCR condivisa tra le varianti.
Confronta YOLO senza OCR, **A** (intersezione col testo, poi area minore),
**B** (stessa intersezione, ma confidenza YOLO come primo spareggio) e **C**
(regola A, limitata ai candidati con confidenza YOLO almeno 0,25).
La regola C non elimina le predizioni sotto soglia dalle metriche.
`metrics.json` riporta mAP50 su tutte le predizioni e correzioni/regressioni
sugli abbinamenti a confidenza almeno 0,25 e IoU almeno 0,50. `audit.json`
documenta le assegnazioni per le scritte con alias e confidenza OCR
sufficiente. Nessuna soglia viene ottimizzata sul test.

## Esperimento YOLO11s: oggetti su planimetrie e ritagli

[`yolo_items.py`](yolo_items.py) usa il manifest `by-verification` della run
ambienti `20261228-100044-403` (84/18/18 planimetrie) e i GraphML correnti.
Tiene nel vocabolario tutte le 45 classi `item`, incluse porte, finestre,
passaggi e `UnknownItem`; il report espone le frequenze per riconoscere le
classi assenti dal train o dal test.

- `full`: una planimetria intera per input.
- `crops`: un ritaglio per riquadro di stanza annotato, esteso del 3,125%
  del lato lungo della planimetria su ciascun lato (32 px a 1024), senza
  uscire dall'immagine. Nel dataset dei ritagli un oggetto e' annotato
  quando almeno meta' della sua area ricade nel ritaglio; il box e'
  tagliato al bordo. Piu' ritagli possono contenere lo stesso oggetto.

Entrambe le varianti usano il letterbox bianco a 1024 px e partono dallo
stesso `yolo11s.pt`. Ogni epoca sui ritagli contiene piu' input: non e' un
confronto a parita' di tempo o numero di aggiornamenti. Non si usano stanze
predette, OCR o archi del grafo.

Dalla radice del progetto, con `.venv` gia configurata per YOLO e
`yolo11s.pt` presente in locale:

```bash
bash experiments/train_yolo_items.sh
```

Il [launcher](train_yolo_items.sh) prepara entrambi i dataset, addestra
prima `full` e poi `crops` (100 epoche, batch 8, 4 worker, GPU 0 di default)
e confronta i due `best.pt` sul test. Ogni training ha al massimo tre
tentativi totali, riparte dai pesi preaddestrati e conserva ogni tentativo
in una directory separata. Se un training esaurisce i tentativi, lo
script termina con errore senza passare alla fase successiva. Si puo'
passare una nuova directory di run come argomento e impostare le
variabili `EPOCHS`, `BATCH`, `WORKERS` e `DEVICE`.

Per lasciare la run in `screen` con log aggiornato ogni secondo:

```bash
name="yolo-items-$(date +%Y%m%d-%H%M%S)"
screen -dmS "$name" -L -Logfile "$PWD/logs/$name.log" bash experiments/train_yolo_items.sh
screen -S "$name" -p 0 -X logfile flush 1
```

I risultati in `test/` comprendono `metrics.json`, `predictions.json`
(box in pixel originali, etichette 1-based) e overlay a tre pannelli. Le
predizioni dei ritagli vengono rimappate per planimetria, con NMS per
classe a IoU 0,70 per rimuovere i duplicati. Le AP50 a 101 punti sono
calcolate sulle stesse annotazioni: prima su tutti gli oggetti, poi solo
su quelli interamente visibili in almeno un ritaglio (gli altri box
annotati sono ignorati in entrambi i metodi in questo secondo calcolo).
Il recall per gli oggetti con lato minore sotto 16 px a scala 1024 usa
il test intero, confidenza almeno 0,25, IoU almeno 0,50 e abbinamento
senza vincolo di classe. Gli overlay usano la stessa soglia di confidenza
0,25; per l'AP la soglia in inferenza e' 0,001.

## Esperimento YOLO11s: modello unico o detector separati

[`yolo_joint.py`](yolo_joint.py) unisce le annotazioni YOLO di ambienti e
oggetti sulla planimetria intera (11 + 45 classi). Riusa i dataset dei due
esperimenti precedenti, verifica gli identificativi in ogni split e
richiede che le immagini siano identiche byte per byte. Non usa OCR,
ritagli o archi.

```bash
bash experiments/train_yolo_joint.sh
```

Il [launcher](train_yolo_joint.sh) prepara il dataset, addestra il modello
unico partendo da `yolo11s.pt` (100 epoche, batch 8, 4 worker e GPU 0 di
default; massimo tre tentativi totali) e confronta `best.pt` con i due
checkpoint separati sulle stesse 18 immagini di test. Non riaddestra i
baseline. I risultati sono in `output/yolo-joint/by-verification/`, sotto
la directory della run. Si puo' passare una directory nuova come
argomento e impostare `EPOCHS`, `BATCH`, `WORKERS` e `DEVICE`.

Le AP50 senza classe, mAP50 e AP50 per classe si calcolano separatamente
per ambienti e oggetti, con confidenza minima 0,001, IoU 0,50 per l'AP
e 0,70 per NMS. Si usa un limite di 300 predizioni per gruppo: il
modello unico emette fino a 600 box prima della separazione, con un tetto
di 300 per ciascun gruppo dopo la separazione. Il report indica quante
planimetrie raggiungono i limiti in inferenza. Tutti i box sono tagliati
al contenuto della planimetria, nella scala del letterbox 1024. Per porte,
finestre e passaggi si riportano anche gli abbinamenti della stessa classe
e i box non abbinati a confidenza almeno 0,25. Alla stessa soglia si
riporta il richiamo degli oggetti piccoli (lato minore sotto 16 px,
abbinamento senza vincolo di classe).

La latenza p50/p90 misura, con batch 1, il tempo per planimetria dopo il
warm-up, dall'immagine gia' decodificata fino ai box in memoria CPU:
include il post-processing e, per la baseline, entrambe le inferenze in
serie. Esclude lettura del file e caricamento del modello. Le due
alternative si alternano in ordine e sono misurate tre volte per
immagine. Il JSON delle predizioni usa coordinate in pixel sul letterbox
e ID a partire da 1 all'interno di ciascun gruppo.
