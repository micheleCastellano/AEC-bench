# ModPipe: da planimetria a GraphML

ModPipe usa due YOLO11s sulla planimetria intera: uno per le 11 classi stanza,
uno per le 45 classi oggetto. Costruisce `connected_to` per porte e passaggi e
`contains` per arredi e finestre. Può correggere le classi stanza con OCR B e
assegnare le finestre al bordo di una stanza quando la copertura non basta.

## Addestrare entrambi i detector e valutare il test

Dalla radice di AEC-bench, con una `.venv` già configurata con PyTorch/torchvision
adatti al dispositivo (CUDA per `--device 0`):

```bash
uv pip install --python .venv/bin/python -e . -r methods/modpipe/requirements.txt
.venv/bin/python -m methods.modpipe --device 0 --out output/modpipe/run1
```

Il comando parte dalle immagini in `data/all-images`, dai GraphML in
`data/graphml`, dallo stato di verifica in `doc/other/status.csv` e dai pesi
preaddestrati locali `yolo11s.pt` (fornire `--model /percorso/yolo11s.pt` se
sono altrove). Non richiede checkpoint addestrati su AEC-bench, predizioni OCR
salvate o risultati degli altri metodi. Usa le annotazioni originali, senza
filtrare `OpenSpace` e senza ritagliare le stanze.

- Prepara i due dataset con lo stesso split `by-verification` (84/18/18 sul
  dataset corrente), seed 42 e letterbox bianco a 1024 px. `--split current`
  seleziona invece lo split stratificato per fonte.
- Addestra prima le stanze, poi gli oggetti, per 100 epoche ciascuno. I batch
  predefiniti sono rispettivamente 2 e 8; usare `--room-batch` e `--item-batch`
  per adattarli alla memoria. Entrambi i `best.pt` sono scelti sulla validation.
- Valuta il grafo sul solo split di test dopo i due training. Il report include
  AP50 dei nodi effettivamente mantenuti nel grafo (confidenza ≥ 0,25) e
  precisione, recall e F1 per relazione. Un arco conta come corretto solo se
  entrambi gli estremi si abbinano uno a uno per classe e IoU ≥ 0,50 e la
  relazione coincide.

La cartella `--out` deve essere nuova. Contiene `data/rooms/` e `data/items/`
(export e manifest identico), `train/{rooms,items}/weights/best.pt` e
`test/` con `metrics.json`, grafi GraphML, overlay PNG e audit delle assegnazioni.

### OCR B e finestre

Le opzioni sono disattivate di default per misurare la configurazione senza
post-processing opzionale. `--window-wall` non richiede altre dipendenze.
Per abilitare anche l'OCR locale installare la dipendenza nello stesso
ambiente e predisporre i modelli linguistici di Tesseract:

```bash
uv pip install --python .venv/bin/python -r methods/modpipe/requirements-ocr.txt
tessdata=.venv/share/aec-yolo-ocr/tessdata
mkdir -p "$tessdata"
for lang in eng fra fin; do
  curl -fLsS "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/$lang.traineddata" \
    -o "$tessdata/$lang.traineddata" || break
done

OMP_THREAD_LIMIT=1 .venv/bin/python -m methods.modpipe --device 0 \
  --ocr-b --window-wall --out output/modpipe/run-ocr
```

Con `--tessdata` si può indicare una directory diversa da
`.venv/share/aec-yolo-ocr/tessdata`. Il dizionario OCR B è stato informato anche
da esempi del test: i risultati con OCR su questo split non sono una stima
indipendente.

## Inferenza con i checkpoint ottenuti

```bash
.venv/bin/python -m methods.modpipe.predict --device 0 \
  --room-weights output/modpipe/run1/train/rooms/weights/best.pt \
  --item-weights output/modpipe/run1/train/items/weights/best.pt \
  --out output/modpipe/esempio data/all-images/2000-0006.png
```

Anche in inferenza si possono usare `--ocr-b` e `--window-wall`.
