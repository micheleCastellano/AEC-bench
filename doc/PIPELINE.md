# Pipeline Relationformer per AEC-bench

Questo documento descrive la pipeline che converte una planimetria (immagine) in un grafo GraphML con il
Relationformer, e tutte le scelte fatte per adattarla da
[PID2Graph-bench](../../PID2Graph-bench/doc/PIPELINE.md), che riproduce Stürmer et al.,
*"From Engineering Diagrams to Graphs: Digitizing P&IDs with Transformers"*
([arXiv:2411.13929](https://arxiv.org/abs/2411.13929)).

## 1. Obiettivo

Data un'immagine di `data/all-images`, il modello predice il grafo **non orientato e tipizzato** nel formato
di `data/graphml` (prodotto da [label_studio_to_graphml.py](../experiments/label_studio_to_graphml.py)):

- **nodi**: bounding box + classe. Le classi sono le etichette di [label-studio-config.xml](./label-studio-config.xml):
  11 **ambienti** (controllo `room`: `Bedroom`, `Kitchen`, `HallWay`, ...) e 45 **oggetti** (controllo
  `item`: `Doors`, `Window`, `OpenSpace`, `Sink`, ..., `UnknownItem`);
- **archi**: `connected_to` (ambiente ↔ `Doors`/`OpenSpace`) e `contains` (ambiente → oggetto).

Gli id di classe partono da 1; lo 0 è la classe "nessun oggetto" / "nessun arco" del modello.

```text
data/all-images (.png/.jpg/.jpeg) + data/graphml
        │  aec2graph-preprocess
        ▼
letterbox 1024x1024 (lato lungo 1024, padding bianco) → split train/val/test stratificato per fonte
        │
AECGraphDataset + augmentation online
        │  methods.relationformer.train
        ▼
ResNet-101 → encoder deformabile → decoder con 400 object token + 1 relation token
        │                     │
   classi + box          MLP su coppie (o_i, o_j, r)
        │
        ▼  methods.relationformer.evaluate / predict
grafo della planimetria (graph_infer) → box riportati ai pixel originali → GraphML + metriche
```

## 2. Struttura del codice

La struttura ricalca PID2Graph-bench: un pacchetto condiviso, indipendente dal modello, e un pacchetto per
ogni metodo.

```
aec2graph/                    pacchetto condiviso (pip install -e .), senza PyTorch tranne dataset.py
  constants.py classes.py       etichette della configurazione Label Studio, mappa delle classi (tutte o raggruppate)
  graphml.py                    lettura dei GraphML annotati, scrittura dei grafi predetti
  preprocess.py                 letterbox + split (`aec2graph-preprocess`)
  graphset.py dataset.py        lettura degli split, AECGraphDataset + augmentation (PyTorch)
  metrics.py pipeline.py        metriche, valutazione per fonte, scrittura dei GraphML in pixel originali
  visualize.py                  overlay del grafo predetto sull'immagine
  evaluate.py compare.py        `aec2graph-evaluate`, `aec2graph-compare`
configs/classes/grouped.yaml  mappa delle macro-classi
methods/relationformer/       modello (copiato senza modifiche da PID2Graph-bench), train, evaluate, predict
scripts/                      venv condiviso, ambiente del cluster, job SLURM di preprocessing
tests/                        test del pacchetto condiviso (e del convertitore Label Studio)
```

Il codice del modello (`models/`, `util/`, `losses.py`, `inference.py`, l'operatore CUDA in `models/ops`) è
identico a PID2Graph-bench. Cambiano solo l'origine dei dati e le metriche (`engine.py`, `train.py`,
`evaluate.py`), e c'è un nuovo `predict.py` (immagine → GraphML).

## 3. Dati

| | |
|---|---|
| Immagini | 120 (100 png, 19 jpg, 1 jpeg), da 517×432 a 3840×3579 px |
| Fonti (prefisso del nome) | `0000`: 5, `2000`: 15, `3000`: 8, `4000`: 17, `5000`: 35, `6000`: 40 |
| Nodi | 6332 (52 delle 56 etichette presenti; mancano `Boiler`, `Dresser`, `Elevator`, `Radiator`), 7–166 per immagine |
| Archi | 6288: 3208 `contains`, 3080 `connected_to` |
| Controllate (`doc/status.csv`) | 45; le altre 75 sono annotate ma non ancora verificate |

**Scelta: si usano tutte le 120 immagini**, comprese quelle non ancora controllate (più dati di training;
le metriche del test vanno lette tenendo conto che parte della ground truth non è verificata).
`meta.text` (superfici) viene ignorato: il modello predice solo nodi e archi.

## 4. Preprocessing ([aec2graph/preprocess.py](../aec2graph/preprocess.py))

1. ogni GraphML viene letto (`label`, box `xmin..ymax`, `edge_label`); gli archi sono non orientati, salvati
   una volta con `i < j`; un'etichetta che non appartiene alla mappa delle classi è un errore bloccante;
2. l'immagine viene convertita in RGB (i pixel trasparenti diventano bianchi);
3. **letterbox**: l'immagine viene ridimensionata (LANCZOS) in modo che il lato lungo sia `--size` (1024) e
   incollata nell'angolo in alto a sinistra di una tela bianca 1024×1024. I box vengono moltiplicati per lo
   stesso fattore `scale`, salvato nel JSON insieme alla dimensione originale: le predizioni tornano ai pixel
   originali con `box / scale`;
4. split **per immagine, stratificato per fonte**: in ogni fonte il 15% delle immagini (arrotondato) va in
   test, il 15% in validation, il resto in training (`--test-frac`, `--val-frac`, `--seed 42`).
   Risultato: 84 / 18 / 18 immagini, ogni fonte presente in tutti gli split.

Output: `data/aec_graphs/images/<nome>.png` e `train.json`/`val.json`/`test.json` con `meta` (classi, classi
ambiente, classi arco, dimensione) e `samples` (file, immagine originale, fonte, dimensione, `scale`, box in
pixel 1024, classi, archi).

### Perché l'immagine intera e non le patch

PID2Graph divide le tavole (7000×4500) in patch 1500×1500 e poi ricuce i grafi (*stitching*). Per AEC-bench
la pipeline usa l'immagine intera perché:

- gli **ambienti** sono box molto grandi (fino a ~2000 px): le patch li taglierebbero e lo stitching
  dovrebbe ricostruirli, mentre gli archi `contains` collegano un ambiente a oggetti anche lontani;
- le immagini sono molto più piccole (lato lungo ≤ 3840 px) e un grafo ha al massimo 166 nodi, ben sotto
  i 400 object token;
- a 1024 px gli oggetti restano visibili: il lato minore dei box ha mediana 34.6 px, 5° percentile 10.8 px,
  solo l'1.3% dei box è sotto 8 px.

Di conseguenza non ci sono border node, stitching e livelli "patched/stitched". Il padding in basso o a destra
mantiene le proporzioni: le planimetrie non vengono deformate.

## 5. Classi ([aec2graph/classes.py](../aec2graph/classes.py))

Sono supportate due varianti, scelte al preprocessing:

| Variante | Comando | Classi |
|---|---|---|
| tutte le etichette (default) | `aec2graph-preprocess --out ./data/aec_graphs` | 56 (11 ambienti + 45 oggetti) |
| macro-classi | `aec2graph-preprocess --out ./data/aec_graphs_grouped --class-map configs/classes/grouped.yaml` | `room`, `door`, `window`, `openspace`, `item` |

- La lista completa è quella di `label-studio-config.xml` (un test verifica che coincidano), comprese le 4
  etichette senza esempi: sono classi del modello ma, senza ground truth, restano fuori dalle medie delle metriche.
- Una mappa YAML elenca per ogni classe del modello le etichette che contiene. Ogni etichetta deve
  comparire esattamente una volta, e una classe non può mescolare ambienti e oggetti, perché la distinzione
  ambiente/oggetto serve alle metriche.
- Classi e nomi vengono letti dal `meta` del dataset e salvati nel checkpoint: `MODEL.NUM_OBJ_CLS` e
  `NUM_REL_CLS` valgono `auto`, quindi lo stesso config addestra entrambe le varianti.

## 6. Dataset e augmentation ([aec2graph/dataset.py](../aec2graph/dataset.py))

`AECGraphDataset` restituisce l'immagine normalizzata (media/std ImageNet) e il target con `boxes`
(cx, cy, w, h normalizzati), `labels`, `edges`, `index`, come `PIDPatchDataset`.

L'augmentation online è la stessa di PID2Graph, con tre differenze:

| Aspetto | PID2Graph | AEC-bench | Motivo |
|---|---|---|---|
| Rotazioni piccole | ±3° | **0°** (`MAX_ANGLE`) | il box che racchiude un ambiente grande ruotato di 3° cresce di decine di pixel, e la ground truth diventerebbe imprecisa |
| Nodi puntiformi | si spostano con il centro | — | non esistono in AEC-bench |
| Riempimento | colore mediano | bianco | coincide con il padding del letterbox |

Restano: flip orizzontale e verticale (p = 0.5), rotazioni di 90°, zoom-out 0.8–1.0, luminosità e contrasto
±20%, blur (p = 0.2). Flip e rotazioni di 90° spostano anche il padding: il modello vede quindi la
planimetria in tutti gli angoli della tela.

## 7. Modello e loss

Il Relationformer è invariato (vedi PID2Graph-bench, sez. 5–6): ResNet-101 ImageNet, encoder e decoder
deformabili a 6 layer, 401 query, testa delle relazioni su `[o_i, o_j, r]`, matching ungherese
`3·classe + 2·L1 + 3·GIoU`, pesi `W_BBOX, W_CLASS, W_CARD, W_NODE, W_EDGE = 2, 2, 1, 4, 3`.
Il numero di uscite dipende dalle classi del dataset: 57 logit per 56 classi, o 6 per le macro-classi.
Gli archi hanno 3 uscite: nessun arco, `connected_to`, `contains`.

**Inizializzazione:** backbone ImageNet, il resto casuale (come PID2Graph). `--pretrain` permette comunque di
partire da un altro checkpoint: le teste con forma diversa vengono reinizializzate.

## 8. Training ([methods/relationformer/train.py](../methods/relationformer/train.py))

Loop, ottimizzatore e checkpoint sono quelli di PID2Graph-bench (AdamW, LR 1e-4, backbone 3e-5, StepLR,
gradient clipping 0.1, `best.pt` sulla loss di validazione minima, `last.pt` per il resume, DDP con
`torchrun`). Iperparametri cambiati:

| Parametro | PID2Graph | AEC-bench | Motivo |
|---|---|---|---|
| Input | patch 512×512 | immagine 1024×1024 | sez. 4 |
| `BATCH_SIZE` | 20 | 4 | 4 volte i pixel per immagine; su una GPU da 8 GB serve `-b 1` |
| `EPOCHS` / `LR_DROP` | 30 / 22 | 300 / 225 | 84 immagini sono circa 21 iterazioni per epoca: servono più epoche per avere un numero di iterazioni da DETR; il drop resta a 3/4 |
| `VAL_INTERVAL` | 1 | 5 | validazione meno frequente, dato che le epoche sono brevi |
| `FG_EDGE_PER_IMG` / `BG_EDGE_PER_IMG` | 60 / 180 | 120 / 360 | in media 52 archi per immagine (massimo 166), contro meno di 60 per patch; rapporto 1:3 invariato |
| `NUM_OBJ_CLS` / `NUM_REL_CLS` | 10 / 2 | `auto` | sez. 5 |

Con 18 immagini la loss di validazione è rumorosa: la scelta di `best.pt` va confrontata con le metriche
di validazione registrate in TensorBoard.

## 9. Inferenza e output

`graph_infer` è invariato: un nodo esiste se l'argmax della classe non è "nessun oggetto"; per ogni coppia
non ordinata si media la probabilità calcolata nei due ordini; un arco esiste se
`1 − p(nessun arco) ≥ EVAL.EDGE_THRESH` (0.5). Al massimo 1000 archi per immagine.

I box vengono riportati ai pixel originali (`/ scale`, con clipping all'immagine) e il grafo viene scritto in
GraphML con la stessa struttura della ground truth (`label`, `xmin`, `ymin`, `xmax`, `ymax`, `edge_label`,
grafo `undirected`), più le confidenze `score` sui nodi ed `edge_score` sugli archi. Con le macro-classi,
`label` contiene la macro-classe. Il modello non predice la direzione ambiente → oggetto, che comunque non
viene conservata nel GraphML.

- `methods.relationformer.evaluate --save-graphs`: grafi dello split in `results/<metodo>/<run>/graphs/`;
- `methods.relationformer.evaluate` (e `aec2graph-evaluate`) salva anche, per ogni immagine dello split,
  `results/<metodo>/<run>/overlays/<immagine>.png`: il grafo predetto disegnato sull'immagine originale
  ([aec2graph/visualize.py](../aec2graph/visualize.py)). Gli ambienti sono box semitrasparenti, gli oggetti box
  vuoti, un colore per classe con etichetta e confidenza; gli archi collegano i centri dei box (blu
  `connected_to`, verde `contains`, legenda in alto a destra). `--no-overlays` li disattiva. Se l'immagine
  originale (`meta.images`) non si trova più, si usa quella ridimensionata del dataset;
- `methods.relationformer.predict`: qualunque immagine o cartella, anche fuori dal dataset.

## 10. Metriche ([aec2graph/metrics.py](../aec2graph/metrics.py))

Le metriche di PID2Graph, con soglia IoU 0.5 e accumulate su tutto lo split, sono affiancate da quelle per
ambienti e oggetti:

| Metrica | Definizione |
|---|---|
| `node_mAP` | media delle AP COCO (101 punti) per classe, sulle classi con ground truth (è la *symbol mAP* di PID2Graph, estesa a tutte le classi) |
| `room_mAP` / `item_mAP` | la stessa media, solo sulle classi ambiente / oggetto |
| `node_AP` | AP con un'unica classe: misura solo la localizzazione |
| `room_AP` / `item_AP` | AP a classe unica tra ambienti predetti e annotati (o tra oggetti): un ambiente riconosciuto come ambiente ma del tipo sbagliato è un TP, mentre un oggetto predetto come ambiente è un errore |
| `edge_mAP` | Algoritmo A1 del paper. Si fa il matching ungherese sul GIoU fra i nodi; un arco predetto è un TP se i nodi associati sono collegati da un arco della stessa classe, e i FN contano come positivi mai recuperati. È la media delle AP di `connected_to` e `contains` (riportate anche separatamente) |

Si riportano anche le AP per classe (`AP_node/<classe>`, `AP_edge/<classe>`). Le metriche sono calcolate
complessivamente (`all`) e per fonte. `--exclude-classes` (ad esempio `UnknownItem`) aggiunge il livello
`plans_excl`, dove queste classi sono trattate come regioni "ignore" COCO, come `inlet/outlet` in PID2Graph.
L'IoU non cambia con la scala, quindi valutare in pixel 1024 equivale a valutare in pixel originali.

## 11. Ambienti di esecuzione

**Cluster (SLURM)**, dalla root del repository, come PID2Graph-bench (moduli e venv in `scripts/cluster_env.sh`):

```bash
bash scripts/setup_env.sh                                   # venv condiviso (.venv)
bash methods/relationformer/scripts/setup_env.sh            # venv del metodo + operatore CUDA
sbatch scripts/preprocess.slurm                             # -> data/aec_graphs
EXP=run1 sbatch methods/relationformer/scripts/train.slurm
EXP=run1 sbatch methods/relationformer/scripts/evaluate.slurm
```

**Locale (Windows, PowerShell)**:

```powershell
powershell -ExecutionPolicy Bypass -File methods\relationformer\scripts\setup_env.ps1 -TorchIndex https://download.pytorch.org/whl/cu130
.venv\Scripts\aec2graph-preprocess --out ./data/aec_graphs
.venv\Scripts\python -m methods.relationformer.train --exp-name run1 -b 1 --amp bf16 --workers 2
```

- L'operatore di attenzione deformabile va compilato con la stessa versione **major** di CUDA di PyTorch.
  Su questa macchina: CUDA toolkit 13.4 → PyTorch `cu130`, Visual Studio 18 (`vcvars64.bat`),
  `TORCH_CUDA_ARCH_LIST=12.0` per l'RTX 5060.
- Senza operatore compilato si usa l'implementazione PyTorch, che a 1024 px non entra in 8 GB nemmeno con
  batch 2.
- Con l'operatore compilato, batch 1 e bf16 sulla RTX 5060 Laptop (8 GB) l'iterazione dura circa 1.3 s.

## 12. Riepilogo delle scelte e limiti

| Aspetto | Scelta | Dove |
|---|---|---|
| Struttura | pacchetto condiviso `aec2graph` + `methods/relationformer`, come PID2Graph-bench | — |
| Input | immagine intera con letterbox 1024, senza patch e stitching | `--size` |
| Classi | 56 etichette (default) o macro-classi da YAML | `--class-map` |
| Immagini | tutte le 120, comprese quelle non controllate | — |
| Split | 70/15/15 casuale, stratificato per fonte, seed 42 | `--test-frac`, `--val-frac`, `--seed` |
| `meta.text` | ignorato | — |
| Inizializzazione | ImageNet | `MODEL.ENCODER.PRETRAINED`, `--pretrain` |
| Augmentation | come PID2Graph senza rotazioni piccole, riempimento bianco | `AUGMENT` |
| Iperparametri | sez. 8 | `configs/relationformer.yaml` |
| Metriche | quelle di PID2Graph + mAP/AP per ambienti e oggetti, per fonte | `aec2graph/metrics.py` |

Limiti noti:

- il dataset è piccolo (84 immagini di training) e molte classi hanno meno di 10 esempi: le loro AP, e
  quindi `node_mAP` e `item_mAP`, sono instabili; le macro-classi e `--exclude-classes` aiutano a
  separare gli effetti;
- con 18 immagini di test le metriche per fonte (1–6 immagini) sono indicative;
- gli oggetti più piccoli (circa 1% sotto 8 px a 1024) possono richiedere `--size` maggiori, con più memoria.
