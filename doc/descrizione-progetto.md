# AEC-bench: descrizione del progetto

AEC-bench converte immagini di planimetrie in grafi GraphML. Riprende la pipeline Relationformer di
PID2Graph-bench (Stürmer et al., [arXiv:2411.13929](https://arxiv.org/abs/2411.13929)), adattata alle
planimetrie.

## Dati

- 120 planimetrie (`data/all-images`), provenienti da 6 fonti riconoscibili dal prefisso del nome file.
- Le annotazioni (`data/graphml`) sono grafi non orientati:
  - **nodi**: box con una delle 56 classi della configurazione Label Studio, cioè 11 tipi di ambiente e
    45 di oggetto (porte, finestre, `OpenSpace`, arredi…);
  - **archi**: `connected_to` (ambiente ↔ porta o passaggio) e `contains` (ambiente → oggetto).

## Pipeline

1. **Preprocessing** (`aec2graph-preprocess`):
   - ogni immagine intera viene ridimensionata a 1024 px sul lato lungo e completata con un bordo bianco
     (*letterbox*), senza patch né stitching;
   - split 70/15/15 (84/18/18 immagini) stratificato per fonte;
   - classi: tutte le etichette, oppure 5 macro-classi (`room`, `door`, `window`, `openspace`, `item`).
2. **Modello**: Relationformer invariato rispetto a PID2Graph (backbone ResNet-101 pre-addestrata su
   ImageNet, transformer deformabile, 400 object token + 1 relation token). L'attenzione deformabile è
   compilata come operatore CUDA. La configurazione è adattata a immagini intere e a un dataset piccolo.
3. **Training**: si può lanciare in locale su Windows o sul cluster SLURM. I checkpoint vanno in
   `trained_weights/`.
4. **Valutazione** (`methods.relationformer.evaluate`, `aec2graph-evaluate`):
   - metriche di PID2Graph (mAP e AP dei nodi, `edge_mAP` secondo l'Algoritmo A1 del paper), più mAP e AP
     separate per ambienti e oggetti, complessive e per fonte;
   - salva in `results/` le metriche, i grafi predetti in GraphML (in pixel originali) e un overlay PNG del
     grafo su ogni immagine.
5. **Inferenza** (`methods.relationformer.predict`): converte qualunque immagine in GraphML.

## Struttura

- `aec2graph/`: pacchetto condiviso, indipendente dal modello (dati, metriche, valutazione, visualizzazione).
- `methods/relationformer/`: il metodo.
- `aec2graph-compare`: confronto fra le run.
- Test in `tests/`, documentazione delle scelte in [PIPELINE.md](./PIPELINE.md).

## Stato attuale

- La pipeline funziona da capo a fondo.
- La prima run (`run1`, checkpoint all'epoca 24 delle 300 previste) è ancora debole sul test:
  `node_AP` 7.3%, `edge_mAP` 4.1%.
- Riconosce già porte, finestre e gli ambienti principali, ma produce box duplicati e troppi archi.
- Limiti principali: dataset piccolo, molte classi rare e 75 immagini su 120 annotate ma non ancora
  verificate.
