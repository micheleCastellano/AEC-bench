# AEC-bench

Planimetrie annotate come grafi (ambienti e oggetti come nodi, relazioni `connected_to`/`contains` come archi)
e due metodi per convertire un'immagine in GraphML: Relationformer, adattato da PID2Graph-bench,
e ModPipe, basato su due YOLO11s e regole geometriche.

- dati: `data/all-images` (immagini), `data/graphml` (grafi), `data/label-studio` (export di Label Studio);
- regole di annotazione e configurazione: [doc/](doc/); conversione Label Studio → GraphML:
  [experiments/README.md](experiments/README.md);
- pipeline e scelte implementative: **[doc/PIPELINE.md](doc/PIPELINE.md)**.

## Struttura

```
aec2graph/                  pacchetto condiviso: GraphML, preprocessing, dataset, metriche, valutazione
configs/classes/            mappe delle classi (grouped.yaml: room, door, window, openspace, item)
methods/relationformer/     Relationformer: train.py, evaluate.py, predict.py, configs/, scripts/
methods/modpipe/            Metodo modulare: training dei detector, inferenza, OCR e valutazione del grafo
scripts/                    venv condiviso, ambiente del cluster, job SLURM di preprocessing
tests/                      test
```

Tutti i comandi vanno lanciati dalla root del repository.

## Installazione

Locale (Windows): `powershell -ExecutionPolicy Bypass -File methods\relationformer\scripts\setup_env.ps1`
(crea `.venv`; vedi [doc/PIPELINE.md](doc/PIPELINE.md#11-ambienti-di-esecuzione) per la compilazione
dell'operatore CUDA). Cluster: `bash scripts/setup_env.sh` e `bash methods/relationformer/scripts/setup_env.sh`.

## Utilizzo

Per addestrare i due YOLO11s e valutare il grafo sul test con un solo comando,
vedi la [guida ModPipe](methods/modpipe/README.md). I comandi seguenti sono per Relationformer.

```bash
# 1. preprocessing: letterbox 1024 + split 70/15/15 stratificato per fonte
aec2graph-preprocess --out ./data/aec_graphs
aec2graph-preprocess --out ./data/aec_graphs_grouped --class-map configs/classes/grouped.yaml   # macro-classi

# 2. training (checkpoint in trained_weights/relationformer/runs/run1)
python -m methods.relationformer.train --exp-name run1                    # GPU da 8 GB: -b 1 --amp bf16
python -m methods.relationformer.train --exp-name grouped1 --data-root ./data/aec_graphs_grouped

# 3. valutazione sul test (metrics.json, predictions.npz, graphs/*.graphml in pixel originali,
#    overlays/*.png con il grafo predetto disegnato su ogni immagine; --no-overlays per disattivarli)
python -m methods.relationformer.evaluate --checkpoint trained_weights/relationformer/runs/run1/best.pt \
    --split test --out results/relationformer/run1 --save-graphs
aec2graph-evaluate --predictions results/relationformer/run1/predictions.npz --exclude-classes UnknownItem
aec2graph-compare

# 4. immagine -> GraphML
python -m methods.relationformer.predict --checkpoint trained_weights/relationformer/runs/run1/best.pt \
    --out output/ data/all-images/2000-0001.png
```

Su SLURM: `sbatch scripts/preprocess.slurm`, `EXP=run1 sbatch methods/relationformer/scripts/train.slurm`,
`EXP=run1 sbatch methods/relationformer/scripts/evaluate.slurm`.

## Test

```bash
python -m pytest -q tests methods
```
