# Relationformer, YOLO11s e YOLO11s + OCR B sullo stesso test

Sul test `by-verification` (18 planimetrie, 198 ambienti), **YOLO11s localizza meglio gli ambienti**: AP50 senza classe **87,26%**, contro **69,17%** di Relationformer. **YOLO11s + OCR B classifica meglio il tipo**: mAP50 **66,76%**, contro **61,87%** di Relationformer e **60,30%** di YOLO11s. L'OCR corregge **15 etichette**, senza regressioni osservate sugli abbinamenti a soglia fissa; non modifica alcun riquadro.

## Verifica di checkpoint, split e annotazioni

Il [log di training](../logs/relationformer-aecbench-yolo-by-verification.log) registra tutte le 200 epoche, da 0 a 199. Il checkpoint [`last.pt`](../trained_weights/relationformer/runs/aecbench-yolo-by-verification/last.pt) è all'epoca 199. La configurazione incorporata in [`best.pt`](../trained_weights/relationformer/runs/aecbench-yolo-by-verification/best.pt) identifica la run `aecbench-yolo-by-verification` e il dataset `data/aec_graphs_yolo_by_verification`; il checkpoint risale all'epoca 144 (loss di validazione minima: 2,5049). Non è stato usato il vecchio checkpoint.

Ho confrontato i nomi **originali**, estensione inclusa, del [manifest YOLO](../output/yolo-rooms/by-verification/20261228-100044-403/data/splits.json) con gli export Relationformer di [train](../data/aec_graphs_yolo_by_verification/train.json), [validation](../data/aec_graphs_yolo_by_verification/val.json) e [test](../data/aec_graphs_yolo_by_verification/test.json). Le liste coincidono come insiemi, senza duplicati né sovrapposizioni tra split. Anche i 120 PNG in ingresso sono identici byte per byte tra i due export.

| Split | Planimetrie | Verificate | Ambienti YOLO | Ambienti Relationformer |
| --- | ---: | ---: | ---: | ---: |
| Train | 84 | 31 | 1.099 | 1.099 |
| Validation | 18 | 7 | 199 | 199 |
| Test | 18 | 7 | 198 | 197 |

Il confronto è stato fatto per immagine e classe su tutti gli 11 tipi di ambiente. Le coordinate coincidono entro **0,005 px** sulla griglia letterbox 1024, salvo su `2000-0005.jpg` (esportata come `2000-0005.png`): nell'export Relationformer manca un `HallWay` e i riquadri di `Bathroom` e `DiningRoom` differiscono rispettivamente fino a 51,61 e 6,80 px (IoU 0,695 e 0,958).

La differenza è dovuta a una revisione dell'annotazione, non al letterbox. Lo split allineato conserva tutti i 120 record dell'[export Relationformer precedente](../data/aec_graphs/), in cui quella planimetria era nella validation. Il commit `4dcded3` ha poi aggiornato il [GraphML di `2000-0005`](../data/graphml/2000-0005.graphml). Per gli ambienti, l'export YOLO coincide con i GraphML correnti in tutti e tre gli split. **Il riferimento unico del confronto è quindi l'[export YOLO delle annotazioni di test](../output/yolo-rooms/by-verification/20261228-100044-403/data/labels/test/)**, anche per Relationformer.

## Protocollo comune e metriche sugli ambienti

1. Ho eseguito `methods.relationformer.evaluate` con il nuovo checkpoint, `--data-root data/aec_graphs_yolo_by_verification` e `--split test`, salvando [predizioni](../results/relationformer/aecbench-yolo-by-verification/predictions.npz), [metriche native](../results/relationformer/aecbench-yolo-by-verification/metrics.json), [grafi](../results/relationformer/aecbench-yolo-by-verification/graphs/) e [overlay](../results/relationformer/aecbench-yolo-by-verification/overlays/) in una directory separata.
2. Il [confronto comune](../results/relationformer/aecbench-yolo-by-verification/room-comparison.json) usa lo stesso [`GraphEvaluator`](../aec2graph/metrics.py) sulle stesse immagini e annotazioni, con AP interpolata a 101 punti e IoU ≥ 0,50. Per Relationformer ho filtrato le predizioni alle sole 11 classi ambiente prima di calcolare sia l'AP sia gli abbinamenti. L'AP senza classe raggruppa tutti gli ambienti; la mAP è la media non pesata delle 11 AP per classe.
3. Per YOLO11s e YOLO11s + OCR B ho usato le [metriche](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/metrics.json) e l'[audit](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/audit.json) di `test-ocr-b`. Poiché l'audit non contiene tutti i box senza abbinamento, ho ripetuto solo l'inferenza YOLO con il [checkpoint originale](../output/yolo-rooms/by-verification/20261228-100044-403/train/weights/best.pt), riapplicando B alle letture OCR già salvate. Il ricalcolo riproduce le AP archiviate e gli abbinamenti dell'audit. Nessun riaddestramento, nuova lettura OCR o modifica del dizionario o delle soglie.

L'AP usa tutte le predizioni emesse dai rispettivi post-processing, non un taglio a 0,25: YOLO usa confidenza minima 0,001 e IoU NMS 0,70; Relationformer esclude le query la cui classe più probabile è lo sfondo, con soglia nodi configurata a 0,0.

| Metrica | Relationformer | YOLO11s | YOLO11s + OCR B |
| --- | ---: | ---: | ---: |
| AP50 senza classe | 69,17% | **87,26%** | **87,26%** |
| mAP50, 11 classi | 61,87% | 60,30% | **66,76%** |

| Classe | Istanze test | AP50 Relationformer | AP50 YOLO11s | AP50 YOLO11s + OCR B |
| --- | ---: | ---: | ---: | ---: |
| `Bedroom` | 35 | 79,75% | 92,49% | 95,94% |
| `Garage` | 4 | 69,06% | 50,50% | 75,25% |
| `Kitchen` | 16 | 74,26% | 72,67% | 73,40% |
| `Outdoor` | 22 | 62,04% | 72,36% | 76,43% |
| `Room` | 14 | 41,91% | 37,06% | 45,20% |
| `Storage` | 31 | 57,80% | 78,10% | 78,41% |
| `Bathroom` | 26 | 64,16% | 89,98% | 94,24% |
| `LivingRoom` | 15 | 73,21% | 67,06% | 83,65% |
| `HallWay` | 28 | 20,51% | 49,03% | 51,10% |
| `DiningRoom` | 6 | 37,87% | 54,04% | 60,75% |
| `OpenToBelow` | 1 | 100,00% | 0,00% | 0,00% |

Il supporto di `OpenToBelow`, `Garage` e `DiningRoom` è ridotto. In particolare, il 100% di `OpenToBelow` di Relationformer viene da un singolo box corretto in `5000_0016.png` (IoU 0,862, confidenza 0,2488): conta nell'AP, ma non nella diagnosi a 0,25. Senza questa classe, come controllo di sensibilità, le mAP50 sarebbero **58,06%, 66,33% e 73,44%** rispettivamente. Il piccolo vantaggio di Relationformer su YOLO11s nella media delle 11 classi non si mantiene in questo controllo.

## Localizzazione e classificazione a soglia fissa

Per immagine, ho abbinato le predizioni di ambiente con confidenza ≥ 0,25 in ordine decrescente di confidenza. Ogni predizione può prendere il riquadro annotato libero con IoU massima, purché ≥ 0,50, senza vincoli di classe. Il tipo viene controllato dopo l'abbinamento. Questi sono conteggi a un punto operativo, **non AP**. Le confidenze non sono necessariamente calibrate allo stesso modo tra Relationformer e YOLO e le percentuali di tipo corretto possono riferirsi a insiemi di abbinamenti diversi.

| Metodo | Ambienti annotati | Abbinati (copertura) | Tipo corretto tra gli abbinati | Annotazioni senza abbinamento | Predizioni senza abbinamento |
| --- | ---: | ---: | ---: | ---: | ---: |
| Relationformer | 198 | 164 (82,83%) | 137/164 (83,54%) | 34 | 136 |
| YOLO11s | 198 | 179 (90,40%) | 140/179 (78,21%) | 19 | 71 |
| YOLO11s + OCR B | 198 | 179 (90,40%) | 155/179 (86,59%) | 19 | 71 |

Relationformer emette 300 predizioni di ambiente sopra soglia, contro 250 di YOLO; una predizione senza abbinamento può essere un duplicato o avere IoU insufficiente. `HallWay` è il principale errore di copertura per entrambi: 11/28 senza abbinamento in Relationformer, 8/28 in YOLO. Dopo OCR, `Room` resta difficile (5 tipi corretti su 13 abbinati, con tre confusioni verso `Storage`); l'unico `OpenToBelow` abbinato da YOLO resta etichettato `Garage`.

## Che cosa cambia con OCR B

Sui **medesimi 179 box abbinati**, B produce **15 correzioni**, **0 regressioni**, **0 passaggi da un tipo errato a un altro** e 164 etichette invariate. L'OCR è utilizzabile su 80/179 abbinamenti. I cambi di classe sono 19 sulle 2.050 predizioni complessive: quattro avvengono fuori dall'insieme abbinato a soglia operativa. La mAP50 guadagna **6,46 punti percentuali** senza variazioni di box, confidenze, copertura o AP50 senza classe.

| Planimetria | Lettura nell'audit | Tipo YOLO → OCR B | IoU | Overlay verificati |
| --- | --- | --- | ---: | --- |
| `2000-0014.png` | `GARAGE` (94,81/100) | `Bedroom` → `Garage` | 0,974 | [YOLO](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo/overlays/2000-0014.png) · [OCR B](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo_ocr/overlays/2000-0014.png) |
| `6000-0026.png` | `GYM` (96,56/100) | `LivingRoom` → `Room` | 0,933 | [YOLO](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo/overlays/6000-0026.png) · [OCR B](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo_ocr/overlays/6000-0026.png) |

Nel caso del garage, la regola B assegna la scritta al box 0 (confidenza 0,936); negli overlay il contorno in basso a destra resta nella stessa posizione e cambia solo l'etichetta. Il garage era già stato ispezionato: è un esempio del comportamento, non una verifica su un caso nuovo.

## Relationformer: altri nodi e relazioni

Qui si usano le [metriche native](../results/relationformer/aecbench-yolo-by-verification/metrics.json) sul [test del grafo Relationformer](../data/aec_graphs_yolo_by_verification/test.json), che conserva le annotazioni originali di quell'export. Non è il riferimento del confronto sugli ambienti. Le due varianti YOLO non producono né gli altri nodi né gli archi: non c'è una metrica YOLO confrontabile per questi output.

| Metrica nativa Relationformer | Valore | Supporto annotato |
| --- | ---: | ---: |
| AP50 senza classe, altri nodi (`item_AP`) | 57,01% | 601 nodi |
| mAP50 altri nodi (`item_mAP`) | 44,59% | 36 tipi presenti |
| AP50 `Doors` | 69,61% | 153 |
| AP50 `Window` | 60,64% | 122 |
| AP50 `OpenSpace` | 0,20% | 57 |
| AP archi `connected_to` | 27,34% | 392 |
| AP archi `contains` | 37,83% | 391 |
| mAP archi (`edge_mAP`) | 32,58% | 783 archi |

L'AP degli archi non è un'AP50: il valutatore abbina gli estremi con l'algoritmo ungherese su GIoU senza imporre IoU ≥ 0,50 per ciascun estremo. Sono riportati i valori del valutatore nativo, senza reinterpretarli come una precisione geometrica del grafo.

## Conclusione e limiti

Per rilevare **dove** sono gli ambienti, YOLO11s ha un vantaggio di **18,09 punti** di AP50 senza classe su Relationformer. Per assegnare il **tipo**, YOLO11s + OCR B ottiene la mAP50 più alta; il confronto appaiato con YOLO11s attribuisce il guadagno alle etichette, non ai box. Rimangono ambienti mancanti, predizioni extra e confusioni tra tipi, soprattutto per i corridoi e la categoria generica `Room`. Relationformer rimane l'unico dei tre metodi che produce un grafo completo, ma `OpenSpace` e `connected_to` restano punti deboli.

Lo split allineato elimina la differenza nella composizione del test e il riferimento unico evita di valutare i modelli contro annotazioni diverse. Non rendono l'OCR una valutazione su dati mai osservati: B è stata scelta sulla validation, ma il [dizionario OCR](../experiments/yolo_rooms_ocr_dictionary.py) è stato informato anche da planimetrie del test. Il guadagno è verificato su queste 18 immagini; la sua entità su dati mai ispezionati non è verificata. Per stimarla occorre congelare dizionario, regola e soglie prima di valutare un nuovo test.

### Riproduzione

Comando usato dalla radice del progetto (per rieseguirlo senza sovrascrivere gli artefatti, scegliere un altro `--out`):

```bash
methods/relationformer/.venv/bin/python -m methods.relationformer.evaluate \
  --checkpoint trained_weights/relationformer/runs/aecbench-yolo-by-verification/best.pt \
  --data-root data/aec_graphs_yolo_by_verification --split test \
  --batch-size 1 --workers 2 --save-graphs --out results/relationformer/aecbench-yolo-by-verification
```

Per ricalcolare il confronto dalle predizioni Relationformer già salvate:

```bash
PYTHONPATH=. .venv/bin/python results/relationformer/aecbench-yolo-by-verification/compare_rooms.py
```

Lo [script di confronto](../results/relationformer/aecbench-yolo-by-verification/compare_rooms.py) riscrive solo il [JSON del confronto](../results/relationformer/aecbench-yolo-by-verification/room-comparison.json), che contiene anche gli abbinamenti per immagine.
