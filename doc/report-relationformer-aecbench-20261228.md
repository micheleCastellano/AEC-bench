# Relationformer su AEC-bench: risultati sul test

Run `aecbench-20261228`, checkpoint `best.pt` scelto per minima loss di validazione. Sul test di **18 planimetrie**: **46,66 di `node_mAP`** e **44,58 di `edge_mAP`**. Le criticità principali sono la localizzazione degli estremi delle relazioni, le prestazioni sulla sorgente `5000` e il basso rilevamento di alcune classi non rare, in particolare `OpenSpace`.

## Protocollo

Split con seed 42: 84 planimetrie di training, 18 di validazione e 18 di test. Il modello usa un backbone ResNet-101 e immagini con letterbox a 1024 px; il training è durato 200 epoche, con batch 1 e precisione mista BF16. Nel test ci sono 1.024 nodi annotati (229 ambienti e 795 altri nodi) e 1.020 relazioni. Nessuna classe è stata esclusa: 47 delle 56 classi di nodo configurate hanno almeno un'istanza annotata nel test.

Le AP sono espresse in percentuale. Per i nodi, l'AP usa IoU 0,50 e interpolazione COCO a 101 punti. La mAP fa la media delle AP per classe, escludendo le classi senza annotazioni; `node_AP` accorpa tutti i tipi, mentre `room_AP` e `item_AP` ignorano il tipo specifico all'interno del proprio gruppo. Per gli archi, il valutatore abbina gli estremi con l'algoritmo ungherese su GIoU **senza** un requisito di IoU ≥ 0,50; la mAP è la media delle AP non interpolate dei due tipi di relazione. In inferenza gli archi sono già filtrati con `P(relazione presente) ≥ 0,50`, prima del calcolo dell'AP.

## Risultati complessivi

| Metrica | Validazione, `best.pt` | Test, `best.pt` | Test − val (punti) |
| --- | ---: | ---: | ---: |
| `room_mAP` | 52,45 | 51,16 | −1,29 |
| `item_mAP` | 48,84 | 45,29 | −3,55 |
| `node_mAP` | 49,68 | 46,66 | −3,02 |
| `room_AP` | 70,52 | 66,33 | −4,19 |
| `item_AP` | 60,74 | 58,33 | −2,41 |
| `node_AP` | 63,56 | 60,23 | −3,33 |
| `edge_mAP` | 46,60 | 44,58 | −2,02 |

Sul test gli ambienti hanno una mAP superiore agli altri nodi di 5,88 punti. L'AP senza distinzione di tipo è più alta della mAP per classe, ma i due aggregati pesano diversamente le categorie: il divario non misura, da solo, quanti tipi il modello sbaglia. I cali dal validation set al test sono compresi tra 1,29 e 4,19 punti; con 18 planimetrie per split e una composizione diversa, non bastano a dimostrare overfitting.

### Risultati per sorgente

Tabella «All classes» del [log di valutazione](../logs/relationformer-aecbench-20261228.log), con i conteggi delle annotazioni aggiunti.

| Sorgente | `room_mAP` | `item_mAP` | `node_mAP` | `room_AP` | `item_AP` | `node_AP` | `edge_mAP` | Planimetrie | Nodi annotati | Archi annotati |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0000` | 60,54 | 62,54 | 61,85 | 73,35 | 72,02 | 72,73 | 50,78 | 1 | 78 | 79 |
| `2000` | 79,09 | 58,70 | 65,98 | 76,77 | 73,53 | 73,59 | 61,59 | 2 | 109 | 109 |
| `3000` | 90,72 | 85,60 | 87,75 | 90,29 | 89,81 | 89,40 | 76,92 | 1 | 44 | 43 |
| `4000` | 67,43 | 56,55 | 61,21 | 78,43 | 74,45 | 76,09 | 49,38 | 3 | 119 | 119 |
| `5000` | 33,37 | 29,48 | 30,53 | 58,37 | 44,45 | 48,25 | 34,57 | 5 | 400 | 396 |
| `6000` | 61,48 | 62,05 | 61,90 | 66,61 | 58,01 | 60,23 | 44,65 | 6 | 274 | 274 |
| `all` | 51,16 | 45,29 | 46,66 | 66,33 | 58,33 | 60,23 | 44,58 | 18 | 1.024 | 1.020 |

La sorgente `5000` è la più debole e contiene circa il 39% dei nodi e degli archi annotati nel test. La diagnosi a soglia fissa descritta sotto trova un riquadro abbinato per **232/400 nodi (58,0%)** in `5000`, contro **495/624 (79,3%)** nelle altre sorgenti. L'[overlay di 5000_0031](../results/relationformer/aecbench-20261228/overlays/5000_0031.png) è un punto di partenza per la revisione: 41 nodi abbinati su 98 annotati. Non è possibile attribuire il divario a stile grafico, densità o qualità delle annotazioni senza una verifica mirata. Il risultato di `3000`, il più alto, riguarda una sola planimetria. Le AP per sorgente sono calcolate sulle classi presenti nel sottoinsieme; il totale usa tutte le predizioni insieme e non è una media delle righe della tabella.

## Diagnosi sulle predizioni salvate

### Nodi: copertura, tipo e predizioni senza abbinamento

Per separare gli errori di posizione da quelli di tipo, ho abbinato le predizioni con confidenza ≥ 0,25, in ordine decrescente di confidenza, al miglior riquadro annotato ancora libero con IoU ≥ 0,50, senza vincoli di classe. È una diagnosi a soglia fissa, distinta dal calcolo dell'AP. Su 1.024 nodi annotati, **629** hanno un abbinamento dello stesso tipo, **98** un abbinamento di tipo errato e **297** nessun abbinamento. Restano **443 predizioni senza abbinamento**, che possono includere duplicati. La copertura è 182/229 (79,5%) per gli ambienti e 545/795 (68,6%) per gli altri nodi.

| Classe | Occ. train | Occ. test | AP50 test | Tipo corretto | Tipo errato | Non abbinati |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Doors` | 837 | 200 | 73,05 | 156 | 6 | 38 |
| `Window` | 694 | 183 | 57,24 | 121 | 7 | 55 |
| `OpenSpace` | 270 | 60 | 1,84 | 6 | 0 | 54 |
| `Cabinet` | 128 | 31 | 18,22 | 13 | 8 | 10 |
| `UnknownItem` | 107 | 24 | 16,07 | 7 | 9 | 8 |
| `Room` | 85 | 17 | 44,75 | 9 | 7 | 1 |
| `Shower` | 65 | 14 | 17,03 | 4 | 3 | 7 |
| `Armchair` | 25 | 6 | 94,39 | 6 | 0 | 0 |
| `OpenToBelow` | 6 | 2 | 0,00 | 0 | 2 | 0 |

- **`OpenSpace`** (classificata tra gli altri nodi, non tra gli ambienti) resta a 6 abbinamenti su 60 anche accettando tutte le predizioni già salvate. Abbassare la sola soglia diagnostica non recupera i casi mancanti. Da verificare innanzitutto i riquadri e la distinzione tra l'intero open space e le sue zone funzionali annotate.
- **`Room`** è spesso localizzata: 16/17 riquadri abbinati, ma solo 9 con il tipo corretto. `Bedroom` è il tipo errato più frequente (4 casi). Anche la confusione tra `Window` e `Doors` è bidirezionale (7 e 6 casi rispettivamente).
- Gli estremi con poco supporto sono instabili: entrambe le istanze `OpenToBelow` sono abbinate a `Bedroom`, mentre l'AP elevata di `Armchair` si basa su appena sei istanze.

### Archi: localizzazione degli estremi e tipo di relazione

Ho riusato l'abbinamento ungherese del valutatore e, solo per questa diagnosi, ho contato come *ben localizzati* gli archi con IoU ≥ 0,50 per ciascuno dei due estremi, indipendentemente dal tipo dei nodi.

| Relazione | AP ufficiale | Archi annotati | Entrambi gli estremi ben localizzati | Di questi, arco previsto del tipo corretto |
| --- | ---: | ---: | ---: | ---: |
| `connected_to` | 37,08 | 485 | 249 | 234 |
| `contains` | 52,07 | 535 | 323 | 296 |
| **Totale** | **44,58 mAP** | **1.020** | **572** | **530** |

Solo **572/1.020** archi annotati hanno entrambi gli estremi ben localizzati; per **530/572** di questi il modello predice anche il tipo di arco corretto. Questo indica che la copertura dei riquadri è un collo di bottiglia per il recupero delle relazioni. Non implica che gli archi prodotti siano in generale affidabili: il modello ne emette 1.969 e `connected_to` ha un'AP di 15,00 punti inferiore a `contains`.

**Nota sul valutatore.** Se il modello predice un arco tra gli estremi giusti ma con il tipo sbagliato, il codice lo conta come falso positivo per il tipo predetto, ma non come falso negativo per il tipo annotato. Nei risultati salvati questo accade 27 volte per ciascun tipo annotato. Mantenendo invariati abbinamenti e punteggi, ma usando tutti gli archi annotati come denominatore per tipo, si ottiene **42,23** di `edge_mAP` invece di **44,58**. Il primo valore è un controllo diagnostico, non sostituisce il risultato ufficiale; prima di cambiare la metrica di benchmark, occorre verificare la convenzione e ricalcolare tutte le baseline in modo coerente.

## Training e scelta del checkpoint

Le epoche nella tabella seguono il log, che parte da zero. La validazione è stata eseguita ogni cinque epoche.

| Epoca | Train loss | Val loss | `node_mAP` val | `edge_mAP` val | Nota |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 50,6042 | 8,4266 | 0,00 | 0,00 | Prima validazione |
| 99 | 10,8461 | 2,7683 | 39,73 | 27,20 | |
| 149 | 9,0321 | 3,0896 | 45,32 | 36,88 | |
| 154 | 7,3691 | **2,5119** | 49,68 | 46,60 | `best.pt`, minima val loss |
| 184 | 6,3449 | 2,7646 | **52,28** | 54,62 | Picco `node_mAP` |
| 194 | 6,2657 | 2,7720 | 50,65 | **56,40** | Picco `edge_mAP` |
| 199 | 6,1841 | 2,7289 | 50,79 | 55,39 | `last.pt` |

La loss di training tende ancora a scendere dopo l'epoca 154, mentre la loss di validazione non torna al minimo. Le metriche dei grafi, però, migliorano in alcune epoche successive: il picco di `edge_mAP` è **9,80 punti** sopra il valore di `best.pt` in validazione. Questo mostra che la loss e le metriche finali non selezionano necessariamente lo stesso checkpoint. Il test di questo report riguarda solo `best.pt`; non è noto come si comportino sul test le epoche successive. Il training conserva `best.pt` e l'ultimo checkpoint, non tutti i picchi intermedi.

## Priorità per il prossimo esperimento

1. **Scegliere il checkpoint sulla metrica d'uso.** Se l'obiettivo è il grafo, salvare anche il migliore per `edge_mAP` in validazione, riportando sempre la `node_mAP`. Scegliere checkpoint e soglie sulla validazione, non sul test.
2. **Rivedere `5000` e `OpenSpace`.** Controllare un campione con annotazioni accanto alle predizioni, partendo dai nodi senza abbinamento e dalle planimetrie a bassa copertura. Distinguere problemi di riquadro, etichetta e scala prima di decidere se intervenire sui dati o sul modello.
3. **Separare la qualità dei nodi da quella delle relazioni.** Oltre all'AP ufficiale, riportare copertura degli estremi e recupero degli archi con estremi ben localizzati; verificare il conteggio degli errori di tipo nel valutatore prima di confrontare esperimenti.

## Fonti

- [Metriche ufficiali](../results/relationformer/aecbench-20261228/metrics.json), [predizioni](../results/relationformer/aecbench-20261228/predictions.npz), [grafi GraphML](../results/relationformer/aecbench-20261228/graphs/) e [overlay](../results/relationformer/aecbench-20261228/overlays/).
- [Log di training](../logs/relationformer-aecbench-20261228.log), [configurazione](../trained_weights/relationformer/runs/aecbench-20261228/config.yaml) e [annotazioni del test](../data/aec_graphs/test.json).
- [Implementazione delle metriche](../aec2graph/metrics.py). Le metriche ufficiali sono state riprodotte dalle predizioni salvate, senza rieseguire l'inferenza.
