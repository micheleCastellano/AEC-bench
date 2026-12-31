# YOLO11s: modello unico o detector separati per ambienti e oggetti?

**Raccomandazione:** mantenere per ora i due detector separati come baseline per il grafo. Sul test, il modello unico rileva meglio gli oggetti in aggregato e riduce la coda della latenza, ma abbina meno ambienti e meno porte. Il suo vantaggio nella mAP50 degli ambienti dipende da una sola istanza rara.

## Protocollo

Il [modello unico](../output/yolo-joint/by-verification/20261230-154242-013/train-attempt-1/weights/best.pt) predice 56 classi in una sola passata (11 ambienti e 45 oggetti). La baseline usa due YOLO11s sulla planimetria intera: [ambienti](../output/yolo-rooms/by-verification/20261228-100044-403/train/weights/best.pt) e [oggetti](../output/yolo-items/by-verification/20261230-114024-601/train-full-attempt-1/weights/best.pt). Non sono stati riaddestrati i due baseline.

Si usa lo stesso [split `by-verification`](../output/yolo-joint/by-verification/20261230-154242-013/data/splits.json): 84 planimetrie di train, 18 di validation e 18 di test. Le annotazioni YOLO dei due dataset sono state unite dopo aver verificato gli identificativi e l'identità delle immagini. Il test comprende **198 ambienti e 602 oggetti**, con rispettivamente 11 e 36 classi annotate. Nessuna variante usa ritagli, OCR o archi.

Il modello unico ha completato 100 epoche al primo tentativo, in circa 4 minuti ([log](../logs/aec-yolo-joint-20261230-154242-013.log)). I tre modelli partono da `yolo11s.pt`, usano seed 42 e input a 1024 px. Il batch di training è 8 per il modello unico e il detector oggetti, 2 per il detector ambienti. Quindi il confronto misura le pipeline con i checkpoint disponibili, non il solo effetto di unire l'architettura.

## Risultati sul test

L'AP50 senza classe misura la localizzazione ignorando il tipo. La mAP50 è la media non pesata delle AP50 delle classi presenti nel test. Entrambe usano IoU ≥ 0,50, interpolazione a 101 punti e predizioni a partire da confidenza 0,001. La NMS opera per classe a IoU 0,70.

| Metrica | Due YOLO | YOLO unico |
| --- | ---: | ---: |
| Ambienti — AP50 senza classe | **87,26%** | 85,68% |
| Ambienti — mAP50 (11 classi) | 60,30% | **66,98%** |
| Ambienti — mAP50 senza `OpenToBelow` (controllo di sensibilità) | **66,33%** | 63,67% |
| Oggetti — AP50 senza classe | 73,39% | **74,62%** |
| Oggetti — mAP50 (36 classi) | 54,90% | **57,20%** |
| Oggetti — mAP50 sulle 24 classi con almeno 5 istanze | 55,01% | **57,52%** |

- **Ambienti.** Il modello unico guadagna **6,68 punti** di mAP50, ma escludendo l'unico `OpenToBelow` perde **2,65 punti**. Peggiorano soprattutto `Room` (37,06% → 21,27%), `Outdoor` (72,36% → 62,55%) e `Bathroom` (89,98% → 84,73%).
- **Oggetti.** Il vantaggio del modello unico rimane anche escludendo le classi con meno di cinque istanze. Migliorano, per esempio, `Toilet` (82,83% → 94,51%, 20 istanze) e `Stairs` (61,96% → 67,54%, 15 istanze). Il recupero di oggetti piccoli è più contenuto: **78/144 → 80/144**, a confidenza ≥ 0,25 e IoU ≥ 0,50, senza vincoli di classe (lato minore sotto 16 px sulla scala 1024).
- **Limite di predizioni.** Il valutatore ammette fino a 300 box per gruppo. Prima di separare i due gruppi, il modello unico raggiunge il tetto globale di 600 box in 9/18 immagini; il detector separato di oggetti raggiunge il suo tetto di 300 in 14/18, quello degli ambienti in nessuna. Le AP descrivono questo protocollo; non è stato misurato l'effetto di aumentare i limiti.

### Abbinamenti a soglia fissa e aperture

I conteggi seguenti usano confidenza ≥ 0,25 e IoU ≥ 0,50. Per ambienti e oggetti i box sono abbinati in ordine di confidenza, senza vincoli di classe; il tipo viene controllato dopo. Le confidenze non sono necessariamente calibrate allo stesso modo tra modelli.

| Gruppo | Annotati | Abbinati, due / unico | Tipo corretto, due / unico | Box senza abbinamento, due / unico |
| --- | ---: | ---: | ---: | ---: |
| Ambienti | 198 | 179 / 168 | 140 / 133 | 71 / 62 |
| Oggetti | 602 | 413 / 418 | 366 / 372 | 144 / 137 |

Per le aperture, la tabella seguente richiede anche **la stessa classe durante l'abbinamento**. I conteggi non sono quindi direttamente sommabili a quelli della tabella precedente.

| Classe | Annotate | AP50, due / unico | Abbinate, due / unico | Box senza abbinamento, due / unico |
| --- | ---: | ---: | ---: | ---: |
| `Doors` | 153 | 89,72% / 86,48% | 133 / 128 | 19 / 19 |
| `Window` | 122 | 75,25% / 78,49% | 95 / 98 | 46 / 49 |
| `OpenSpace` | 58 | 2,97% / 2,63% | 2 / 3 | 14 / 12 |

Per il grafo, il punto critico è che il modello unico trova **cinque porte in meno** senza diminuire il numero di box `Doors` senza abbinamento. Migliorano le finestre, ma `OpenSpace` resta un punto debole per entrambi. L'accuratezza delle connessioni non è stata misurata: qui si valutano soltanto i nodi.

## Due esempi verificati

### `5000_0016.png`: il modello unico corregge il tipo, non il box

Entrambe le pipeline localizzano il vano aperto al piano inferiore con IoU simile. La predizione con confidenza maggiore associata dai detector separati è `Garage` (**0,648** di confidenza, **0,820** di IoU); il modello unico predice correttamente `OpenToBelow` (**0,939**, **0,819**). È un guadagno di classificazione, non di localizzazione. Essendo l'unica istanza della classe, vale **0% contro 100%** di AP50 per `OpenToBelow`, con un effetto notevole sulla media degli ambienti.

![OpenToBelow: annotazione e predizioni sulle stesse coordinate](../output/yolo-joint/by-verification/20261230-154242-013/test/report-examples/5000_0016-opentobelow.png)

### `5000_0019.png`: una porta a due ante diventa due box

L'annotazione comprende entrambe le ante in un solo box `Doors`. Il detector separato predice un solo box che copre la porta (**0,884** di confidenza, **0,904** di IoU). Il modello unico produce due box `Doors`, uno per anta, entrambi con confidenza circa **0,769**. Le rispettive IoU con il box annotato sono **0,428** e **0,467**: nessuno raggiunge 0,50. In questo caso il problema è la geometria del box, non il tipo o una confidenza sotto soglia.

![Porta a due ante: il modello unico separa le ante](../output/yolo-joint/by-verification/20261230-154242-013/test/report-examples/5000_0019-doors.png)

## Latenza e decisione

Misura in batch 1 su **NVIDIA A40**, a modelli già caricati, dopo warm-up. Ogni configurazione è stata misurata tre volte su ciascuna delle 18 immagini, alternando l'ordine. Il tempo parte dall'immagine decodificata e arriva ai box in memoria CPU; include il post-processing e, per la baseline, entrambe le inferenze in serie.

| Misura | Due YOLO | YOLO unico |
| --- | ---: | ---: |
| p50 | 161,45 ms | 162,53 ms |
| p90 | 305,84 ms | 250,95 ms |

Due ripetizioni nelle stesse condizioni hanno confermato una p50 quasi identica (161–163 ms). Il p90 è risultato 300–307 ms per i due YOLO e 249–253 ms per il modello unico. **Una passata invece di due riduce la coda di circa il 18% nel benchmark originale, ma non accelera il caso mediano.** Non è una misura del tempo dell'intera pipeline con OCR e costruzione del grafo.

Prima di sostituire i detector separati, conviene applicare **la stessa regola OCR B a entrambi** e confrontare il recupero delle connessioni usando lo stesso algoritmo di costruzione del grafo. In particolare, verificare su validation quando due box di ante vanno ricondotti a una sola porta e se questo migliora le connessioni senza unire porte distinte. Fino a quel controllo, il modello unico resta una valida alternativa per gli oggetti, non un miglioramento dimostrato del grafo.

**Artefatti:** [metriche per classe](../output/yolo-joint/by-verification/20261230-154242-013/test/metrics.json), [predizioni per immagine](../output/yolo-joint/by-verification/20261230-154242-013/test/predictions.json), [implementazione e riproduzione](../experiments/README.md#esperimento-yolo11s-modello-unico-o-detector-separati).
