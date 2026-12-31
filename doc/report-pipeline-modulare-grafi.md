# Da planimetria a GraphML: prima pipeline modulare AEC-bench

La pipeline **immagine → YOLO ambienti + YOLO oggetti → archi geometrici → GraphML** è operativa. Esporta anche un overlay e un audit delle assegnazioni. Sul test allineato, i due YOLO con OCR B ottengono **F1 47,13% su `connected_to` e 33,01% su `contains`**. Relationformer ottiene **15,83% e 25,17%** con lo stesso criterio: predice più archi veri `contains`, ma anche molti più archi errati. Il limite più evidente della pipeline geometrica è l'assegnazione delle finestre.

## Scelte di implementazione

Il [comando di inferenza](../methods/modular.py) usa due YOLO11s sulla planimetria intera a 1024 px: il [checkpoint ambienti](../output/yolo-rooms/by-verification/20261228-100044-403/train/weights/best.pt) e il [checkpoint oggetti](../output/yolo-items/by-verification/20261230-114024-601/train-full-attempt-1/weights/best.pt). Mantiene le predizioni con confidenza ≥ 0,25 dopo la NMS esistente, le riporta in pixel originali e scarta i box degeneri dopo averli tagliati ai bordi dell'immagine. Il [costruttore di archi](../methods/modular.py) non dipende dai modelli e si può usare direttamente sui box annotati.

| Relazione | Regola implementata |
| --- | --- |
| `contains` | Per ciascun oggetto diverso da `Doors` e `OpenSpace`, misura la quota del **box dell'oggetto** coperta da ciascuna stanza. Richiede almeno il 50%; sceglie la quota più alta. A parità, preferisce una stanza che contiene il centro dell'oggetto, poi quella di area minore e infine l'indice più basso. Non usa IoU per assegnare oggetti piccoli e non assegna l'oggetto alla stanza più vicina se manca copertura sufficiente. |
| `connected_to` | Considera i quattro bordi di ogni box stanza. Il bordo deve sovrapporsi tangenzialmente ad almeno il 25% dell'apertura e distare dal suo centro non più della sua semi-estensione lungo l'asse normale, più un margine di 12 px a scala 1024. Il punteggio aumenta con la sovrapposizione e diminuisce con la distanza. Tra coppie di stanze distinte con bordi su lati opposti, preferisce quella con il miglior candidato più debole, poi la somma dei punteggi. Per un `OpenSpace` allungato almeno 2:1, valuta solo i bordi paralleli al suo lato lungo. |

Una porta senza coppia può avere un solo arco verso il lato noto. Un `OpenSpace` ha due archi oppure nessuno: se manca una coppia valida, resta un nodo con il motivo nell'audit. Non vengono creati archi diretti tra ambienti. La configurazione conserva i nodi non assegnati perché rimangano ispezionabili; assenza di assegnazione non significa automaticamente errore, per esempio se un oggetto è realmente esterno.

Gli ID dell'audit sono gli indici a partire da zero dei nodi esportati. Ogni arco GraphML ha anche un punteggio pari al minimo delle confidenze dei due estremi moltiplicato per il punteggio geometrico di assegnazione. È un punteggio diagnostico, non una probabilità calibrata. L'opzione **`--ocr-b`** applica la regola B e il dizionario esistenti prima del filtraggio operativo: modifica solo il tipo degli ambienti, non i box né la topologia. La pipeline non estrae superfici, non inferisce stanze esterne e non usa segmentazione di muri.

## Protocollo e taratura su validation

Il [benchmark](../experiments/modular_graph_eval.py) usa il [manifest `by-verification`](../output/yolo-rooms/by-verification/20261228-100044-403/data/splits.json) (84/18/18) e i [GraphML correnti](../data/graphml/) come riferimento unico. In particolare, `2000-0005` usa la versione aggiornata anche quando si valutano le predizioni salvate di Relationformer. Non è stato riaddestrato nessun modello.

Per valutare gli archi su nodi predetti, gli estremi sono abbinati uno a uno per stessa classe e IoU ≥ 0,50. L'assegnamento massimizza prima il numero di abbinamenti validi, poi la somma delle IoU. Un arco è corretto solo se **entrambi gli estremi** corrispondono e il tipo dell'arco è quello annotato. Si riportano conteggi e precisione, recall e F1 aggregati per relazione. Nell'oracolo con i box annotati, gli ID dei nodi coincidono già. Il benchmark non usa l'`edge_mAP` nativa di Relationformer: quel valutatore ha un protocollo diverso.

Ho variato due soli parametri sui **box annotati delle 18 immagini di validation**, scegliendo il massimo F1 per il tipo di arco corrispondente; a parità, la precisione ha la precedenza, poi la soglia più restrittiva. Tutte le altre regole sono rimaste fisse. I [risultati della griglia](../results/modular/by-verification-v1/calibration.json) sono:

| Regola | Valori provati | F1, nello stesso ordine | Scelta |
| --- | --- | --- | --- |
| Quota di box coperta per `contains` | 50%, 75%, 90% | 74,72%, 74,27%, 73,66% | **50%** |
| Margine per `connected_to`, px a scala 1024 | 4, 8, 12, 16, 24 | 91,79%, 91,76%, 91,87%, 91,72%, 91,86% | **12 px** |

La differenza tra 12 e 24 px è inferiore a 0,01 punti prima dell'arrotondamento: non indica che il margine di 12 px sia intrinsecamente migliore. Dopo questa scelta, le impostazioni sono rimaste fisse sul test.

### Che cosa si perde passando dai box annotati ai detector

| Input in validation | `connected_to`: corretti / annotati | F1 | `contains`: corretti / annotati | F1 |
| --- | ---: | ---: | ---: | ---: |
| Tutti i box annotati | 390/432 | 91,87% | 297/488 | 74,72% |
| Ambienti predetti, oggetti e aperture annotati | 217/432 | 55,64% | 182/488 | 46,43% |
| Ambienti annotati, oggetti e aperture predetti | 280/432 | 69,74% | 180/488 | 46,27% |
| Entrambi i gruppi predetti, due YOLO | 184/432 | 46,70% | 119/488 | 30,99% |

Per `connected_to`, sostituire i soli ambienti annotati costa più recall che sostituire le sole aperture: la regola cerca i bordi dei box stanza, quindi un ambiente mancante, mal classificato o con un bordo spostato può impedire il collegamento. Per `contains` i due gruppi predetti penalizzano in misura simile. Ma il problema esiste già con box perfetti: dei **191 `contains` mancati dall'oracolo, 166 riguardano finestre**. In 48 casi (38 finestre) il box non ha alcuna intersezione con la stanza indicata nell'annotazione; nessuna soglia positiva di sola sovrapposizione può recuperare quei casi.

## Confronto di grafi sul test

Sono state confrontate cinque varianti sulle stesse 18 immagini: due YOLO e YOLO unico, ciascuno senza e con OCR B, più [Relationformer della run allineata](../results/relationformer/aecbench-yolo-by-verification/predictions.npz). Per YOLO unico si riusano le [predizioni salvate](../output/yolo-joint/by-verification/20261230-154242-013/test/predictions.json). Per entrambi gli esperimenti OCR si riapplica B alle stesse [letture OCR archiviate](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/audit.json), senza modificare dizionario o soglie. Anche per Relationformer si eliminano i nodi sotto 0,25 e gli archi che li toccano, mantenendo il filtro relazioni nativo. Le confidenze dei detector non sono necessariamente calibrate allo stesso modo.

| Pipeline | Relazione | Corretti / predetti | Annotati | Precisione | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Due YOLO | `connected_to` | 149/285 | 394 | 52,28% | 37,82% | 43,89% |
| Due YOLO + OCR B | `connected_to` | 160/285 | 394 | 56,14% | **40,61%** | **47,13%** |
| YOLO unico | `connected_to` | 136/273 | 394 | 49,82% | 34,52% | 40,78% |
| YOLO unico + OCR B | `connected_to` | 155/273 | 394 | **56,78%** | 39,34% | 46,48% |
| Relationformer | `connected_to` | 149/1.488 | 394 | 10,01% | 37,82% | 15,83% |
| Due YOLO | `contains` | 99/233 | 391 | 42,49% | 25,32% | 31,73% |
| Due YOLO + OCR B | `contains` | 103/233 | 391 | 44,21% | 26,34% | 33,01% |
| YOLO unico | `contains` | 98/217 | 391 | 45,16% | 25,06% | 32,24% |
| YOLO unico + OCR B | `contains` | 101/217 | 391 | **46,54%** | 25,83% | **33,22%** |
| Relationformer | `contains` | 183/1.063 | 391 | 17,22% | **46,80%** | 25,17% |

- **Collo di bottiglia dei nodi.** Per due YOLO + OCR B, **190/394** `connected_to` e **182/391** `contains` annotati hanno almeno un estremo che non si abbina con classe corretta e IoU ≥ 0,50. Nessuna regola sugli archi può recuperarli mantenendo fisse quelle predizioni. Tra gli archi con entrambi gli estremi abbinabili, restano comunque 44 `connected_to` e 106 `contains` non recuperati.
- **Effetto dell'OCR.** Con due YOLO aumenta il numero di archi corretti di 11 per `connected_to` e 4 per `contains`, senza cambiare box o archi esportati. L'OCR rende abbinabili più estremi perché ne corregge il tipo. Ho verificato la stessa invarianza della topologia anche per YOLO unico. Il dizionario è stato informato dal test: il guadagno non è una stima su dati mai osservati.
- **Controlli strutturali.** Con due YOLO + OCR B risultano 156 oggetti senza stanza, 4 porte senza collegamento e 3 `OpenSpace` senza due stanze. Nessun arco ha estremi di tipo non ammesso, nessun oggetto ha due proprietari e nessuna porta ha più di due ambienti. Nello stesso punto operativo, Relationformer produce 340 archi con estremi incompatibili con i tipi ammessi e 223 oggetti assegnati a più stanze. I grafi di Relationformer sono stati valutati senza correzioni postume.

## Esempi e audit

1. **Porta con un lato noto e passaggio con due lati.** In [6000-0031, overlay con box annotati](../results/modular/by-verification-v1/val/oracle/overlays/6000-0031.png), la porta 76 riceve il solo arco annotato verso `Room` (nodo 10); l'`OpenSpace` 79 collega `HallWay` e `LivingRoom` in accordo con le annotazioni. L'[audit](../results/modular/by-verification-v1/val/oracle/audit/6000-0031.json) mostra i bordi candidati e conferma che non è stato inventato un secondo lato per la porta.
2. **Finestra sul muro, senza intersezione con la stanza.** In [5000_0031, overlay con box annotati](../results/modular/by-verification-v1/val/oracle/overlays/5000_0031.png), la finestra 61 termina a `y=189` px, mentre il box della stanza annotata inizia a `y=190` px. L'[audit](../results/modular/by-verification-v1/val/oracle/audit/5000_0031.json) riporta `insufficient_overlap`: manca un arco reale, senza alcun errore di rilevamento. Per le finestre serve quindi una regola di appartenenza al bordo.
3. **Controllo end-to-end con OCR.** In [2000-0014](../results/modular/by-verification-v1/test/separate_ocr_b/overlays/2000-0014.png) la regola B cambia un ambiente da `Bedroom` a `Garage`; rispetto alla versione senza OCR si passa da 6 a 8 `connected_to` corretti sulla planimetria, senza aggiungere archi. Il [GraphML della prova da immagine con OCR dal vivo](../results/modular/by-verification-v1/cli-ocr-smoke/graphs/2000-0014.graphml) coincide per box, classi e archi con quello ricalcolato dalle letture archiviate.

## Estensione: assegnare le finestre al bordo della stanza

L'opzione **`--window-wall`** prova questa regola solo per una `Window` che non ha già una stanza secondo la regola del 50%. Non modifica gli assegnamenti esistenti, i riquadri o le altre classi. Le finestre restano oggetti con al massimo un arco `contains`, non aperture `connected_to`.

La regola riusa il punteggio geometrico dei bordi: richiede almeno il 25% di sovrapposizione tangenziale e usa la distanza dal centro della finestra al bordo. Per un box allungato almeno 2:1, considera solo bordi paralleli al suo lato lungo. Per ogni stanza conserva il suo bordo con punteggio massimo. Se sono candidate più stanze, assegna la finestra solo se la differenza tra i due punteggi più alti supera il margine di ambiguità; altrimenti non crea l'arco e lo segnala nell'audit.

Su **validation**, con tutti i box annotati, ho scelto il massimo F1 per i soli archi `contains` delle finestre. Ho provato tolleranze geometriche di 4, 8, 12, 16 e 24 px a scala 1024, e differenze minime di punteggio di 0,00, 0,05, 0,10 e 0,20. A parità di F1 ho preferito la precisione, poi la tolleranza più piccola e infine la differenza minima più grande. La scelta è **8 px oltre la semi-estensione normale del box** e **0,05** di differenza: 8, 12 e 16 px erano a pari merito con questo scarto. Dopo la scelta ho misurato la stessa regola anche con i due detector, senza OCR o riaddestramento.

| Input in validation | Regola | Archi finestra corretti / predetti (170 annotati) | Precisione | Recall | F1 finestra | F1 `contains` complessivo |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Box annotati | Solo copertura | 4/5 | 80,00% | 2,35% | 4,57% | 74,72% |
| Box annotati | Copertura + bordo | **155/158** | 98,10% | 91,18% | **94,51%** | **94,51%** |
| Due YOLO | Solo copertura | 3/10 | 30,00% | 1,76% | 3,33% | 30,99% |
| Due YOLO | Copertura + bordo | **92/152** | 60,53% | 54,12% | **57,14%** | **45,71%** |

Con i due YOLO si aggiungono **89 archi corretti e 53 falsi positivi** secondo il criterio sui due estremi. La nuova regola rinuncia a 24 finestre predette per ambiguità e a 21 perché non trova un bordo compatibile. Per 65 dei 170 archi finestra annotati almeno un estremo non è abbinabile: questi non si recuperano cambiando la sola regola di assegnazione. Ho verificato sugli export di tutte le 18 planimetrie che i nodi e gli archi precedenti non cambiano. F1 `connected_to` resta 91,87% con i box annotati e 46,70% con i box predetti.

Nell'[overlay aggiornato di `5000_0031`](../results/modular/window-wall-validation-v1/window_wall/oracle/overlays/5000_0031.png), la finestra 61 dell'esempio precedente viene assegnata correttamente alla stanza 0, lungo il bordo superiore, anche con intersezione nulla. Sulla stessa immagine la finestra 64 resta senza arco: due stanze ottengono punteggi circa 0,734 e 0,686, con uno scarto inferiore a 0,05 ([audit](../results/modular/window-wall-validation-v1/window_wall/oracle/audit/5000_0031.json)).

I risultati sono **solo di validation**, non una stima su dati nuovi: il test precedente non è stato rieseguito né aggiornato e l'opzione resta disattivata di default. La [griglia completa e i risultati per immagine](../results/modular/window-wall-validation-v1/metrics.json) e i [grafi con la nuova regola](../results/modular/window-wall-validation-v1/window_wall/) sono salvati separatamente. Per riprodurre:

```bash
.venv/bin/python -m experiments.modular_graph_eval --window-validation --device 0 \
  --out results/modular/window-wall-rerun

.venv/bin/python -m methods.modular --window-wall --device 0 \
  --out results/modular/esempio-finestre data/all-images/5000_0031.png
```

## Diagnosi di `connected_to` su porte e passaggi aperti

Ho confrontato le stesse **18 planimetrie di validation**, mantenendo fisse la regola dei bordi per le aperture e quella delle finestre. Ho riusato i box predetti esportati in GraphML (coordinate a due decimali, soglia 0,25), senza OCR, e verificato che gli archi dei due YOLO coincidessero con quelli archiviati. Anche i conteggi aggregati `connected_to` coincidono con il benchmark precedente per tutte e quattro le combinazioni. L'abbinamento è uno a uno, a parità di classe e con IoU ≥ 0,50. Ogni arco è valutato per una sola stanza, quindi un'apertura fra due stanze contribuisce con due archi.

| Ambienti | Oggetti e aperture | `Doors`: corretti / predetti (322 annotati) | Precisione / recall | `OpenSpace`: corretti / predetti (110 annotati) | Precisione / recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Annotati | Annotati | 291/315 | 92,38% / 90,37% | 99/102 | 97,06% / 90,00% |
| Predetti | Annotati | 188/306 | 61,44% / 58,39% | 29/42 | 69,05% / 26,36% |
| Annotati | Predetti | 272/345 | 78,84% / 84,47% | 8/26 | 30,77% / 7,27% |
| Predetti | Predetti | 178/334 | 53,29% / 55,28% | 6/22 | 27,27% / 5,45% |

Con entrambi i detector, **212 dei 248 archi mancanti non hanno almeno un estremo abbinabile**. La diagnosi distingue le cause sull'arco, senza sommarle due volte:

| Causa dell'arco mancante con due YOLO | `Doors` | `OpenSpace` |
| --- | ---: | ---: |
| Manca solo l'abbinamento alla stanza | 88 | 4 |
| Manca solo l'abbinamento all'apertura | 15 | 50 |
| Non è abbinabile nessuno dei due estremi | 5 | 50 |
| Estremi abbinati, stanza esclusa dai candidati geometrici | 8 | 0 |
| Estremi abbinati, stanza candidata ma non selezionata | 28 | 0 |
| **Totale** | **144** | **104** |

- **Porte:** nei 93 archi con stanza non abbinabile, 54 avevano almeno un box stanza con IoU ≥ 0,50 ma solo con classe diversa; gli altri 39 non avevano alcun box stanza sopra soglia IoU. Il controllo conservativo per box divisi non ha segnalato coppie: cercava due predizioni `Doors` non già abbinate, ognuna contenuta per almeno l'80% nella porta annotata, con IoU individuale in [0,20; 0,50), IoU reciproca ≤ 0,20 e IoU del riquadro che le racchiude ≥ 0,50. Questo non esclude altri tipi di frammentazione, ma non dà evidenza per introdurre ora una fusione delle ante. Dei 156 falsi positivi, 142 hanno almeno un estremo non abbinabile.
- **Passaggi aperti:** 100 archi su 110 non hanno un `OpenSpace` abbinabile, corrispondenti a 50 aperture annotate distinte. Per 98 dei 100 archi non c'è alcun box oggetto predetto con IoU ≥ 0,50, anche ignorando la classe; nei due rimanenti c'è un box `Doors`. Non si può distinguere, dal solo export, una mancata rilevazione da una localizzazione insufficiente. Dei 16 falsi positivi, 15 hanno almeno un estremo non abbinabile.

Due esempi verificati, con i box annotati e predetti affiancati:

1. [0000-0004: porta rilevata, cucina classificata come camera](../results/modular/aperture-audit-validation-probe-v1/examples/0000-0004-door-room.png). La porta 24 è abbinata alla predizione 46 e il grafo genera un arco verso il box stanza 8 predetto. Il box coincide quasi con la cucina annotata (IoU 0,985), ma l'etichetta `Bedroom` impedisce di contare l'arco verso `Kitchen` come corretto.
2. [4000-0017: passaggio aperto mancante fra cucina e sala da pranzo](../results/modular/aperture-audit-validation-probe-v1/examples/4000-0017-missed-openspace.png). Le due stanze sono abbinabili; nessun box oggetto predetto supera IoU 0,50 con `OpenSpace` 24. Mancano entrambi gli archi e allargare il margine geometrico non può aggiungerli.

### Prova mirata: soglia più bassa solo per `OpenSpace`

Ho rieseguito il solo detector oggetti con gli stessi pesi e la stessa NMS, aggiungendo ai grafi archiviati esclusivamente le proposte `OpenSpace` sotto 0,25. Ho verificato la corrispondenza delle proposte sopra soglia con i box archiviati e che nessun arco fra nodi già presenti cambiasse. Il punteggio degli archi delle porte resta invariato.

| Soglia `OpenSpace` | Nodi aggiunti | Archi corretti / predetti | Precisione | Recall | F1 `OpenSpace` | F1 `connected_to` totale |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0,25 | 0 | 6/22 | 27,27% | 5,45% | 9,09% | 46,70% |
| 0,20 | 11 | 8/38 | 21,05% | 7,27% | 10,81% | 46,27% |
| 0,15 | 23 | 10/54 | 18,52% | 9,09% | 12,20% | 45,85% |
| 0,10 | 47 | 10/74 | 13,51% | 9,09% | 10,87% | 44,76% |
| 0,05 | 118 | 10/146 | 6,85% | 9,09% | 7,81% | 41,23% |

**Decisione:** mantengo la soglia 0,25. A 0,15 si guadagnano quattro archi veri ma se ne aggiungono 28 falsi; il guadagno sulla sola classe non compensa il calo totale. Il prossimo intervento dovrebbe mirare al rilevamento dei passaggi aperti, iniziando dalla revisione delle annotazioni `OpenSpace` nel train e dalla separazione dei varchi visibili dai confini tra ambienti senza un simbolo riconoscibile. Per le porte ha più potenziale correggere gli estremi stanza che fondere le ante. Nessun parametro di produzione è cambiato e il test non è stato rieseguito.

Il [risultato completo per immagine e arco](../results/modular/aperture-audit-validation-probe-v1/metrics.json) include gli indici dei nodi, i candidati geometrici e le alternative di classe. Riproduzione delle metriche:

```bash
YOLO_OFFLINE=true .venv/bin/python -m experiments.modular_aperture_audit \
  --probe-openspace --device 0 --out results/modular/aperture-audit-rerun
```

Senza `--probe-openspace`, l'audit riusa solo gli export e non richiede inferenza.

## Audit delle annotazioni `OpenSpace` nel training

Ho controllato solo il **train** del manifest `by-verification`, confrontando i GraphML con i file di etichette del detector oggetti addestrato su planimetrie intere. Tutti i **294 box** `OpenSpace` coincidono dopo il letterbox a 1024 px, e ciascuno ha esattamente due archi `connected_to` verso stanze distinte. La classe è presente in **77 planimetrie su 84** e in tutte le sei sorgenti. Non emerge una perdita di etichette nel passaggio da GraphML a YOLO.

| Sorgente | Planimetrie con `OpenSpace` / totali | Box `OpenSpace` | Lato corto <8 px | 8–<16 px | ≥16 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000 | 3/3 | 9 | 0 | 7 | 2 |
| 2000 | 10/11 | 46 | 10 | 24 | 12 |
| 3000 | 4/5 | 7 | 0 | 5 | 2 |
| 4000 | 11/12 | 38 | 15 | 23 | 0 |
| 5000 | 26/27 | 113 | 8 | 45 | 60 |
| 6000 | 23/26 | 81 | 1 | 37 | 43 |
| **Totale** | **77/84** | **294** | **34** | **141** | **119** |

Il **66,0%** dei box proviene dalle sorgenti `5000` e `6000`; il **59,5%** ha lato corto inferiore a 16 px (mediana **14,2 px**). Questi conteggi misurano la presenza della classe nell'export, non la completezza delle annotazioni: sette immagini non hanno `OpenSpace` annotati e l'audit non stabilisce se contengano varchi omessi.

### Revisione visiva

Ho ispezionato **29 box di 25 planimetrie**, selezionandone fino a due per combinazione di sorgente e fascia dimensionale, con seed 42 e priorità a planimetrie non ancora scelte. Gli angoli arancioni sugli overlay indicano il riquadro annotato, non il disegno originale. La classificazione è conservativa:

| Esito | Criterio visivo | Box nel campione |
| --- | --- | ---: |
| Varco riconoscibile | Interruzione riconoscibile fra elementi di parete o indicazione esplicita di apertura | 5 |
| Confine funzionale | Limite fra zone adiacenti, per esempio lungo il fronte di un arredo o su una linea di suddivisione, senza un vano di parete riconoscibile | 12 |
| Incerto | Il disegno non distingue chiaramente un varco da un confine, oppure il box è accanto a elementi che confondono la lettura | 12 |

Due esempi mostrano perché non basta restringere o allargare i riquadri:

- [3000-0003, nodo 22](../results/modular/openspace-train-audit-v1/source-3000.png): fra `Kitchen` e `LivingRoom` il vano è delimitato da due spallette e compare la scritta `CASED OPENING`. Nella stessa tavola il nodo 24 marca invece una zona senza un varco disegnato nel box.
- [5000_0010, nodo 78](../results/modular/openspace-train-audit-v1/source-5000.png): fra `Kitchen` e `DiningRoom` il box segue il fronte degli arredi della cucina; non c'è una discontinuità di parete che ne definisca la posizione.

Il campione è deliberatamente bilanciato per sorgente e dimensione e la lettura non ha un secondo revisore: **i conteggi non stimano le percentuali dell'intero train**. Mostrano però che la classe include sia un segnale grafico localizzabile sia una relazione spaziale annotata per convenzione. I dettagli sono nel [censimento completo](../results/modular/openspace-train-audit-v1/census.json) e nel [registro della revisione](../results/modular/openspace-train-audit-v1/visual-review.tsv).

**Decisione:** non riaddestro e non cambio le etichette sulla base del solo campione. Il prossimo intervento è marcare nel train, come metadato reversibile, `varco`, `confine` e `incerto`, con una seconda revisione dei casi dubbi e un controllo dei possibili varchi omessi. Questo permetterà di confrontare un detector dei soli varchi visibili con la ricostruzione dei confini dalle stanze, senza eliminare questi ultimi dal grafo o modificare lo schema GraphML. I dati di validation e test, i checkpoint e la pipeline restano invariati.

Per riprodurre censimento, campione e tavole (il registro è una revisione visiva separata):

```bash
.venv/bin/python -m experiments.openspace_train_audit \
  --out results/modular/openspace-train-audit-rerun
```

### Metadati provvisori per tutti i box del train

Ho esteso la revisione visiva ai **294 `OpenSpace` annotati**. Le [15 tavole numerate](../results/modular/openspace-train-review-v1/packet.json) permettono di risalire al ritaglio di ogni decisione. La revisione usa gli stessi tre esiti del campione; in presenza di scale, simboli di porta, spallette non distinguibili o contesto insufficiente, conserva `incerto` anziché forzare un sottotipo.

| Sorgente | Varco visibile | Confine funzionale | Incerto |
| --- | ---: | ---: | ---: |
| 0000 | 3 | 3 | 3 |
| 2000 | 7 | 22 | 17 |
| 3000 | 4 | 2 | 1 |
| 4000 | 3 | 16 | 19 |
| 5000 | 16 | 57 | 40 |
| 6000 | 15 | 45 | 21 |
| **Totale** | **48** | **145** | **101** |

Il [file dei metadati](../results/modular/openspace-train-review-v1/metadata.json) è separato dalle annotazioni: ogni riga è identificata da planimetria e ID originale del nodo GraphML e conserva riquadro, stanze e riferimento alla tavola. Prima della pubblicazione lo script verifica che gli ID appartengano al train, che box e relazioni coincidano con il censimento e che ci sia una decisione per ogni tile. Non modifica GraphML o etichette YOLO. Le 29 decisioni già registrate coincidono con l'estensione, ma questo confronto non è una seconda revisione indipendente.

Esempi: [varco scritto sulla tavola, tile 03.18](../results/modular/openspace-train-review-v1/sheet-03.png), [confine lungo gli arredi, tile 07.05](../results/modular/openspace-train-review-v1/sheet-07.png) e [risalto di parete vicino a una porta, tile 12.03](../results/modular/openspace-train-review-v1/sheet-12.png), lasciato incerto. La [coda dei 101 incerti](../results/modular/openspace-train-review-v1/second-review.tsv) offre al secondo revisore i riferimenti e tre campi da compilare: esito (`varco`, `confine` o `incerto`), revisore e motivazione.

Ho anche fatto una ricognizione delle [prime quattro](../results/modular/openspace-train-review-v1/no-openspace-1.png) e delle [ultime tre](../results/modular/openspace-train-review-v1/no-openspace-2.png) planimetrie train senza `OpenSpace` annotati. Non ho trovato un'omissione da confermare con questa ricognizione: per esempio, il confine `HallWay`–`LivingRoom` in `4000-0011` è già rappresentato da porte, mentre il bordo accanto alla scala in `6000-0033` dà su `OpenToBelow`. La ricognizione non esclude omissioni, in particolare nelle planimetrie che contengono già aperture.

Per riprodurre le tavole e pubblicare gli stessi esiti in una directory nuova:

```bash
.venv/bin/python -m experiments.openspace_train_review \
  --out results/modular/openspace-train-review-rerun
.venv/bin/python -m experiments.openspace_train_review \
  --out results/modular/openspace-train-review-rerun \
  --decisions results/modular/openspace-train-review-v1/first-pass.tsv
```

Le decisioni restano **provvisorie**: `incerto` non significa «negativo» o «scartabile». Nessun riaddestramento è stato avviato; validation e test non sono stati riletti o modificati in questa fase.

### Seconda lettura alla cieca e riconciliazione

Un secondo revisore AI ha letto **113 ritagli del train**: i 101 casi incerti e 12 controlli, uno per ciascuna combinazione di sorgente e sottotipo già deciso. I controlli sono estratti con seed 42 e mescolati ai casi incerti. Le tavole mostrano solo un codice anonimo e un contesto più ampio della prima passata; il revisore non ha ricevuto gli esiti precedenti né la distinzione fra casi incerti e controlli. Non si tratta di una validazione umana.

| Prima lettura | Seconda: varco | Seconda: confine | Seconda: incerto | Totale |
| --- | ---: | ---: | ---: | ---: |
| Incerto | 17 | 4 | 80 | 101 |
| Varco (controlli) | 5 | 1 | 0 | 6 |
| Confine (controlli) | 0 | 3 | 3 | 6 |

**Otto controlli su dodici concordano**; in tre casi il secondo giudizio resta incerto e in uno i due giudizi propongono sottotipi diversi. È un piccolo campione stratificato, non una stima dell'accordo su tutto il train. Fra i 101 casi inizialmente incerti ci sono 21 proposte motivate da un solo giudizio conclusivo: restano `incerto` finché non vengono confermate. Gli 80 casi incerti in entrambe le letture e i quattro controlli non concordi restano anch'essi aperti. I 181 casi non selezionati mantengono il solo esito provvisorio della prima passata.

Esempi: [06.01](../results/modular/openspace-train-blind-v1/sheet-06.png) è un varco concorde, esplicitamente marcato `32x80 CASED OPENING`; [03.05](../results/modular/openspace-train-blind-v1/sheet-03.png) è proposto come varco per i due estremi di parete, ma non ancora confermato; [04.02](../results/modular/openspace-train-blind-v1/sheet-04.png) resta incerto perché il simbolo di una porta a battente interessa il riquadro.

Il [metadato riconciliato](../results/modular/openspace-train-blind-v1/metadata.json) conserva separatamente entrambi i giudizi; il [metadato della prima passata](../results/modular/openspace-train-review-v1/metadata.json) non è stato sovrascritto. La [coda di arbitraggio](../results/modular/openspace-train-blind-v1/adjudication.tsv) contiene **105 casi**, con collegamento ai due ritagli e campi per esito, revisore e motivazione. Le 21 proposte sono il gruppo da verificare per primo; seguono i quattro controlli non concordi, utili per calibrare i criteri. Gli 80 casi senza un giudizio conclusivo richiedono più contesto o una decisione sulla convenzione di annotazione.

```bash
.venv/bin/python -m experiments.openspace_train_review \
  --blind-from results/modular/openspace-train-review-v1/metadata.json \
  --out results/modular/openspace-train-blind-rerun
.venv/bin/python -m experiments.openspace_train_review \
  --blind-decisions results/modular/openspace-train-blind-v1/blind-decisions.tsv \
  --reviewer 'secondo revisore AI alla cieca' \
  --out results/modular/openspace-train-blind-rerun
```

Non uso i soli casi concordi per riaddestrare: sarebbero otto controlli selezionati per l'audit, non un insieme di training rappresentativo. GraphML, etichette YOLO, checkpoint, validation e test restano invariati.

### Variante YOLO: esclusione selettiva dei confini funzionali

Per questa ablazione ho selezionato tutti i **122 `OpenSpace` del train** che separano due classi diverse tra `Kitchen`, `LivingRoom` e `DiningRoom`. Un revisore AI ha letto i 122 ritagli in ordine mescolato, senza conoscere le decisioni precedenti. Ho escluso dal nuovo dataset un box soltanto se risultava `confine` in entrambe le letture e non aveva una decisione da arbitrare. La concordanza rende la selezione più prudente, ma non equivale a una convalida umana.

| Coppia | Box candidati | Box rimossi dalla copia YOLO | Box conservati |
| --- | ---: | ---: | ---: |
| `DiningRoom`–`LivingRoom` | 45 | 24 | 21 |
| `DiningRoom`–`Kitchen` | 39 | 23 | 16 |
| `Kitchen`–`LivingRoom` | 38 | 18 | 20 |
| **Totale** | **122** | **65** | **57** |

Il nuovo export contiene **229 `OpenSpace` in train**, rispetto a 294 nella baseline. Le 65 rimozioni interessano 47 planimetrie. Dei 96 confini classificati come tali prima del controllo, 31 non sono stati confermati e restano nel dataset. I varchi, gli incerti e tutti i 14 casi `HallWay`–`HallWay` sono rimasti intatti. Un esempio rimosso è il [fronte degli arredi di `5000_0010`, nodo 78 (tile 03.14)](../results/modular/openspace-functional-review-v1/sheet-03.png); nella stessa tavola il [varco disegnato di `3000-0003`, nodo 22 (tile 03.16)](../results/modular/openspace-functional-review-v1/sheet-03.png) è confermato e resta in train.

La [configurazione YOLO della variante](../results/modular/openspace-filtered-train-v1/full/data.yaml) usa solo planimetrie intere. Il [registro delle esclusioni](../results/modular/openspace-filtered-train-v1/exclusions.tsv) contiene gli ID originali GraphML e i numeri delle righe eliminate nelle etichette sorgente. L'[audit del filtro](../results/modular/openspace-filtered-train-v1/filter-audit.json) include anche le decisioni sui box conservati. Ho verificato byte per byte che **tutte le 120 immagini, tutte le etichette di validation e test e tutte le altre righe di train** coincidano con la baseline. I GraphML, i box delle stanze e i collegamenti originali non cambiano.

Per rigenerare il pacchetto della lettura e l'export, usare directory nuove:

```bash
.venv/bin/python -m experiments.openspace_yolo_filter \
  --out results/modular/openspace-functional-review-rerun
.venv/bin/python -m experiments.openspace_yolo_filter \
  --decisions results/modular/openspace-functional-review-v1/blind-decisions.tsv \
  --reviewer 'revisore AI alla cieca per confini funzionali' \
  --out results/modular/openspace-filtered-train-rerun
```

Il filtro non riaddestra il detector. Il prossimo confronto deve separare varchi visibili e confini funzionali nella validation e mantenere fissi inizializzazione, split e impostazioni rispetto alla baseline. Il test non è stato valutato.

### Confronto dopo il training filtrato: varchi visibili in validation

I due checkpoint derivano dallo stesso modello iniziale e hanno gli stessi parametri di training; cambia il solo export dei box di oggetto nel train. Prima di inferire con i checkpoint ho classificato visivamente tutti i **55 `OpenSpace` di validation**: **10 varchi visibili su 6 planimetrie, 29 confini funzionali e 16 incerti**. Le [decisioni di riferimento](../results/modular/openspace-visible-validation-v1/visible-reference.tsv) sono una singola lettura delle sole annotazioni, non una seconda revisione umana. Entrambi i checkpoint sono valutati sulle stesse 18 immagini, con le stesse predizioni stanza, senza OCR, con la regola delle finestre attiva e con soglia di confidenza **0,25** e abbinamento per classe e IoU ≥ 0,50. Gli archi della baseline su tutte le classi riproducono esattamente i conteggi della precedente validation con la regola delle finestre.

Nel confronto principale, un `OpenSpace` predetto conta come proposta di varco. Se è abbinato a un confine funzionale, conta come falso positivo; se è abbinato a un incerto, sia il box sia i relativi archi sono ignorati. Un box senza abbinamento conta come falso positivo secondo il riferimento disponibile. Un arco è corretto solo se sia il varco sia la stanza sono abbinati e la coppia è annotata. Nessun box predetto si è abbinato a un confine o a un incerto alla soglia operativa, con nessuno dei due checkpoint.

| Output | Modello | Veri / predetti | Annotati | Precisione | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Box dei varchi visibili | Baseline | 5/18 | 10 | 27,78% | 50,00% | 35,71% |
| Box dei varchi visibili | Train filtrato | **6/11** | 10 | **54,55%** | **60,00%** | **57,14%** |
| Archi verso varchi visibili | Baseline | 6/22 | 20 | 27,27% | 30,00% | 28,57% |
| Archi verso varchi visibili | Train filtrato | **6/14** | 20 | **42,86%** | 30,00% | **35,29%** |

Il filtrato riduce i falsi positivi da **13 a 5 box** e da **16 a 8 archi**, ma **non aggiunge archi corretti in totale**. Dei falsi archi sui varchi visibili, quelli con apertura non abbinabile passano da 14 a 4; quelli con apertura abbinata ma stanza errata o non abbinabile passano da 2 a 4. In `6000-0031` recupera due archi per il [varco 79, tile 04.04](../results/modular/openspace-visible-validation-v1/sheet-04.png), ma in `5000_0030` perde i due archi del [varco 17, tile 02.13](../results/modular/openspace-visible-validation-v1/sheet-02.png). In `5000_0020` recupera il box del varco 26 (tile 02.11 nella stessa tavola), senza generare nessuno dei due archi annotati.

Sul riferimento originale, senza distinzione dei sottotipi, F1 `connected_to` passa dal **46,70% al 48,00%**: i veri positivi crescono da 184 a 186, entrambi sulle porte. F1 `contains` passa dal **45,71% al 48,25%**. I [risultati per nodo, arco e planimetria](../results/modular/openspace-visible-validation-v1/metrics.json) conservano sia la valutazione sui varchi sia quella sul riferimento originale.

**Decisione:** il checkpoint filtrato è un candidato più preciso su questa validation, non ancora un sostituto della baseline: il campione contiene solo 10 varchi visibili, il recall degli archi è invariato e questa validation è già stata usata per selezionare i checkpoint. Prima di adottarlo, va verificato su nuove planimetrie con riferimento distinto per sottotipo. Per recuperare connettività, il prossimo controllo è sui casi in cui il varco è rilevato ma le stanze non vengono abbinate o scelte. Il test non è stato eseguito per questo confronto.

```bash
.venv/bin/python -m experiments.openspace_visible_validation \
  --out results/modular/openspace-visible-validation-rerun
YOLO_OFFLINE=true .venv/bin/python -m experiments.openspace_visible_validation \
  --reference results/modular/openspace-visible-validation-v1/visible-reference.tsv \
  --out results/modular/openspace-visible-validation-rerun --device 0
```

### Controfattuale: varchi fissi, stanze annotate al posto delle predizioni

Sulle stesse **18 planimetrie di validation**, ho ricostruito il grafo del checkpoint filtrato sostituendo solo i box e le classi delle stanze predette con quelli annotati. Le predizioni degli oggetti (box, classi e punteggi), la soglia 0,25 e le regole del grafo sono rimaste identiche. Il confronto precedente è riprodotto esattamente: in entrambe le condizioni si abbinano **6 dei 10 varchi visibili**, che corrispondono a **12 dei 20 archi annotati**.

| Stanze usate | Archi corretti | Falsi positivi | Falsi negativi | Precisione | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Predette | 6 | 8 | 14 | 42,86% | 30,00% | 35,29% |
| Annotate | 12 | 4 | 8 | 75,00% | 60,00% | 66,67% |

Con le stanze annotate si recuperano **tutti e sei gli archi persi a varco già localizzato**, senza perdere nessuno dei sei già corretti. Cinque mancavano di una stanza abbinabile per classe e IoU ≥ 0,50; nel sesto la stanza era abbinabile ma la sua parete non era candidata. Nessun arco perso dipendeva dalla scelta di un'altra stanza al posto di un candidato corretto. I quattro falsi positivi residui hanno un'apertura non abbinabile; gli otto falsi negativi residui riguardano i quattro varchi che il detector non localizza a questa soglia.

- In `5000_0020`, il varco 26 è rilevato ma non trova pareti candidate con le stanze predette. I due archi verso `Kitchen` e `HallWay` compaiono con le stanze annotate.
- In `6000-0031`, per il varco 82 la `Kitchen` predetta è abbinata (IoU ≈ 0,87), ma il suo box si ferma troppo in alto: la sovrapposizione lungo la parete è circa il 19%, sotto il minimo del 25%. L'altra stanza, `Room`, non è abbinabile. Con i box annotati si recuperano entrambi gli archi.
- Nella stessa planimetria, per il varco 80 la `DiningRoom` non è abbinabile perché viene classificata `Kitchen` nonostante IoU ≈ 0,84: è un caso di classificazione, distinto dai box mancanti o mal localizzati.

**Decisione:** dare priorità al rilevamento e alla classificazione delle stanze, distinguendo gli errori di classe da quelli di localizzazione. Non allargare le tolleranze dei varchi sulla base di un solo caso geometrico: con stanze corrette le regole attuali recuperano tutti gli archi dei varchi già localizzati in questo campione. Il risultato è diagnostico, non una prestazione ottenibile in inferenza né una stima su dati nuovi. Nessun cambio a GraphML, checkpoint o pipeline di produzione; il test non è stato eseguito.

I [risultati per arco con candidati e decisioni](../results/modular/openspace-visible-room-audit-v1/metrics.json) si riproducono in una directory nuova:

```bash
YOLO_OFFLINE=true .venv/bin/python -m experiments.openspace_visible_validation \
  --reference results/modular/openspace-visible-validation-v1/visible-reference.tsv \
  --room-audit --out results/modular/openspace-visible-room-audit-rerun --device 0
```

### Verifica secondaria: varchi visibili sul test esistente

Non sono disponibili planimetrie annotate fuori dalle 120 dello split corrente. Ho quindi usato le **18 planimetrie del test esistente**, già valutate nel benchmark generale: sono diverse da quelle della validation, ma non costituiscono un test indipendente mai consultato. Prima di eseguire i checkpoint ho riesaminato solo le annotazioni, senza predizioni, e fissato il [riferimento del test](../results/modular/openspace-visible-test-secondary-v1/visible-reference.tsv): **58 `OpenSpace`, di cui 8 varchi visibili su 5 planimetrie, 26 confini funzionali e 24 incerti**. È una singola lettura visiva AI, non una revisione umana. Per esempio, nella [tavola 01](../results/modular/openspace-visible-test-secondary-v1/sheet-01.png), 01.08 interrompe una parete e 01.14 è un'apertura quotata; 01.09 segue il fronte degli arredi. Nella [tavola 04](../results/modular/openspace-visible-test-secondary-v1/sheet-04.png), 04.06 resta incerto perché l'annotazione cade sul simbolo di una porta a battente.

Checkpoint, soglia 0,25, abbinamento per classe e IoU ≥ 0,50, regole del grafo e trattamento degli incerti sono gli stessi della validation. Per il controfattuale ho sostituito solo box e classi delle stanze, mantenendo identiche le predizioni degli oggetti del checkpoint filtrato.

| Output | Configurazione | Veri / predetti | Annotati | Falsi positivi | Precisione | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Box dei varchi visibili | Baseline | 1/15 | 8 | 14 | 6,67% | 12,50% | 8,70% |
| Box dei varchi visibili | Train filtrato | 1/14 | 8 | 13 | 7,14% | 12,50% | 9,09% |
| Archi verso varchi visibili | Baseline | 1/24 | 16 | 23 | 4,17% | 6,25% | 5,00% |
| Archi verso varchi visibili | Train filtrato | 1/16 | 16 | 15 | 6,25% | 6,25% | 6,25% |
| Archi verso varchi visibili | Train filtrato, stanze annotate | 1/22 | 16 | 21 | 4,55% | 6,25% | 5,26% |

Il filtrato riduce ancora i falsi archi (**23 → 15**) ma non aggiunge veri positivi. Il vantaggio di precisione sui box è molto minore rispetto alla validation, e i due checkpoint trovano **lo stesso unico varco**. Sul riferimento originale, che include tutti i sottotipi, F1 `connected_to` passa dal 43,89% al 44,05% e F1 `contains` scende dal 42,27% al 40,72%.

**Il principale limite su questo campione è il rilevamento dei varchi:** a soglia fissa, i sette varchi non localizzati spiegano **14 dei 15 archi mancanti** del filtrato. Il controfattuale non recupera il quindicesimo. Per il [varco 41 di `2000-0006`, tile 01.08](../results/modular/openspace-visible-test-secondary-v1/sheet-01.png), il collegamento a `Kitchen` è corretto. Con stanze predette nessun box raggiunge IoU 0,50 con `HallWay`; con stanze annotate `HallWay` diventa candidato, ma la regola sceglie `Bathroom` sullo stesso lato (punteggio 0,829 contro 0,813). Questo mostra che in quel caso correggere le stanze non basta, ma un unico varco localizzato non permette di stimare quanto spesso la regola scelga il candidato sbagliato.

**Decisione:** non sostituire la baseline e non tarare le regole su questo test. Senza nuove planimetrie, dare priorità alla revisione dei positivi `OpenSpace` nel **train**: distinguere varchi visibili, confini funzionali e casi incerti, e cercare eventuali varchi visibili non annotati. Poi misurare il rilevamento prima di intervenire sulla scelta delle stanze. Nessun riaddestramento, cambio ai GraphML o alla pipeline di produzione.

Il [JSON della verifica secondaria](../results/modular/openspace-visible-test-secondary-v1/metrics.json) include risultati per planimetria e diagnosi per arco. L'opzione `--split test` richiede un riferimento di quello split; senza opzione l'audit resta sulla validation, il cui JSON è stato riprodotto esattamente. Per ripetere la verifica senza sovrascrivere i risultati:

```bash
YOLO_OFFLINE=true .venv/bin/python -m experiments.openspace_visible_validation \
  --split test --room-audit \
  --reference results/modular/openspace-visible-test-secondary-v1/visible-reference.tsv \
  --out results/modular/openspace-visible-test-secondary-rerun --device 0
```

## Run ModPipe del 31 dicembre: durata del training e valutazione del grafo

I due YOLO11s hanno completato 100 epoche ciascuno sullo split 84/18/18. Sul test, la configurazione senza OCR e senza regola delle finestre riproduce esattamente i conteggi della baseline storica. I checkpoint e le curve della run sono in [output/modpipe/modpipe-20261231-130305](../output/modpipe/modpipe-20261231-130305/); il [log](../logs/modpipe-20261231-130305.log) registra entrambi i training e la valutazione.

| Detector | Picco mAP50 (epoca) | mAP50 epoca 100 | Picco mAP50–95 (epoca) | mAP50–95 epoca 100 |
| --- | ---: | ---: | ---: | ---: |
| Stanze | 72,75% (65) | 64,74% | 61,29% (62) | 55,22% |
| Oggetti | 60,71% (87) | 59,95% | 49,36% (86) | 49,03% |

Le stanze raggiungono il picco prima e poi oscillano su valori più bassi, pur con una loss di training in discesa. Per gli oggetti la mAP50 media resta praticamente ferma dal blocco 81–90 al blocco 91–100 (60,22% → 60,17%). **Non c'è evidenza per allungare entrambi i training oltre 100 epoche.** Il criterio di selezione conta: su validation, senza OCR e senza regola delle finestre, il grafo con entrambi i `best.pt` ha F1 46,70% / 30,99% (`connected_to` / `contains`), mentre usando il solo `last.pt` delle stanze si ottiene 48,71% / 34,67%. Il miglior checkpoint per il detector non è necessariamente il migliore per il grafo; questo confronto puntuale non basta per adottare `last.pt` né dimostra che servano più epoche.

Con i due `best.pt` fissi ho misurato quattro configurazioni sullo stesso test, senza ritoccare soglie o regole:

| Configurazione | F1 `connected_to` | F1 `contains` |
| --- | ---: | ---: |
| Run originale | 43,89% (149/394 archi annotati recuperati) | 31,73% (99/391) |
| OCR B | **47,13%** (160/394) | 33,01% (103/391) |
| Regola bordo finestre | 43,89% (149/394) | 42,27% (153/391) |
| OCR B + regola bordo finestre | **47,13%** (160/394) | **43,92%** (159/391) |

- **Stanze:** a confidenza ≥ 0,25 sul test, AP50 senza distinguere il tipo è 83,50% ma mAP50 per classe è 54,88%; `HallWay` è al 41,06%. L'OCR porta la mAP50 stanza al 62,53% e recupera 11 archi di porta senza aggiungere archi. Il dizionario OCR è informato dal test: l'incremento non è una stima indipendente.
- **Finestre:** con la configurazione combinata, gli archi corretti passano da 2 a 58 su 122, su 108 assegnazioni (contro 8 della run originale). Il miglioramento viene dall'assegnazione al bordo, non da altro training.
- **`OpenSpace`:** sul riferimento originale, che include anche i confini funzionali, solo 2 archi su 116 sono corretti; per **112** manca un box `OpenSpace` abbinabile. Aggiungere OCR o la regola per le finestre non cambia questo conteggio.

La priorità è usare le due opzioni con i checkpoint già addestrati e migliorare le annotazioni `OpenSpace`. Per un nuovo training, sceglierei il checkpoint sulla validation anche in base alla metrica del grafo, senza usare il test per la selezione. Il [JSON dell'analisi](../output/modpipe/modpipe-20261231-130305/analysis/metrics.json) conserva i risultati per planimetria, il confronto `best`/`last` e le diagnosi delle aperture. Nessun peso è stato riaddestrato o sostituito.

## Prossime priorità

1. **Passaggi aperti:** verificare completezza e coerenza dei positivi nel train e misurare separatamente il recall dei varchi visibili. Valutare separatamente la ricostruzione dei confini funzionali.
2. **Verifica finale:** quando saranno disponibili nuove planimetrie, congelare geometria e OCR e verificare su un insieme mai ispezionato. Usare intanto due YOLO come baseline modulare: il lieve vantaggio del modello unico su `contains` nella baseline non compensa il calo su `connected_to` per un grafo orientato alla connettività.

## Riproduzione e artefatti

Per addestrare entrambi i detector dalle annotazioni originali e valutare il
grafo sul test con una sola esecuzione, usare
[`python -m methods.modpipe`](../methods/modpipe/README.md). Il benchmark
storico qui sotto resta disponibile per i confronti tra metodi già addestrati.

Dalla radice del progetto, usare nuove directory di output:

```bash
.venv/bin/python -m methods.modular --device 0 --ocr-b \
  --out results/modular/esempio data/all-images/2000-0014.png

.venv/bin/python -m experiments.modular_graph_eval --device 0 \
  --out results/modular/by-verification-rerun
```

Omettere `--ocr-b` per disattivare Tesseract. Il benchmark salva [taratura](../results/modular/by-verification-v1/calibration.json), [metriche di validation](../results/modular/by-verification-v1/validation-metrics.json) e [metriche per test, variante e planimetria](../results/modular/by-verification-v1/metrics.json). Per ciascuna variante finale, la [directory test](../results/modular/by-verification-v1/test/) contiene GraphML, overlay e audit.
