# YOLO11s + OCR: classificazione degli ambienti

**Risultato:** sul test, la regola **B**, scelta sulla validation, porta la mAP50 dal **60,30%** di YOLO senza OCR al **66,76%**; la regola originale **A** raggiunge il **61,57%**. Alla soglia operativa B corregge **15 classificazioni su 179 ambienti abbinati**, senza regressioni osservate, contro le 3 correzioni di A. Il risultato è esplorativo: il dizionario è stato costruito leggendo proprio queste planimetrie, e il caso del garage era già stato ispezionato.

## Protocollo

Ho usato il checkpoint `best.pt` della run `20261228-100044-403`, split `by-verification`, senza riaddestramento. In ogni esecuzione YOLO elabora una volta sola ciascuna immagine. Sul test (18 immagini, 198 ambienti annotati) A e B riproducono lo stesso baseline e le stesse letture OCR. Le varianti condividono riquadri, ordine e confidenze YOLO; l'OCR modifica soltanto le classi, senza una seconda NMS.

Tesseract 5.5.1 (`tesserocr` 2.9.1, modelli `tessdata_fast` 4.1.0 `eng+fra+fin`) legge le immagini originali in locale, in modalità testo sparso (PSM 11), con rotazioni 0°, 90°, 180° e 270°. Una scritta intera riconosciuta dal [dizionario in codice](../experiments/yolo_rooms_ocr_dictionary.py), con confidenza OCR almeno 75/100, può cambiare il tipo di un solo ambiente. In assenza di una corrispondenza utilizzabile o con tipi OCR in conflitto, resta la classe YOLO.

## Selezione della regola sulla validation

Sulle 18 planimetrie di validation (199 ambienti annotati), le tre regole
usano le stesse predizioni YOLO e letture OCR. Un candidato deve contenere
il centro della scritta; l'intersezione con il riquadro OCR è il primo
criterio di ordinamento.

- **A — area minore (regola originale):** a parità di intersezione, preferisce il box più piccolo.
- **B — confidenza YOLO:** a parità di intersezione, preferisce il box con
  confidenza YOLO maggiore, poi l'area minore. Non introduce soglie.
- **C — solo candidati visibili:** applica A dopo aver escluso
  dall'associazione i box con confidenza YOLO < 0,25. Le predizioni escluse
  restano nelle metriche con la classe originale.

| Variante | Classi corrette su 173 abbinamenti | Correzioni | Regressioni | mAP50 |
| --- | ---: | ---: | ---: | ---: |
| YOLO senza OCR | 132 | — | — | 62,47% |
| A | 135 | 3 | 0 | 64,97% |
| **B** | **145** | **14** | **1** | **67,76%** |
| C | 144 | 13 | 1 | 67,35% |

Correzioni e regressioni sono rispetto a YOLO senza OCR, sugli stessi
abbinamenti indipendenti dalla classe a confidenza ≥ 0,25 e IoU ≥ 0,50.
La mAP50 usa tutte le predizioni a partire da confidenza 0,001. L'AP50
senza classe è 87,36% per tutte le varianti.

Rispetto ad A, B assegna a un box visibile 40 scritte prima assegnate a
box sotto soglia. C ne sposta 43 e ne lascia 6 senza assegnazione. B e C
condividono una regressione in [6000-0031](../output/yolo-rooms/by-verification/20261228-100044-403/val-ocr-association/regression-overlays/B/6000-0031.png):
`Closet` nomina l'armadio, non la camera, ma cambia in `Storage` il box
corretto `Bedroom`. L'AP50 di `Garage` è invariata (100%, tre istanze).
**B è la regola scelta per il test**: ottiene la mAP50 più alta senza un
filtro aggiuntivo. Il vantaggio su C è di una sola correzione.

Artefatti validation: [metriche](../output/yolo-rooms/by-verification/20261228-100044-403/val-ocr-association/metrics.json),
[audit](../output/yolo-rooms/by-verification/20261228-100044-403/val-ocr-association/audit.json)
e [comando di riproduzione](../experiments/README.md#confronto-delle-regole-di-associazione-sulla-validation).

## Risultati del test originale (regola A)

L'AP50 senza classe misura la localizzazione a IoU 0,50, aggregando tutti i tipi; la mAP50 è la media delle AP50 per classe presenti. Il baseline ricalcolato riproduce esattamente il [test YOLO originale](../output/yolo-rooms/by-verification/20261228-100044-403/test/metrics.json). L'AP50 senza classe resta identica in tutti i gruppi, come previsto.

| Sottoinsieme | Planimetrie | AP50 senza classe, entrambe | mAP50 YOLO | mAP50 YOLO + OCR | Δ mAP50 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Completo | 18 | 87,26% | 60,30% | 61,57% | +1,27 |
| Verificato | 7 | 92,28% | 77,69% | 79,63% | +1,94 |
| Non verificato | 11 | 83,45% | 50,84% | 51,95% | +1,11 |

La tabella seguente usa gli stessi abbinamenti indipendenti dalla classe per le due varianti: confidenza YOLO ≥ 0,25, IoU ≥ 0,50, un solo abbinamento per riquadro annotato. **Localizzati** indica la frazione degli ambienti annotati abbinati a una predizione. **Classificazione** indica il tipo corretto fra i soli ambienti localizzati. L'AP50, invece, usa le predizioni a partire da confidenza YOLO 0,001 e considera anche gli errori e i duplicati senza abbinamento.

| Classe | Occ. train | Occ. test | Localizzati | Classificazione YOLO → +OCR | Δ class. (pp) | AP50 YOLO → +OCR | Δ AP50 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bedroom | 185 | 35 | 35/35 | 29/35 → 31/35 | +5,71 | 92,49% → 92,00% | −0,49 |
| Garage | 27 | 4 | 4/4 | 2/4 → 2/4 | 0,00 | 50,50% → 50,50% | 0,00 |
| Kitchen | 79 | 16 | 12/16 | 10/12 → 10/12 | 0,00 | 72,67% → 75,55% | +2,88 |
| Outdoor | 122 | 22 | 17/22 | 15/17 → 15/17 | 0,00 | 72,36% → 75,05% | +2,69 |
| Room | 97 | 14 | 13/14 | 4/13 → 4/13 | 0,00 | 37,06% → 39,51% | +2,44 |
| Storage | 165 | 31 | 31/31 | 27/31 → 27/31 | 0,00 | 78,10% → 78,10% | 0,00 |
| Bathroom | 153 | 26 | 26/26 | 21/26 → 22/26 | +3,85 | 89,98% → 93,95% | +3,98 |
| LivingRoom | 82 | 15 | 15/15 | 11/15 → 11/15 | 0,00 | 67,06% → 67,80% | +0,74 |
| HallWay | 134 | 28 | 20/28 | 16/20 → 16/20 | 0,00 | 49,03% → 50,51% | +1,48 |
| DiningRoom | 48 | 6 | 5/6 | 5/5 → 5/5 | 0,00 | 54,04% → 54,28% | +0,24 |
| OpenToBelow | 7 | 1 | 1/1 | 0/1 → 0/1 | 0,00 | 0,00% → 0,00% | 0,00 |
| **Totale** | **1099** | **198** | **179/198** | **140/179 → 143/179** | **+1,68** | — | — |

### Copertura, correzioni e regressioni di A

- L'OCR ha fornito almeno una scritta utilizzabile per **92/2050 predizioni (4,49%)**, su **15/18 planimetrie**. Tra gli ambienti abbinati alla soglia operativa, la copertura è **40/179 (22,35%)**.
- I cambi di classe sono **32** sull'insieme completo delle predizioni. Solo **3** riguardano ambienti abbinati alla soglia operativa: **3 correzioni, 0 regressioni, 0 cambi da una classe errata a un'altra classe errata**. I 29 cambi rimanenti riguardano predizioni sotto soglia o prive di abbinamento a quella soglia.
- L'accuratezza di classificazione tra gli ambienti abbinati passa dal **78,21% al 79,89%**. L'aumento si concentra in tre planimetrie; nelle altre 15 il numero di tipi corretti tra gli ambienti abbinati non cambia.

| Planimetria | Scritta OCR | Tipo YOLO → YOLO + OCR | IoU |
| --- | --- | --- | ---: |
| [3000-0002](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/3000-0002.png) | `MAIN BEDROOM` | `Outdoor` → `Bedroom` | 0,99 |
| [3000-0004](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/3000-0004.png) | `BEDROOM` | `Outdoor` → `Bedroom` | 0,97 |
| [5000_0019](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/5000_0019.png) | `PESUH`, letta ruotando l'immagine di 180° | `HallWay` → `Bathroom` | 0,92 |

Non ci sono esempi di regressione tra i 179 abbinamenti alla soglia operativa. C'è però una **regressione di AP50 per `Bedroom` (−0,49 pp)** nonostante le due correzioni a quella soglia: la metrica usa tutte le predizioni e il loro ordine di confidenza, non soltanto i casi abbinati sopra 0,25. Le due misure non sono intercambiabili.

In [4000-0001](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/4000-0001.png), sei relabeling non cambiano la classificazione dei 14 ambienti abbinati. In [5000_0016](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/5000_0016.png) Tesseract non ha restituito l'alias obliquo `AUKI ALAKERTAAN`: il riquadro abbinato a `OpenToBelow` resta `Garage`. Per `Room` e `HallWay`, due delle classi più difficili nel baseline, l'accuratezza a soglia fissa resta invariata con A.

## Risultati del test con la regola B

Ho eseguito B sulle 18 immagini dello stesso split di test senza cambiare
dizionario, soglie o checkpoint. La mAP50 aumenta in entrambi i
sottoinsiemi. L'AP50 senza classe è invariata: i box non cambiano.

| Sottoinsieme | Planimetrie | AP50 senza classe | mAP50 YOLO | mAP50 A | mAP50 B | Δ B vs A (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Completo | 18 | 87,26% | 60,30% | 61,57% | **66,76%** | **+5,19** |
| Verificato | 7 | 92,28% | 77,69% | 79,63% | 85,00% | +5,37 |
| Non verificato | 11 | 83,45% | 50,84% | 51,95% | 55,38% | +3,44 |

Sugli stessi 179 abbinamenti a confidenza ≥ 0,25 e IoU ≥ 0,50, i tipi
corretti sono **140 senza OCR, 143 con A e 155 con B** (78,21%, 79,89%
e 86,59%). B conserva le tre correzioni di A e ne aggiunge 12: 3
`Bedroom`, 3 `LivingRoom` e una ciascuna per `Garage`, `Kitchen`,
`Outdoor`, `Room`, `Storage` e `Bathroom`. Non si osservano regressioni
né cambi da una classe sbagliata a un'altra sui box abbinati.

**Le scritte raggiungono più spesso i box abbinati.** La copertura OCR
su quei box raddoppia da **40/179 a 80/179**, pur con meno cambi di classe
in totale (**19 contro 32**). Come sulla validation, preferire la
confidenza a parità di intersezione è più utile che favorire un box
piccolo a prescindere dalla sua confidenza.

**Il garage di [2000-0014](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo_ocr/overlays/2000-0014.png)
viene corretto.** La lettura `GARAGE` (94,81/100) non cambia. A correggeva
il box 102, sotto la soglia di visualizzazione (confidenza 0,00167;
IoU 0,490). B preferisce il box 0 (confidenza 0,936; IoU 0,974), che
passa da `Bedroom` a `Garage`. Sul test `Garage` passa da 2/4 a 3/4
classi corrette e da 50,50% a 75,25% di AP50, su sole quattro istanze.

**Il miglioramento non è uniforme.** `LivingRoom` passa da 11/15 con A
a 14/15 con B e l'AP50 sale dal 67,80% all'83,65%. Per `Kitchen` B
corregge un box abbinato in più, ma l'AP50 scende dal 75,55% di A
al 73,40%: l'AP50 usa anche predizioni sotto la soglia operativa e
dipende dal loro ordine di confidenza. `OpenToBelow` resta a 0/1.

Artefatti test B: [metriche](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/metrics.json),
[audit](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/audit.json),
[overlay YOLO + OCR](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr-b/yolo_ocr/overlays/).

## Limiti e prossimo controllo

Il metodo non recupera gli ambienti che YOLO non rileva, non interpreta
le scritte composte e non è progettato per raddrizzare testi obliqui.
Lo spareggio di B aiuta a scegliere il box, ma non distingue una scritta
che nomina l'ambiente da una che descrive solo una sua parte, come mostra
la regressione `Closet` sulla validation. L'assenza di regressioni nel
test corrente non esclude questo errore. Per verificare la
generalizzazione, occorre congelare dizionario, regola e soglie prima
di valutare un insieme mai ispezionato.

## Riproduzione e artefatti

Seguire il [setup OCR](../experiments/README.md#esperimento-yolo--ocr) e usare un nuovo percorso di output:

```bash
run=output/yolo-rooms/by-verification/20261228-100044-403
OMP_THREAD_LIMIT=1 .venv/bin/python -m experiments.yolo_rooms_ocr \
  --dataset "$run/data" --weights "$run/train/weights/best.pt" \
  --images data/all-images --out "$run/test-ocr-b-rerun" --device 0 --association B
```

Per riprodurre la regola originale usare `--association A` (predefinita)
e un'altra directory. Risultati del test A:
[metriche](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/metrics.json),
[audit](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/audit.json),
[overlay YOLO](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo/overlays/)
e [overlay YOLO + OCR](../output/yolo-rooms/by-verification/20261228-100044-403/test-ocr/yolo_ocr/overlays/).
