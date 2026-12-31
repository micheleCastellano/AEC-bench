# YOLO11s per gli oggetti: planimetria intera o ritagli di stanza?

**Risultato:** la planimetria intera è la baseline più solida per costruire il grafo: ottiene **73,39%** di AP50 senza classe contro **62,65%** dei ritagli e produce meno box senza abbinamento. I ritagli trovano più oggetti piccoli (**91/144 contro 78/144**) e hanno una mAP50 leggermente più alta (**58,40% contro 54,90%**), ma il vantaggio si riduce molto se si esclude una classe con una sola istanza.

## Protocollo

L'[esperimento](../experiments/yolo_items.py) confronta due YOLO11s inizializzati dallo stesso checkpoint preaddestrato. Entrambi usano i GraphML correnti e lo stesso [split `by-verification`](../output/yolo-rooms/by-verification/20261228-100044-403/data/splits.json): **84 planimetrie di train, 18 di validation e 18 di test**. I ritagli ereditano lo split della planimetria. Il vocabolario comprende tutti i 45 tipi di `item`, incluse porte, finestre, passaggi e `UnknownItem`; 41 tipi hanno almeno un esempio nel train e 36 sono presenti nel test.

- **Planimetria intera:** una sola immagine per planimetria, con letterbox bianco a 1024 px.
- **Ritagli:** un'immagine per stanza annotata, con un margine fisso per lato pari al 3,125% del lato lungo della planimetria (32 px sulla scala 1024), scelto dalla geometria di train e validation senza training aggiuntivi. Nei dati dei ritagli si annota un oggetto se almeno metà del suo box ricade nel ritaglio, tagliando il box al bordo. Per il confronto le predizioni sono riportate nelle coordinate originali e unite con NMS per classe a IoU 0,70.

Il [log](../logs/aec-yolo-items-20261230-114024-601.log) conferma che entrambe le run hanno completato 100 epoche al primo tentativo. Il training è durato circa **4 minuti** sulla planimetria intera e **37 minuti** sui ritagli (84 contro 1.099 input di train per epoca). Non è quindi un confronto a parità di budget. Il test usa i due `best.pt` selezionati su validation. Non si usano OCR, stanze predette o archi.

## Risultati sul test

Le AP sono calcolate a IoU ≥ 0,50, con interpolazione a 101 punti, sulle stesse annotazioni. L'AP50 senza classe ignora il tipo; la mAP50 fa la media delle AP50 dei tipi annotati nel sottoinsieme, senza pesare per frequenza. L'inferenza usa una soglia di confidenza di 0,001 e accetta al massimo 300 predizioni per planimetria.

| Sottoinsieme test | Istanze | AP50 senza classe, intera | AP50 senza classe, ritagli | mAP50, intera | mAP50, ritagli |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tutti gli oggetti | 602 | **73,39%** | 62,65% | 54,90% | **58,40%** |
| Interamente visibili in almeno un ritaglio | 581 | **72,99%** | 62,95% | 54,66% | **58,93%** |

Il margine rende interamente visibili **581/602 oggetti (96,51%)**. Tra i 21 rimanenti ci sono 10 porte e 6 scale. Il divario di localizzazione si mantiene anche quando si ignorano le annotazioni non interamente visibili: non basta quindi spiegare il risultato con gli oggetti esclusi dai ritagli.

### Abbinamenti a soglia fissa

Ricalcolo dalle [predizioni salvate](../output/yolo-items/by-verification/20261230-114024-601/test/predictions.json): a confidenza ≥ 0,25, le predizioni vengono abbinate in ordine decrescente di confidenza al box annotato libero con IoU maggiore, purché ≥ 0,50. La classe viene controllata solo dopo l'abbinamento. Questi conteggi non sono AP e le confidenze dei due modelli non sono necessariamente calibrate allo stesso modo.

| Metrica | Planimetria intera | Ritagli |
| --- | ---: | ---: |
| Predizioni sopra soglia | 557 | 818 |
| Oggetti abbinati | 413/602 | **439/602** |
| Di cui con tipo corretto | 366 | **397** |
| Predizioni senza abbinamento | **144** | 379 |
| Oggetti piccoli abbinati (lato minore < 16 px a scala 1024) | 78/144 (54,17%) | **91/144 (63,19%)** |

I ritagli recuperano 26 oggetti in più e producono 235 predizioni senza abbinamento in più. Sui 380 oggetti abbinati da entrambi, il tipo è corretto in 349 casi sulla planimetria intera e in 359 con i ritagli. La mAP più alta non implica quindi che i ritagli producano un insieme di box più pulito.

### Classi che spiegano la differenza

| Classe | Istanze test | AP50, intera | AP50, ritagli |
| --- | ---: | ---: | ---: |
| `Doors` | 153 | **89,72%** | 74,12% |
| `Window` | 122 | 75,25% | 74,71% |
| `OpenSpace` | 58 | 2,97% | **9,20%** |
| `Stairs` | 15 | **61,96%** | 45,42% |
| `Bathtub` | 10 | **98,35%** | 71,84% |
| `Washer` | 6 | 12,80% | **41,96%** |
| `Desk` | 5 | 27,39% | **60,40%** |
| `Bidet` | 1 | 0,00% | 100,00% |

Le porte sono il problema principale per il grafo: entrambi i modelli assegnano il tipo corretto a **131 porte** alla soglia operativa, ma i box predetti come `Doors` senza abbinamento passano da **19 a 128**. I passaggi senza porta (`OpenSpace`) restano deboli per entrambi, malgrado il miglioramento dei ritagli. L'AP50 di tutte le classi e il relativo supporto sono nel [JSON delle metriche](../output/yolo-items/by-verification/20261230-114024-601/test/metrics.json).

Il vantaggio di mAP50 dei ritagli è **+3,50 punti percentuali**. Come controllo di sensibilità, senza `Bidet` rimangono **+0,74 punti** (56,47% contro 57,22%, planimetria intera e ritagli). Sulle 24 classi con almeno cinque istanze, i valori sono **55,01%** e **54,78%**. Questi controlli non sostituiscono la mAP50 principale, ma mostrano quanto contano le classi rare.

## Due esempi verificati

### `3000-0004.png`: stessi oggetti riconosciuti, più duplicati

Nell'[overlay di `3000-0004.png`](../output/yolo-items/by-verification/20261230-114024-601/test/overlays/3000-0004.png), entrambi riconoscono con il tipo corretto tutti i **19 oggetti** annotati. La planimetria intera non lascia box senza abbinamento, mentre i ritagli ne lasciano **9**. Per esempio, sulla vasca compaiono due `Bathtub` con confidenza **0,949** e **0,926**: il primo copre bene l'annotazione (IoU **0,950**), il secondo copre solo parte della stessa vasca. La IoU **tra i due box predetti è 0,632**, sotto la soglia NMS di 0,70, perciò entrambi sopravvivono.

### `6000-0009.png`: i ritagli recuperano una scrivania e un passaggio

Nell'[overlay di `6000-0009.png`](../output/yolo-items/by-verification/20261230-114024-601/test/overlays/6000-0009.png), la planimetria intera abbina **20/40 oggetti**, i ritagli **27/40**. Nei ritagli la scrivania dello studio è riconosciuta come `Desk` (confidenza **0,637**, IoU **0,922**) e il passaggio orizzontale tra soggiorno e corridoio come `OpenSpace` (confidenza **0,589**, IoU **0,649**). Nessuno dei due ha un abbinamento sulla planimetria intera a soglia 0,25. Il recupero ha un costo: i box senza abbinamento su questa planimetria passano da **2 a 19**.

## Raccomandazione

Per la pipeline modulare partire dalla **planimetria intera** come baseline per gli oggetti e le aperture. Conservare i ritagli come variante per gli oggetti piccoli, ma prima provare **sulla validation**, senza riaddestrare né cambiare margine, una deduplicazione che tenga conto dei riquadri parziali ai bordi dei ritagli. Il controllo è verificare se diminuiscono i box extra, in particolare `Doors`, senza perdere recall sugli oggetti piccoli. Solo dopo conviene provare con stanze predette: questo esperimento usa stanze annotate e non misura la propagazione degli errori del rilevatore di ambienti.

**Artefatti:** [checkpoint planimetria intera](../output/yolo-items/by-verification/20261230-114024-601/train-full-attempt-1/weights/best.pt), [checkpoint ritagli](../output/yolo-items/by-verification/20261230-114024-601/train-crops-attempt-1/weights/best.pt), [metriche](../output/yolo-items/by-verification/20261230-114024-601/test/metrics.json), [overlay completi](../output/yolo-items/by-verification/20261230-114024-601/test/overlays/), [istruzioni di riproduzione](../experiments/README.md#esperimento-yolo11s-oggetti-su-planimetrie-e-ritagli).
