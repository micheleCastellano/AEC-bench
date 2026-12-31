# ModPipe: baseline a ground truth invariata

**Conclusione.** Per ricostruire la connettività delle planimetrie AEC-bench senza modificare le annotazioni, la configurazione di riferimento è **due YOLO11s separati su planimetria intera, OCR B e assegnazione delle finestre al bordo**. Sul test `by-verification` ottiene **47,13% di F1 su `connected_to`** e **43,92% su `contains`**. È la scelta meglio supportata dai confronti eseguiti: i due detector separati hanno ottenuto la migliore connettività nel confronto a parità di regole, e la regola per le finestre migliora `contains` senza alterare `connected_to`. La rimozione selettiva di 65 confini funzionali dal solo training riduce i falsi archi dei varchi visibili, ma sul test non recupera alcun varco o arco corretto in più.

## 1. Configurazione e protocollo

| Componente | Configurazione della baseline |
| --- | --- |
| Input | Planimetria intera, letterbox bianco a 1024 px. I risultati sono riportati nelle coordinate originali. |
| Rilevamento | Un YOLO11s per le **11 classi stanza** e uno per le **45 classi oggetto**, incluse porte, `OpenSpace` e finestre. Entrambi usano le annotazioni originali, 100 epoche e il checkpoint migliore sulla validation secondo la metrica del detector. Il grafo conserva i box con confidenza ≥ 0,25. |
| OCR B | Tesseract legge le scritte; una classe riconosciuta in modo univoco e sopra la soglia OCR può correggere il tipo di una stanza già rilevata. A parità di sovrapposizione con la scritta, B preferisce il box YOLO più sicuro. Non crea un box, non lo sposta e non cambia la topologia. |
| `connected_to` | Collega porte e `OpenSpace` a box stanza con bordi compatibili: almeno 25% di sovrapposizione lungo il bordo e tolleranza di 12 px a scala 1024, oltre alla semi-estensione normale del box dell'apertura. Può collegare una porta a un solo lato; per un `OpenSpace` servono due stanze opposte, altrimenti il nodo resta scollegato. Non ci sono archi diretti stanza–stanza. |
| `contains` | Un oggetto va alla stanza che copre la quota maggiore del suo box, con un minimo del 50%. Per una finestra non assegnata, si cerca un bordo compatibile con tolleranza di 8 px oltre la semi-estensione del box; se i due migliori candidati distano al massimo 0,05 nel punteggio, non si crea l'arco. |

**Assunzione OCR.** Il dizionario delle denominazioni degli ambienti è considerato noto e completo per il dominio studiato. Per costruirlo sono state consultate anche le planimetrie di test. Non si valuta quindi la capacità di generalizzare a un lessico mai visto; si valuta il contributo dell'OCR quando il lessico è disponibile.

Lo split è **84 train / 18 validation / 18 test**, con il medesimo [manifest](../output/modpipe/modpipe-20261231-130305/data/rooms/splits.json) per i due detector. I confronti principali usano gli stessi [GraphML originali](../data/graphml/). Un arco viene contato come corretto solo se entrambi gli estremi sono abbinati uno a uno per stessa classe e IoU ≥ 0,50 e la relazione coincide. Un'apertura tra due stanze conta quindi come due archi. Il confronto con Relationformer usa lo stesso criterio sugli archi, non la sua `edge_mAP` nativa.

## 2. Risultati sul test

| Relazione | Corretti / predetti | Annotati | Precisione | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `connected_to` | 160/285 | 394 | 56,14% | 40,61% | **47,13%** |
| `contains` | 159/333 | 391 | 47,75% | 40,66% | **43,92%** |

Sui box che entrano effettivamente nel grafo, l'AP50 senza distinzione di classe è **83,50% per le stanze** e **63,76% per gli oggetti**. La mAP50 per classe è rispettivamente **62,53% con OCR B** e **46,08%**. Sono metriche a confidenza ≥ 0,25, da non confondere con le AP dei singoli esperimenti di detection, che includono predizioni da 0,001. I conteggi per immagine e per classe sono nel [JSON della run ModPipe](../output/modpipe/modpipe-20261231-130305/analysis/metrics.json).

## 3. Ablazioni senza modificare le annotazioni

### OCR e bordo finestre: stessi checkpoint sullo stesso test

| Configurazione | F1 `connected_to` | F1 `contains` |
| --- | ---: | ---: |
| Due YOLO, senza OCR, sola copertura | 43,89% | 31,73% |
| + OCR B | **47,13%** | 33,01% |
| + bordo finestre, senza OCR | 43,89% | 42,27% |
| **+ OCR B e bordo finestre** | **47,13%** | **43,92%** |

- **OCR:** la mAP50 delle stanze sui box usati dal grafo passa da 54,88% a 62,53%; a topologia invariata risultano corretti **11 archi di porta in più**. La regola B è stata scelta sulla validation: risolve correttamente 145 dei 173 abbinamenti stanza, contro 135 con lo spareggio per area (A) e 143 con A limitata ai candidati sopra soglia (C). [Esperimento OCR](report-yolo-rooms-ocr.md).
- **Finestre:** la regola è stata tarata sulla validation e interviene solo quando la copertura non basta. Senza OCR, gli archi finestra corretti sul test passano da **2 a 56 su 122**; con entrambe le opzioni arrivano a **58 su 122**. Le finestre restano oggetti con relazione `contains`, non nuove aperture `connected_to`.

### Due detector contro YOLO unico e Relationformer

Nel [confronto allineato](report-pipeline-modulare-grafi.md#confronto-di-grafi-sul-test), **senza** la regola aggiuntiva delle finestre:

| Metodo | F1 `connected_to` | F1 `contains` |
| --- | ---: | ---: |
| Due YOLO + OCR B | **47,13%** | 33,01% |
| YOLO unico + OCR B | 46,48% | **33,22%** |
| Relationformer | 15,83% | 25,17% |

Il modello unico migliora la mAP50 degli oggetti nell'[esperimento di rilevamento](report-yolo-joint-vs-separate.md) (54,90% → 57,20%), ma abbina meno stanze (179 → 168 su 198, ignorando la classe) e meno porte (133 → 128 su 153, con la classe corretta). Nei grafi, il piccolo vantaggio su `contains` senza la regola delle finestre non compensa la perdita su `connected_to` se la priorità è la connettività. Il modello unico **non** è stato valutato con la stessa regola aggiuntiva: il 43,92% ottenuto da ModPipe non dimostra che un modello unico con quella regola non possa migliorare.

### Immagini intere, soglia ed epoche

- **Planimetria intera contro ritagli.** Anche usando [ritagli da stanze annotate](report-yolo-items-full-vs-crops.md), questi alzano la mAP50 oggetti dal 54,90% al 58,40% e recuperano più oggetti piccoli (91/144 contro 78/144), ma riducono l'AP50 senza classe dal 73,39% al 62,65% e aumentano da 144 a 379 i box senza abbinamento a confidenza ≥ 0,25. Per il grafo si preferisce l'immagine intera; questo confronto misura i box, non gli archi.
- **Soglia di `OpenSpace`.** In validation, abbassarla a 0,15 aggiunge **4 archi corretti e 28 falsi**: la F1 di `connected_to` scende da 46,70% a 45,85%. Si mantiene **0,25**. [Prova di soglia](../results/modular/aperture-audit-validation-probe-v1/metrics.json).
- **Durata del training.** La mAP50–95 in validation ha il picco a **62 epoche per le stanze** (61,29%) e **86 per gli oggetti** (49,36%); a 100 epoche vale 55,22% e 49,03%. Non c'è evidenza per prolungare il training. D'altra parte, sostituire solo il checkpoint delle stanze con `last.pt` alza la F1 `connected_to` in validation da 46,70% a 48,71% senza OCR né bordo finestre. È un motivo per includere le metriche del grafo nella futura selezione dei checkpoint, non per scegliere `last.pt` sulla base del test.

## 4. Ablazione separata: rimozione selettiva di `OpenSpace` dal training

La classe `OpenSpace` annota sia varchi fisicamente disegnati sia divisioni funzionali senza un simbolo riconoscibile. Per isolare l'effetto di queste ultime, sono stati riesaminati **122 box** tra due classi diverse del gruppo `LivingRoom`, `Kitchen`, `DiningRoom`. Sono state rimosse dalla sola copia YOLO di training **65 annotazioni giudicate confini funzionali da due letture AI, la seconda alla cieca**: 24 `DiningRoom`–`LivingRoom`, 23 `DiningRoom`–`Kitchen`, 18 `Kitchen`–`LivingRoom`. Gli `OpenSpace` complessivi nel training scendono **da 294 a 229**; le rimozioni interessano 47 planimetrie. Varchi, casi incerti e `HallWay`–`HallWay` restano intatti. Non si accorpano le stanze e non si rimuovono i collegamenti dai GraphML. Immagini ed etichette di validation e test sono identiche. [Registro delle esclusioni](../results/modular/openspace-filtered-train-v1/exclusions.tsv).

È stato riaddestrato **solo il detector oggetti**, mantenendo split, inizializzazione e impostazioni. Nella validation nativa di Ultralytics, sul riferimento misto originale, la mAP50 oggetti sale **60,5% → 62,2%**, l'AP50 `OpenSpace` **5,94% → 7,46%**, ma il recall riportato per `OpenSpace` scende **5,45% → 3,64%**. [Log del training filtrato](../logs/aec-openspace-filtered-20261230-203714.log).

Per misurare i **soli varchi visibili**, una lettura delle annotazioni prima dell'inferenza ha distinto varchi, confini e incerti (ignorati nel punteggio). In entrambi i confronti si sono mantenuti fissi il detector stanze, la soglia 0,25 e la regola finestra; **OCR disattivato** in entrambe le varianti.

| Riferimento | Misura | Training originale | Training filtrato |
| --- | --- | ---: | ---: |
| [Validation: 10 varchi, 20 archi](../results/modular/openspace-visible-validation-v1/metrics.json) | Varchi corretti / falsi | 5 / 13 | **6 / 5** |
| Validation | Archi corretti / falsi | 6 / 16 | **6 / 8** |
| [Test secondario: 8 varchi, 16 archi](../results/modular/openspace-visible-test-secondary-v1/metrics.json) | Varchi corretti / falsi | 1 / 14 | **1 / 13** |
| Test secondario | Archi corretti / falsi | 1 / 23 | **1 / 15** |

Sul riferimento **originale** (tutti gli archi), con il filtrato in validation la F1 passa da **46,70% a 48,00%** per `connected_to` e da **45,71% a 48,25%** per `contains`. Sul test passa rispettivamente da **43,89% a 44,05%** e da **42,27% a 40,72%**. La variante filtrata è più selettiva, ma non trova più varchi sul test né migliora `contains` su quello split: resta un'ablazione utile, non il sostituto della baseline con annotazioni originali. Il campione di varchi visibili è piccolo e il test era già stato utilizzato nel benchmark generale.

## 5. Punti critici e decisione

1. **`OpenSpace` è il limite maggiore per i passaggi aperti.** Sul riferimento originale, la baseline completa recupera **2 archi su 116**; per **112** manca un box `OpenSpace` abbinabile. A soglia fissa non basta cambiare il collegamento geometrico: manca il nodo da collegare. Il risultato è compatibile con l'eterogeneità della classe, ma non dimostra che sia l'unica causa.
2. **Per le porte contano anche le stanze.** Con OCR B e bordo finestre si recuperano **158 archi porta su 278**. L'OCR corregge il tipo quando il box esiste, ma non recupera corridoi assenti o mal localizzati. Nel [caso `2000-0006`, varco 41](../results/modular/openspace-visible-test-secondary-v1/sheet-01.png), il modello collega correttamente la cucina ma non il corridoio. Nel controfattuale del detector filtrato, anche fornendo le stanze annotate, la regola preferisce di poco il bagno al corridoio. In validation, invece, lo stesso controfattuale recupera **tutti e sei** gli archi mancanti dei varchi già localizzati: errori di rilevamento e assegnazione vanno distinti.
3. **Restano limiti nella geometria e nella copertura.** Anche con OCR e finestre, **190 dei 394** `connected_to` e **182 dei 391** `contains` non hanno entrambi gli estremi abbinabili. Tra quelli con estremi abbinabili restano **44** e **50** archi mancanti, rispettivamente. Le regole sui box migliorano l'assegnazione ma non ricostruiscono i contorni reali delle stanze.

**Scelta operativa:** mantenere due YOLO11s su immagini intere con il training originale, OCR B e bordo finestre. È la configurazione da usare come riferimento se la ground truth deve restare invariata. L'ablazione sui confini funzionali giustifica ulteriori verifiche, non la cancellazione delle relazioni né una generalizzazione a tutte le coppie di ambienti.

## Riproduzione

Dalla radice di AEC-bench, con i [prerequisiti ModPipe e Tesseract](../methods/modpipe/README.md):

```bash
OMP_THREAD_LIMIT=1 .venv/bin/python -m methods.modpipe --device 0 \
  --ocr-b --window-wall --out output/modpipe/baseline-originale
```

Il comando allena i due detector e poi esporta metriche, GraphML, overlay e audit sul test. Il [report tecnico delle singole prove](report-pipeline-modulare-grafi.md) conserva i dettagli della taratura, degli audit e della riproduzione delle ablazioni.
