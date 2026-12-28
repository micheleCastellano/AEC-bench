# YOLO11s: analisi del rilevamento degli ambienti

Run `20261228-100044-403`, split `by-verification`, seed 42. Il modello è YOLO11s preaddestrato, addestrato per 100 epoche su immagini intere con letterbox a 1024 px (batch 2, mosaic disattivato). Il checkpoint `best.pt` è selezionato sulla validazione. Il test contiene 18 planimetrie e 198 ambienti annotati. L'esperimento valuta solo riquadri e tipi di ambiente, non OCR, oggetti o relazioni.

## Risultati sul test

Tutte le AP qui sotto sono espresse in percentuale e calcolate a IoU 0,50, con confidenza minima 0,001. `room_AP` accorpa tutte le classi e valuta la localizzazione senza considerare il tipo; `room_mAP` dà lo stesso peso a ogni classe presente nel sottoinsieme.

| Sottoinsieme | Planimetrie | Ambienti | `room_AP` | `room_mAP` |
| --- | ---: | ---: | ---: | ---: |
| Completo | 18 | 198 | 87,26 | 60,30 |
| Verificato | 7 | 80 | 92,28 | 77,69 |
| Non verificato | 11 | 118 | 83,45 | 50,84 |

La localizzazione complessiva è buona a IoU 0,50, ma l'assegnazione del tipo è meno affidabile. I due aggregati pesano le classi in modo diverso: i 26,96 punti di divario non misurano da soli il tasso di errore di classificazione. La diagnosi sui singoli riquadri qui sotto mostra dove si perde il tipo anche quando la posizione è corretta.

### Occorrenze e metriche per classe

Le occorrenze sono **ambienti annotati**, non planimetrie. Sul test completo, **Localizzazione** è la quota di ambienti annotati abbinati a una predizione, a prescindere dal tipo; **Classificazione** è la quota dei soli ambienti abbinati a cui è stato assegnato il tipo corretto. Entrambe usano IoU ≥ 0,50 e confidenza ≥ 0,25, con l'abbinamento descritto nella sezione successiva. L'**AP50** per classe, invece, valuta congiuntamente posizione e tipo lungo la curva precisione–richiamo, senza fissare la soglia operativa a 0,25.

| Classe | Occ. train | Occ. val | Occ. test (verif. / non verif.) | Localizzazione | Classificazione | AP50 test | AP50 verif. | AP50 non verif. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bedroom | 185 | 39 | 35 (16 / 19) | 35/35 (100,0%) | 29/35 (82,9%) | 92,49 | 96,68 | 88,67 |
| Bathroom | 153 | 33 | 26 (9 / 17) | 26/26 (100,0%) | 21/26 (80,8%) | 89,98 | 97,72 | 89,39 |
| Storage | 165 | 20 | 31 (16 / 15) | 31/31 (100,0%) | 27/31 (87,1%) | 78,10 | 90,37 | 65,07 |
| Kitchen | 79 | 17 | 16 (5 / 11) | 12/16 (75,0%) | 10/12 (83,3%) | 72,67 | 84,50 | 64,49 |
| Outdoor | 122 | 20 | 22 (8 / 14) | 17/22 (77,3%) | 15/17 (88,2%) | 72,36 | 85,06 | 65,66 |
| LivingRoom | 82 | 18 | 15 (5 / 10) | 15/15 (100,0%) | 11/15 (73,3%) | 67,06 | 80,20 | 66,85 |
| DiningRoom | 48 | 9 | 6 (4 / 2) | 5/6 (83,3%) | 5/5 (100,0%) | 54,04 | 69,94 | 40,00 |
| Garage | 27 | 3 | 4 (3 / 1) | 4/4 (100,0%) | 2/4 (50,0%) | 50,50 | 66,34 | 0,00 |
| HallWay | 134 | 28 | 28 (11 / 17) | 20/28 (71,4%) | 16/20 (80,0%) | 49,03 | 72,39 | 36,87 |
| Room | 97 | 11 | 14 (3 / 11) | 13/14 (92,9%) | 4/13 (30,8%) | 37,06 | 33,66 | 42,20 |
| OpenToBelow | 7 | 1 | 1 (0 / 1) | 1/1 (100,0%) | 0/1 (0,0%) | 0,00 | — | 0,00 |

Il 100,0% in classificazione per `DiningRoom` riguarda solo i cinque ambienti abbinati: il sesto non è stato localizzato. Il trattino indica che nel sottoinsieme non ci sono occorrenze della classe.

**Verificati e non verificati.** Il gruppo non verificato perde 8,83 punti in localizzazione e 26,85 in mAP. Limitando entrambi ai dieci tipi in comune, la mAP non verificata sale a 55,92, ma resta a 21,77 punti dal verificato. Il divario quindi non dipende solo dall'assenza di `OpenToBelow` nel verificato. Con 7 e 11 planimetrie e senza un confronto sugli stessi disegni riannotati, non si può separare l'effetto delle annotazioni da quello della composizione o della difficoltà delle planimetrie.

## Dove sbaglia il modello

Ho rieseguito l'inferenza sul test con lo stesso checkpoint e NMS (IoU 0,70). Per la diagnosi ho abbinato le predizioni con confidenza ≥ 0,25, in ordine decrescente di confidenza, al riquadro annotato ancora libero con IoU più alta (almeno 0,50), indipendentemente dalla classe. Su 198 ambienti: **140** abbinati con classe corretta, **39** abbinati con classe errata e **19** senza abbinamento. Restano **71** predizioni senza abbinamento, tra cui possono esserci duplicati. Questi sono conteggi diagnostici a soglia fissa, non i conteggi usati per calcolare l'AP per classe.

1. **`Room` è spesso localizzata, ma prende un'altra etichetta.** Su 14 istanze, 4 sono abbinate correttamente, 9 con classe errata e 1 non è abbinata. Le confusioni più frequenti sono con `Storage` (3), `LivingRoom` (3) e `HallWay` (2). La confusione con `Storage` avviene anche al contrario (3). In [2000-0006](../output/yolo-rooms/by-verification/20261228-100044-403/test/overlays/2000-0006.png) una `Room` è prevista come `Storage` con IoU 0,98 e confidenza 0,95: il riquadro è preciso, ma il tipo è sbagliato anche ad alta confidenza.
2. **`HallWay` ha problemi sia di copertura sia di classificazione.** Su 28 corridoi, 16 sono abbinati con classe corretta, 4 con classe errata e 8 non sono abbinati: è la classe con più mancati abbinamenti in valore assoluto (8 su 19). Abbassando la soglia diagnostica a 0,001, ne restano 3 non abbinati. La confidenza contribuisce quindi al problema, ma abbassare indiscriminatamente la soglia aggiunge molte predizioni senza abbinamento.
3. **Le zone funzionali possono confondersi anche con un riquadro plausibile.** Tre `LivingRoom` sono abbinate a predizioni `DiningRoom`; in [5000_0008](../output/yolo-rooms/by-verification/20261228-100044-403/test/overlays/5000_0008.png) l'IoU è 0,83. Le [regole di annotazione](regole-annotazione.txt) separano le zone aperte in base all'uso, anche quando manca una parete: arredi e contesto sono indizi da verificare in questi casi, non una causa dimostrata da questo test.
4. **Le classi rare non sono valutate con sufficiente copertura.** `OpenToBelow` ha solo 7 esempi di training e un caso di test, in [5000_0016](../output/yolo-rooms/by-verification/20261228-100044-403/test/overlays/5000_0016.png). Il modello produce due riquadri ben sovrapposti, ma li etichetta `Garage` (IoU 0,82, confidenza 0,65) e `LivingRoom` (IoU 0,83, confidenza 0,60). È un errore di tipo in quel caso, non evidenza di un'incapacità generale di localizzare la classe. Anche lo zero di `Garage` nel non verificato riguarda un solo esempio: in [5000_0019](../output/yolo-rooms/by-verification/20261228-100044-403/test/overlays/5000_0019.png) è abbinato a `Room` con IoU 0,97.

In validazione, Ultralytics riporta picchi di mAP50 pari a 72,75 all'epoca 65 e mAP50–95 pari a 61,29 all'epoca 62; all'epoca 100 i valori sono 64,74 e 55,22. L'ultima epoca non è la migliore, ma una singola curva non basta a dimostrare overfitting. Queste metriche di validazione provengono dal trainer, non dal valutatore AEC-bench usato per il test.

## Priorità per il prossimo esperimento

1. **Verificare prima le etichette difficili.** Rivedere con criteri uniformi `Room` contro `Storage`, `LivingRoom` e `HallWay`, oltre alle zone soggiorno/pranzo. Riannotare un campione non verificato e rivalutare le stesse predizioni prima e dopo, per misurare quanto cambia il risultato al variare delle sole annotazioni.
2. **Aumentare il supporto delle classi rare.** Raccogliere altre planimetrie con `OpenToBelow` e `Garage`, con stili grafici diversi, e riservare più esempi verificati alla valutazione. Riportare sempre i conteggi per classe accanto all'AP.
3. **Misurare separatamente copertura e tipo.** Per `HallWay`, scegliere la soglia operativa sulla validazione e misurare il compromesso fra mancati rilevamenti e predizioni in eccesso. Per le confusioni di tipo, confrontare sulla stessa suddivisione il baseline con una variante che sfrutti meglio contesto e arredi, prima di attribuire il problema alla risoluzione o al numero di epoche.

## Fonti

- Test: [metriche JSON](../output/yolo-rooms/by-verification/20261228-100044-403/test/metrics.json) e [overlay](../output/yolo-rooms/by-verification/20261228-100044-403/test/overlays/).
- Dataset: [manifest degli split](../output/yolo-rooms/by-verification/20261228-100044-403/data/splits.json) e [annotazioni YOLO](../output/yolo-rooms/by-verification/20261228-100044-403/data/labels/), usate per contare le istanze.
- Training: [configurazione](../output/yolo-rooms/by-verification/20261228-100044-403/train/args.yaml) e [metriche per epoca](../output/yolo-rooms/by-verification/20261228-100044-403/train/results.csv).
