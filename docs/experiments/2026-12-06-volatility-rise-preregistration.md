# Preregistrazione: "la volatilità sale rispetto all'ultima settimana?" — 6 dicembre 2026

Nota editoriale del 18 dicembre 2026: le sezioni 1-9 descrivono il protocollo
iniziale, definito prima di osservare i risultati sul nuovo obiettivo. Le sezioni
10-12 documentano la revisione, il congelamento e l'analisi. I riferimenti
operativi sono stati abbreviati; criteri, date e risultati restano invariati.

## 1. Perché un nuovo target

Nel replay esteso del 6 dicembre (`2026-12-06-extended-data.md`) "volatilità alta" era
definita rispetto alla mediana storica: ~50% dei casi nel training, 26% (pannello) e 16% (BTC)
nel 2025–2026. Lo spostamento di prevalenza ha dominato il risultato. Il nuovo target confronta
ogni asset con sé stesso una settimana prima, quindi non dipende dal regime.

## 2. Evidenza usata per il disegno (solo dati di sviluppo)

Calcolata il 6 dicembre 2026 **solo su righe con target chiuso prima del 3 febbraio 2025**
(primo cutoff del replay), un lunedì a settimana, 12 asset: 4.090 righe, 387 settimane.
Nessuna riga delle settimane di test è stata usata.

- Prevalenza di "sale": 0,44–0,51 in ogni anno 2017–2024. Il target è bilanciato e stabile.
- Regola ingenua di ritorno alla media (definita al §4): balanced accuracy **0,659**,
  accuracy 0,658. **Il 60% è quindi raggiungibile anche senza modello**: la domanda vera è
  se il modello batte questa regola.
- Correlazione media delle etichette fra asset nella stessa settimana: 0,389, cioè circa
  **2,3 asset effettivi** per settimana su 12. Con 52 settimane l'IC 95% della balanced
  accuracy è largo circa ±0,09; con 90 settimane circa ±0,07.

## 3. Target

Per l'asset `a` e il giorno di cutoff `d` (rendimenti close-close giornalieri `r`):

- `RV_passata = Σ r²` sui 7 rendimenti che terminano in `d` (inclusi);
- `RV_futura = Σ r²` sui 7 rendimenti da `d+1` a `d+7`, tutti osservati;
- `y = 1` se `RV_futura > RV_passata`, altrimenti `0`. Se manca anche un solo rendimento,
  la riga non ha etichetta.

## 4. Metodi (fissati ora)

Dati: cache `data/cache/extended` e stessi 12 asset USDT di `extended_data.py`, scaricati con
lo stesso client. Nessuna interpolazione; i giorni con meno di 20 ore usano `r²` come nel
replay esteso.

- **Primario — `modello`:** regressione logistica sulle 14 caratteristiche `har_intraday` di
  `extended_volatility.py`, pannello dei 12 asset. Righe ammesse: `d + 7 ≤ cutoff`. `C` nella
  griglia originale (`modeling.LOGISTIC_C_GRID`), scelto per Brier sulla validazione degli
  ultimi 180 giorni ammessi (a parità il più regolarizzato), poi refit su tutte le righe
  ammesse. Classe prevista: probabilità ≥ 0,5.
- **Baseline — `ritorno_alla_media`:** prevede "sale" se `RV_passata < 7 · media(r²)` sui 28
  rendimenti che terminano in `d`. Nessun parametro stimato.
- **Descrittivi:** sempre "sale"; logistica con `har_intraday_haar`; gradient boosting con le
  stesse impostazioni del replay esteso. Non entrano nelle decisioni.

## 5. Ipotesi e criteri

Metrica: balanced accuracy (BA) con soglia 0,5. IC 95% con bootstrap circolare a blocchi di
4 settimane, che ricampiona settimane intere (tutti gli asset insieme), 5.000 repliche, seed
`20261029`.

- **H1 — obiettivo 60%:** BA del `modello` ≥ 0,60 **e** limite inferiore dell'IC > 0,50.
- **H2 — valore aggiunto:** ΔBA appaiato (`modello` − `ritorno_alla_media`) con IC
  interamente > 0. **Questo è il criterio principale**, perché il §2 mostra che H1 da sola
  si può ottenere con una regola banale.
- Riportati sempre, senza decisioni: accuracy, recall, specificità, AUC, Brier del modello,
  risultati per asset e per BTC da solo, numero di asset per settimana.

Esiti possibili: "modello utile" (H1 e H2), "60% raggiunto ma non meglio della regola"
(solo H1), "obiettivo non raggiunto" (nessuna).

## 6. Analisi A — retrospettiva sulle 90 settimane note

Cutoff: i 90 lunedì del replay (`feature_time` da 2025-02-03 a 2026-10-19). Eseguita **una
volta**, dopo il congelamento del codice (§8).

Limite dichiarato: queste settimane sono già state usate per l'altro target e il nuovo target
è stato scelto guardando lo spostamento di prevalenza osservato lì. È un'evidenza
**preliminare**, non confermativa.

## 7. Analisi B — prospettica (confermativa)

- Cutoff: 52 lunedì consecutivi, da **2026-10-26** a **2027-10-18**. L'ultimo target si chiude
  il 2027-10-25.
- Nessuno ha ancora osservato le previsioni o le etichette di queste settimane per questo
  target, anche se i dati delle prime settimane esistono già su Binance.
- Le candele si scaricano con lo stesso client, estendendo `END_DATE`; nient'altro cambia.
- Il modello viene riaddestrato a ogni cutoff con la regola del §4, come nel replay.
- **Rapporto intermedio** a 26 settimane: solo descrittivo. Non si ferma lo studio e non si
  cambia nulla.
- **Decisione finale** a 52 settimane, con i criteri del §5.
- Asset senza dati in una settimana: esclusi per quella settimana e conteggiati. Se a una
  settimana restano meno di 10 asset, la settimana viene comunque tenuta e il dato
  dichiarato.

## 8. Congelamento del codice

Il protocollo richiede di verificare target, baseline e causalità, quindi di
registrare la versione e l'hash SHA-256 di `crypto_signal_lab/volatility_rise.py`
prima dell'Analisi A.

Ogni modifica successiva al modulo rende l'analisi una deviazione, da dichiarare con il suo
motivo. Nelle settimane di test non si cambiano soglia, caratteristiche, griglie,
asset o finestra di validazione.

## 9. Cosa non si farà

- Scegliere a posteriori il migliore fra modelli descrittivi.
- Ottimizzare la soglia 0,5 sulle settimane di test.
- Aggiungere asset o feature dopo aver visto i risultati.
- Unire A e B per ottenere un IC più stretto.

## 10. Revisione del 7 dicembre 2026 — prima di qualsiasi esecuzione

Motivo: lo scopo dichiarato del progetto è verificare se **le trasformate aggiungono
informazione** che migliora un modello predittivo. Il §5 aveva come domanda principale il
modello contro la regola banale; ora l'ipotesi principale è l'incremento delle trasformate.
Nessuna previsione e nessuna etichetta delle settimane di test era stata calcolata. Questa
sezione sostituisce i §4–§5 dove sono in conflitto; i §1–§3 e §6–§9 restano validi.

**Trasformate** (modulo `crypto_signal_lab/volatility_rise.py`). Sono calcolate sulle ultime
256 ore di rendimenti consecutivi fino alla chiusura del giorno `d`, cioè dove la struttura
multiscala ha contenuto. Sui rendimenti giornalieri, nei replay precedenti, non aveva aggiunto
nulla. Tutte sono invarianti di scala, quindi confrontabili fra asset e fra regimi.

- `haar` (14): energie Haar non decimate già definite in `extended_volatility.py`.
- `fourier` (28): quote spettrali di |r| a 32/64/128/256 ore. La funzione è la stessa del
  progetto, `_fourier_activity_scale`.
- `wst` (34): WST principale del progetto (`J=5`, `Q=(2,1)`, `T=32`) sulla finestra divisa
  per la propria deviazione standard (correzione 1 del 6 dicembre).

**Gruppi:** `har` (14 caratteristiche HAR intraday), `har_trasformate` (14 + 76),
`har_haar`, `har_fourier`, `har_wst`. Tutti i gruppi usano **le stesse righe** di training,
validazione e test, cioè quelle con tutte le caratteristiche presenti. L'unica differenza fra
i gruppi sono le colonne.

**Previsioni.** Il modello viene riaddestrato ogni lunedì di cutoff, con le regole del §4. Poi
prevede ogni giorno da `cutoff` a `cutoff + 6`, con le caratteristiche disponibili quel
giorno. Ogni giorno di test ha target che si chiude dopo il cutoff, quindi non è mai in
training. Analisi A: giorni dal 2025-02-03 al 2026-10-19 con target osservato. Sono circa
610 giorni per 12 asset, perché l'ultima settimana ha solo il lunedì.

**Ipotesi principale — H_T (le trasformate aggiungono informazione).** Si confronta
`har_trasformate` contro `har`, entrambe con logistica, con il ΔBrier appaiato (candidato −
riferimento) sulle previsioni dei 12 asset. Il Brier è un punteggio proprio e misura anche
l'informazione che non cambia la classe prevista. **Confermata** se valgono entrambe le
condizioni:

- l'IC 95% bootstrap è interamente sotto 0;
- ΔBrier < 0 in almeno 2 dei 3 blocchi da 30 settimane.

Se l'IC è interamente sopra 0, l'esito è "le trasformate peggiorano"; altrimenti è "contributo
non dimostrato". Si riporta anche il ΔBA.

**Secondarie:**

- Le tre famiglie prese una alla volta (`har_haar`, `har_fourier`, `har_wst` contro `har`),
  con IC al 98,33% (Bonferroni su 3).
- Lo stesso confronto con il gradient boosting (`har_trasformate` contro `har`).
- H1 e H2 del §5 per `har_trasformate` e per `har`.

Le secondarie servono a capire quale trasformata contribuisce, non a ripescare un esito
positivo se H_T fallisce.

**Analisi B:** stesso modulo e stessa decisione su H_T. Cambiano solo i cutoff (52 lunedì dal
2026-10-26) e la data finale dei dati.

## 11. Congelamento — 7 dicembre 2026

Versione del codice `89a4aff` congelata prima dell'Analisi A.
SHA-256 di `crypto_signal_lab/volatility_rise.py`:
`2f1072f9c272bd6aae5db360a66efdb6b59b7982a8b49800590a7781899b54ba`. Controllo preliminare condotto soltanto su due settimane di sviluppo
(cutoff 2024-06-03 e 2024-06-10), nessuna settimana di test.

## 12. Risultati dell'Analisi A — 7 dicembre 2026

Comando: `python -m crypto_signal_lab.volatility_rise --analysis A --output-dir
output/volatility-rise-A-2026-12-07` (codice del commit `89a4aff`). 90 riaddestramenti,
624 giorni × 12 asset = 7.488 previsioni per metodo, stesse righe per tutti. "Sale" nel 48,4%
dei casi.

| Metodo (12 asset) | Accuracy | BA | IC 95% BA | AUC | Brier |
|---|---:|---:|---:|---:|---:|
| ritorno alla media (regola) | 0,666 | 0,670 | [0,643; 0,699] | — | — |
| HAR, logistica | 0,691 | 0,693 | [0,664; 0,721] | 0,777 | 0,1938 |
| **HAR + trasformate, logistica** | 0,694 | **0,696** | [0,666; 0,725] | 0,775 | 0,1946 |
| HAR + Haar | 0,693 | 0,694 | [0,665; 0,724] | 0,774 | 0,1943 |
| HAR + Fourier | 0,689 | 0,691 | [0,662; 0,719] | 0,776 | 0,1943 |
| HAR + WST normalizzata | 0,696 | 0,697 | [0,666; 0,727] | 0,776 | 0,1944 |
| HAR, boosting | 0,685 | 0,687 | [0,660; 0,714] | 0,774 | 0,1964 |
| HAR + trasformate, boosting | 0,682 | 0,685 | [0,651; 0,719] | 0,771 | 0,1980 |

| Confronto (12 asset) | ΔBrier | IC | Blocchi | ΔBA | IC ΔBA |
|---|---:|---:|---:|---:|---:|
| **H_T: HAR+trasformate − HAR** | +0,0008 | [−0,0046; 0,0064] | 1/3 | +0,003 | [−0,009; 0,016] |
| Haar − HAR (IC 98,3%) | +0,0005 | [−0,0028; 0,0043] | 1/3 | +0,002 | [−0,007; 0,010] |
| Fourier − HAR (IC 98,3%) | +0,0006 | [−0,0035; 0,0049] | 1/3 | −0,002 | [−0,015; 0,011] |
| WST − HAR (IC 98,3%) | +0,0006 | [−0,0058; 0,0075] | 1/3 | +0,005 | [−0,009; 0,019] |
| boosting: trasformate − HAR | +0,0016 | [−0,0048; 0,0082] | 2/3 | −0,002 | [−0,019; 0,014] |
| H2: HAR+trasformate − regola | — | — | — | +0,025 | [−0,003; 0,053] |

Solo BTC (624 previsioni, descrittivo): H_T ΔBrier −0,0048, IC [−0,0135; 0,0037], 2/3 blocchi,
AUC 0,795 contro 0,785. La direzione è favorevole, ma non è significativa.

**Verdetti prestabiliti.**

- **H_T: `contributo_non_dimostrato`.** Sul pannello le trasformate non migliorano il Brier
  (+0,0008), e nessuna famiglia presa da sola lo migliora.
- **H1: raggiunta**, e in modo robusto. BA 0,696 con limite inferiore 0,666, sopra 0,60 (anche
  il solo HAR fa 0,693).
- **H2: non dimostrata.** Rispetto alla regola del ritorno alla media il guadagno è di +2,5
  punti, ma l'IC tocca lo zero.

**Lettura.**

- Il nuovo target supera il 60% già con un modello semplice.
- Gran parte del risultato viene dal ritorno alla media della volatilità, che già la regola
  da sola cattura (0,670).
- Le trasformate intraday sono una rappresentazione ricca, ma su questo compito non
  aggiungono informazione oltre alla varianza realizzata a 1/5/22 giorni.
- Su BTC il segnale va nella direzione giusta, ma è piccolo e non distinguibile dal rumore.
- L'evidenza confermativa resta l'Analisi B prospettica (52 settimane dal 2026-10-26).
