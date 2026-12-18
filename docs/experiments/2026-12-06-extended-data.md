# Più candele per il training: pannello multi-asset e intraday — 6 dicembre 2026

## Protocollo (scritto prima del replay)

**Domanda.** Aumentando i dati di training (12 asset invece di uno, candele orarie invece
delle sole giornaliere), la previsione settimanale "volatilità alta/bassa" supera il 60% di
balanced accuracy sulle stesse 90 settimane del replay del 29 ottobre?

**Perché balanced accuracy e non accuracy.** Nelle 90 settimane solo 14 sono "alte"
(15,6%): dire sempre "bassa" dà già l'84,4% di accuracy. Il modello tradizionale del replay
ha accuracy 86,7% ma balanced accuracy 57,1% (recall alta 14,3%, specificità 100%, AUC
0,649, Brier 0,123). L'accuracy viene riportata ma non è il criterio.

**Dati** (`crypto_signal_lab/extended_data.py`, client Binance pubblico già esistente, cache
con SHA-256, nessuna interpolazione). BTC, ETH, BNB, LTC, XRP, ADA, TRX, ETC, XLM, LINK, DOGE,
SOL contro USDT; candele `1d` e `1h` dal 1 agosto 2017 (o dal listing) al 26 ottobre 2026.

**Caratteristiche** (`crypto_signal_lab/extended_volatility.py`), tutte causali al cutoff:

- `har_intraday` (14): varianza realizzata da rendimenti orari a 1/5/22 giorni e rapporti,
  Parkinson 1/5/22, quota di semivarianza negativa a 5 giorni, rapporto volumi 5/22,
  log-rendimenti 1/5/22, varianza close-close a 7 giorni. Giorni con meno di 20 ore usano
  il rendimento close-close al quadrato (dichiarato).
- `har_intraday_haar` (28): le precedenti più 14 energie Haar non decimate (scale 2–128 ore)
  degli ultimi 256 rendimenti orari e del loro valore assoluto, normalizzate per la varianza
  della finestra (scala-invarianti).

**Target ed etichette.** Identici al replay: volatilità realizzata dei 7 rendimenti
close-close successivi; per BTC la soglia è quella esatta del replay (verificato: target
uguali entro 1e-16, etichette 90/90). Per gli altri asset la stessa regola (mediana del
training interno, 85%, purge 7) sulla storia propria dell'asset. Direzione: rendimento a
7 giorni > 0.

**Addestramento per settimana.** Righe ammesse: `giorno + 7 ≤ cutoff`, tutti gli asset
insieme. Validazione: ultimi 180 giorni ammessi; training interno: righe con target chiuso
prima della validazione. Logistica: `C` nella griglia originale, scelto per Brier di
validazione (a parità il più regolarizzato). Gradient boosting (`HistGradientBoosting`,
lr 0,05, 15 foglie, min 100 campioni, L2 1): numero di iterazioni (≤ 300) scelto per Brier di
validazione, poi refit su tutte le righe ammesse. Seed `20261206`. Previsione al cutoff
per ogni asset con caratteristiche complete.

**Criteri decisi ora.**

- **Primario:** `har_intraday_haar` + logistica, volatilità, pannello 12 asset (90 settimane ×
  asset). Obiettivo raggiunto se balanced accuracy ≥ 0,60 **e** limite inferiore dell'IC 95%
  (bootstrap circolare, blocchi di 4 settimane) > 0,50. "Robusto sopra il 60%" se il limite
  inferiore è > 0,60.
- **BTC da solo** (90 previsioni) con lo stesso criterio, confrontato con 0,571.
- **Incremento Haar:** delta appaiato `har_intraday_haar − har_intraday` di balanced accuracy
  e Brier, IC bootstrap; utile solo se l'IC del Brier è interamente sotto zero.
- Le altre combinazioni (boosting, solo HAR) sono descrittive: prendere il migliore dei
  quattro a posteriori sarebbe ottimistico.
- **Direzione:** riportata con gli stessi strumenti; attesa onesta vicino a 0,50.

**Limiti dichiarati.** Le 90 settimane non sono un holdout nuovo (note dal 29 ottobre). Gli
altri 11 asset sono invece valutati per la prima volta. Le settimane condividono gli shock
di mercato fra asset, quindi le 1.080 previsioni non sono indipendenti: per questo il
bootstrap ricampiona settimane intere.

## Risultati

Comando: `python -m crypto_signal_lab.extended_volatility --reference-detail
output/transform-fixes-2026-12-06/detail.csv --cache-dir data/cache/extended --output-dir
output/extended-data-2026-12-06`. Download 24/24 file; 12 asset × 90 settimane = 1.080
previsioni per compito e metodo, nessuna mancante.

**Volatilità alta/bassa** (BA = balanced accuracy, IC 95% bootstrap a blocchi di settimane):

| Ambito | Metodo | Accuracy | BA | IC 95% BA | Recall alta | AUC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| 12 asset | **HAR+Haar, logistica (primario)** | 0,712 | **0,579** | [0,520; 0,642] | 0,307 | 0,680 | 0,186 |
| 12 asset | HAR, logistica | 0,713 | 0,591 | [0,533; 0,651] | 0,339 | 0,689 | 0,187 |
| 12 asset | HAR, boosting | 0,715 | 0,594 | [0,548; 0,639] | 0,347 | 0,683 | 0,189 |
| 12 asset | HAR+Haar, boosting | 0,716 | 0,590 | [0,532; 0,649] | 0,332 | 0,680 | 0,188 |
| 12 asset | sempre "bassa" | 0,744 | 0,500 | — | 0 | 0,500 | 0,256 |
| BTC | tradizionali (replay 29 ott.) | 0,867 | 0,571 | — | 0,143 | 0,649 | 0,123 |
| BTC | HAR+Haar, logistica | 0,844 | 0,500 | [0,500; 0,500] | 0 | 0,599 | 0,130 |
| BTC | migliore dei quattro (boosting) | 0,856 | 0,536 | [0,500; 0,600] | 0,071 | 0,599 | 0,130 |

**Direzione:** BA fra 0,521 e 0,537 sul pannello (IC tutti attraverso 0,50). Su BTC un solo
metodo arriva a 0,597 (HAR+Haar boosting, IC [0,510; 0,685]), ma è il migliore di quattro e
sul pannello lo stesso metodo fa 0,521: non è un risultato affidabile.

**Incremento Haar** (con − senza): su volatilità nessun miglioramento (pannello logistica
ΔBA −0,011, ΔBrier −0,0002 con IC [−0,0043; 0,0039]). L'unico IC favorevole è BTC direzione
boosting (ΔBA +0,094, IC [0,021; 0,167]), uno di otto confronti e smentito sul pannello.

**Verdetto prestabilito: obiettivo 60% non raggiunto.** Il primario fa 0,579 (sopra il caso,
limite inferiore 0,520 > 0,50, ma sotto 0,60). Su BTC i dati in più non battono le
caratteristiche tradizionali del replay (BA 0,500 contro 0,571, Brier 0,130 contro 0,123).

**Lettura.**

- Il limite non è la quantità di dati: con 11 volte più righe di training l'AUC resta
  0,68–0,69 sul pannello e 0,60 su BTC. La capacità di ordinare le settimane c'è, ma è modesta.
- Il problema principale è lo **spostamento di prevalenza**: la soglia è la mediana storica,
  quindi nel training le settimane "alte" sono ~50%, mentre nel 2025–2026 (regime più calmo)
  sono il 26% sul pannello e il 16% su BTC. Il modello prevede "alta" raramente e la recall
  resta 0,3 (0 su BTC con la logistica).
- Le energie Haar intraday non aggiungono informazione a varianza realizzata e Parkinson,
  coerentemente con le correzioni del 6 dicembre: la parte multiscala utile è già catturata
  dalle medie a 1/5/22 giorni.
- Scegliere ora una soglia di decisione diversa da 0,5 o una definizione diversa del target
  guardando queste 90 settimane sarebbe sovradattamento: un'eventuale nuova definizione (ad
  esempio "la volatilità della prossima settimana supera quella dell'ultima", classi più
  bilanciate e indipendenti dal regime) va preregistrata e valutata su settimane successive
  al 26 ottobre 2026.

File: `output/extended-data-2026-12-06/` (`detail.csv`, `summary.csv`, `haar_increment.csv`,
`panel_counts.csv`, `manifest.json`).
