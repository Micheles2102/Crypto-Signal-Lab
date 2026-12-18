# Transformer Fourier/Scattering: esperimento multi-crypto

## Risultato principale

Il Transformer selezionato **non migliora il riferimento tradizionale** nel confronto finale.
RMSE complessivo Transformer 0.036284, tradizionale BTC 0.027519: errore maggiore del 31.85%.
Brier Transformer 0.229649, tradizionale BTC 0.135173: errore maggiore del 69.89%.
Il finalista usa soltanto Fourier (4 token di 7 descrittori), un encoder e training solo BTC. WST e pooling sono stati provati ma non selezionati dal criterio di sviluppo.
Rispetto al riferimento a 77 indicatori congelato in sviluppo, il Transformer riduce RMSE del 4,18%, ma il bootstrap attraversa zero e il Brier peggiora: nessun gate storico supera tutti i criteri.
Le baseline tradizionali restano più efficaci. Il confronto aggiuntivo sui dati multi-crypto è diagnostico, non una nuova selezione di modello sul test.
I valori qui sopra sono calcolati su tutte le 90 settimane; summary.csv conserva la media delle metriche dei tre blocchi.
La frequenza di riaddestramento è comune a tutti i modelli (tre blocchi), quindi i numeri non vanno confrontati direttamente con i precedenti replay a riaddestramento settimanale.

## Protocollo sperimentale

Il modulo `crypto_signal_lab.transformer_experiment` separa la selezione delle configurazioni (`screen`) dalla valutazione storica (`evaluate`). I modelli di confronto sono definiti prima della valutazione. I file [summary.csv](summary.csv) ed [evidence.csv](evidence.csv) documentano le prestazioni aggregate e i confronti. Per ripetere l'addestramento servono anche dati e configurazioni originali, non inclusi nel riepilogo.

Obiettivo: volatilità BTC a sette giorni. Dati pubblici reali Binance; nessuna previsione di direzione.

## Dati congelati

| Asset | Giornate | Inizio | Fine |
|---|---:|---|---|
| BTCUSDT | 3367 | 2017-08-17 | 2026-11-04 |
| ETHUSDT | 3367 | 2017-08-17 | 2026-11-04 |
| BNBUSDT | 3286 | 2017-11-06 | 2026-11-04 |
| LTCUSDT | 3249 | 2017-12-13 | 2026-11-04 |

Addestramenti sperimentali consumati: **34/36**.
WST: 16 posizioni temporali e 30 cammini; Fourier: 28 descrittori. Scaler e target maturi solo dal passato.

## Screening cronologico

Due fold di sviluppo, precedenti a febbraio 2025. RMSE e Brier sono medie dei valori per fold; più bassi sono migliori.

| Modello | RMSE | Brier |
|---|---:|---:|
| fourier | 0.033450 | 0.220115 |
| two_layers | 0.034736 | 0.212139 |
| linear-77-btc | 0.035315 | 0.219533 |
| linear-77-pooled | 0.035662 | 0.249766 |
| linear-traditional-btc | 0.035977 | 0.240590 |
| hybrid_pooled | 0.036405 | 0.243306 |
| linear-traditional-pooled | 0.037388 | 0.220609 |
| hybrid | 0.040024 | 0.276852 |
| mlp_summary | 0.041875 | 0.246481 |
| wst | 0.042429 | 0.262566 |
| raw | 0.045260 | 0.286356 |
| mlp_flat | 0.068299 | 0.341955 |

Pooling ammesso dal confronto BTC: **True**.

Finalista: **fourier**.

## Valutazione storica esplorativa

| Modello | RMSE medio blocchi | Brier |
|---|---:|---:|
| linear-traditional-btc | 0.027474 | 0.135173 |
| linear-traditional-pooled | 0.028571 | 0.125637 |
| linear-77-pooled | 0.029058 | 0.143609 |
| transformer | 0.035987 | 0.229649 |
| linear-77-btc | 0.037753 | 0.202468 |
| matched_mlp | 0.039586 | 0.248194 |

Le 90 settimane erano già note nel progetto: il risultato non è una conferma su un test intatto.
Le evidenze appaiate in evidence.csv calcolano RMSE complessivo sulle 90 settimane e Brier complessivo; summary.csv media invece le metriche dei tre blocchi.
Tre seed misurano variabilità dell'addestramento; non sono tre repliche indipendenti dei dati.

## Limiti e riproducibilità

Le criptovalute sono correlate e selezionate fra asset tuttora disponibili. Più finestre sovrapposte non equivalgono a più storie indipendenti.
Il gate di sviluppo include MLP77; nel finale i riferimenti sono il migliore lineare scelto in sviluppo e la MLP sugli stessi ingressi. Nessun vantaggio finale su MLP77 è dichiarato senza misura.
Checkpoint, selezione e dati sono verificati con hash. Il ledger canonico conserva anche tentativi interrotti/falliti e non si azzera cambiando directory di output.

## Effetto diagnostico dei dati aggiuntivi

Il tradizionale multi-crypto riduce il Brier del 7,05% rispetto al tradizionale BTC:0,125637 contro 0,135173. IC bootstrap 95% del delta: [-0,017422;-0,001489],tre blocchi vinti. Il suo RMSE peggiora del 3,84%. Questo confronto successivo è diagnostico, non una conferma indipendente o una modifica del finalista.

[Tabella dei risultati](summary.csv)

## Significato dei nomi

- Tradizionale: 15 indicatori ricavati direttamente da prezzi e volumi.
- 77 indicatori: 15 tradizionali, 28 Fourier e 34 Scattering.
- Transformer finale: soltanto i 28 indicatori Fourier, organizzati in quattro token per scala.
- MLP finale: rete semplice sugli stessi 28 indicatori Fourier.
- Pooled/multi-crypto: addestramento condiviso sui quattro asset; risultati primari sempre misurati su Bitcoin.

## Criteri del confronto

Il confronto finale usa il modello lineare selezionato in validazione e una rete MLP con la stessa famiglia di ingressi del Transformer. Le altre reti MLP partecipano alla selezione iniziale; non si deduce un vantaggio sulle architetture non incluse nella valutazione finale. I tentativi interrotti o falliti sono distinti dai test su segnali sintetici.
