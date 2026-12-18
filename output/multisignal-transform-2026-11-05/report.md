# Fourier e Scattering su rendimenti, range e volume

**Range e volume non producono un vantaggio storico.** Fourier raggiunge RMSE 0,033481 e Brier 0,241916, contro 0,026788 e 0,226617 del controllo: errori maggiori del 24,98% e del 6,75%. Nessun gruppo supera il criterio congiunto. Il periodo era già esaminato: risultati esplorativi, senza conferma indipendente.

[Tabella dei risultati](summary.csv)

## Dati e segnali

Si riusano le osservazioni reali giornaliere BTCUSDT Binance congelate, in finestre causali di 256 candele OHLCV, senza interpolazioni o dati sintetici. Target: `sqrt(sum(r²))` dei sette log-rendimenti futuri, senza annualizzazione.

Ai rendimenti si affiancano `range = log(high/low)` e `volume relativo = log(volume) − media della finestra di log(volume)`. La centratura utilizza soltanto la finestra già osservata. Le trasformate di Fourier del volume usano il segnale relativo con segno; quelle del range usano il log-range positivo. Scattering usa gli stessi segnali.

Il controllo passa da 15 a **29 indicatori**, aggiungendo log-volatilità realizzata dei rendimenti e log-range medio a 1/7/30/90 giorni, più media e deviazione standard di popolazione del log-volume relativo a 7/30/90 giorni. Nei logaritmi degli aggregati si aggiunge 1e-12. Il controllo contiene così informazioni aggregate sugli stessi segnali delle trasformate.

| Gruppo | Composizione | Dimensione |
|---|---|---:|
| Tradizionale | Controllo ampliato | 29 |
| + Fourier | Controllo + 28 descrittori per ciascuno dei tre segnali | 113 |
| + Scattering | Controllo + 34 aggregati per segnale | 131 |
| Combinato | Controllo + entrambe le famiglie | 215 |

## Procedura comune

Il motore congelato usa 1095 giorni, ultimi 180 per validazione cronologica, esclusione dei target immaturi e refit su tutta la storia matura: 909 righe interne, 174 di validazione, 1089 nel refit. La classe alta supera la mediana interna, comune ai gruppi e mantenuta nel refit.

Ricetta: Ridge su log-volatilità con smearing più regressione logistica; alpha 0,1/1/10/100 e C 0,01/0,1/1/10 selezionati sul passato. Learner e calendario sono comuni. Miscela: `(1−w)×controllo + w×gruppo`, pesi 0/0,25/0,5/0,75/1 scelti separatamente per compito nella validazione interna. Zero esclude le trasformate; sono conservate le previsioni senza miscela (*raw*).

## Sviluppo: 52 settimane

I due periodi iniziano il 3 gennaio 2023 e il 2 gennaio 2024, ciascuno di 26 settimane. Le metriche sono medie dei fold.

| Gruppo | RMSE raw ↓ | RMSE miscela ↓ | Brier raw ↓ | Brier miscela ↓ |
|---|---:|---:|---:|---:|
| Tradizionale | 0,038075 | 0,038075 | 0,211678 | 0,211678 |
| + Fourier | 0,033863 | 0,034503 | 0,275039 | 0,211678 |
| + Scattering | 0,053077 | 0,040361 | 0,387570 | 0,222943 |
| Combinato | 0,042579 | 0,036219 | 0,307233 | 0,211678 |

La somma normalizzata RMSE+Brier seleziona **lineare/Fourier**: RMSE inferiore del 9,38%, Brier identico. La selezione viene congelata prima del replay.

## Storico: 90 settimane

Le origini vanno dal 4 febbraio 2025 al 20 ottobre 2026. I sei blocchi di 15 settimane iniziano il 4 febbraio, 20 maggio, 2 settembre e 16 dicembre 2025, poi il 31 marzo e 14 luglio 2026. Ogni blocco aggiorna il modello sul passato. Le metriche sono complessive sulle 90 settimane.

| Gruppo | RMSE raw ↓ | RMSE miscela ↓ | Brier raw ↓ | Brier miscela ↓ |
|---|---:|---:|---:|---:|
| Tradizionale | 0,026788 | 0,026788 | 0,226617 | 0,226617 |
| + Fourier | 0,061921 | 0,033481 | 0,278118 | 0,241916 |
| + Scattering | 0,096472 | 0,037399 | 0,308835 | 0,257165 |
| Combinato | 0,077059 | 0,029805 | 0,377282 | 0,262900 |

Le previsioni raw peggiorano nettamente: RMSE maggiore del 131,15% per Fourier, 260,12% per Scattering e 187,66% per il combinato. La miscela limita il danno, ma rimane peggiore del controllo in entrambe le metriche per tutti i gruppi.

### Intervalli e coerenza

Bootstrap circolare appaiato: blocchi di 13 settimane, 2000 ricampionamenti, intervalli al 95%. Il delta è *errore miscela − errore controllo*: negativo favorisce le trasformate.

| Gruppo | Delta RMSE [IC 95%] | Delta Brier [IC 95%] | Blocchi vinti RMSE / Brier |
|---|---|---|---:|
| + Fourier | +0,006693 [−0,001140; +0,014828] | +0,015299 [−0,004304; +0,040051] | 2/6 · 1/6 |
| + Scattering | +0,010611 [+0,000223; +0,025142] | +0,030548 [+0,004143; +0,061822] | 0/6 · 0/6 |
| Combinato | +0,003017 [−0,001447; +0,008163] | +0,036283 [+0,008711; +0,068708] | 0/6 · 0/6 |

Nessun gruppo soddisfa miglioramento almeno del 2%, limite superiore dell'IC negativo e almeno quattro blocchi vinti, per entrambe le metriche. Anche tutti i confronti raw falliscono; i loro IC sono in `evidence.json`. Gli intervalli non correggono la ricerca ripetuta sulla stessa storia.

### Pesi scelti prima di ogni blocco

Ogni cella indica `regressione / classificazione`; il controllo ha sempre contributo aggiuntivo zero.

| Blocco | + Fourier | + Scattering | Combinato |
|---|---:|---:|---:|
| 1 | 0 / 0,25 | 0,50 / 0 | 0 / 0,25 |
| 2 | 0 / 0,75 | 0 / 0,50 | 0 / 0,50 |
| 3 | 0,25 / 0 | 0 / 0 | 0 / 0,25 |
| 4 | 0,50 / 0,75 | 0 / 0 | 0,25 / 0 |
| 5 | 0,25 / 0,50 | 0,25 / 0,50 | 0,50 / 0,50 |
| 6 | 0,75 / 0 | 0 / 0 | 0 / 0 |

## Costi, verifiche e limiti

Il registro separato e collegato al primo studio contiene **32/32 bundle completi, zero fallimenti**, 320 fit di estimatori e 64 fit di scaler: sviluppo 8/80/16, storico 24/240/48. I risultati sono riportati nella [tabella di sintesi](summary.csv).

Un solo asset, molte feature, finestre dipendenti e una validazione riutilizzata per regolarizzazione e pesi limitano la generalizzazione. L'espansione dei segnali è stata decisa dopo aver visto lo studio precedente; il replay non è indipendente. Non prova che ogni trasformata sia inutile, né dimostra miglioramenti del Transformer originale. Le differenze di soglie, aggiornamento e controlli impediscono confronti diretti con i vecchi Brier.
