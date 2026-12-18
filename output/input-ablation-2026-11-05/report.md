# Controllo degli ingressi: prezzi, rendimenti e fusione

## Risultato

Il solo logaritmo non emerge come causa principale: i prezzi normalizzati peggiorano RMSE del 12,16% rispetto ai log-rendimenti; senza scaling esterno entrambe le prove sono numericamente instabili. I rendimenti semplici riducono RMSE del 2,42% e Brier del 2,88% rispetto ai log-rendimenti, ma restano peggiori dei riferimenti. La fusione completa non migliora entrambe le metriche. Sono confronti esplorativi su 52 settimane di sviluppo, con un seed; non conferme di generalizzazione.

Il confronto mantiene invariati il target e l’architettura di riferimento. Le due finestre di sviluppo riguardano il 2023 e il 2024.

| Ingresso | RMSE medio fold ↓ | Brier ↓ |
|---|---:|---:|
| fourier_reference | 0.033450 | 0.220115 |
| linear-77-btc | 0.035315 | 0.219533 |
| linear-traditional-btc | 0.035977 | 0.240590 |
| simple_returns | 0.044162 | 0.278113 |
| log_returns_reference | 0.045260 | 0.286356 |
| fusion_complete | 0.048808 | 0.253763 |
| prices_scaled | 0.050762 | 0.408960 |
| prices_unscaled | non definito | non definito |

Nuovi tentativi: 8/8. Riferimenti riusati, non riaddestrati.

## Cosa cambia

- `prices_scaled`: 256 chiusure originali in USDT, nessun log sull'ingresso; scaling appreso sul training.
- `prices_unscaled`: stessi prezzi, senza scaling esterno. LayerNorm interna invariata. Eventuali overflow sono fallimenti, non score sostituiti.
- `simple_returns`: rapporti diretti prezzo/prezzo_precedente meno 1; scaling del training.
- `log_returns_reference`: 256 log-rendimenti; risultato raw riusato dall'esperimento precedente.
- `fusion_complete`: 16 token da 147 canali; prezzi, WST dei rendimenti, WST dei prezzi, 15 indicatori tradizionali, Fourier dei rendimenti e Fourier dei prezzi.

La fusione contiene più informazioni e più parametri: un suo eventuale beneficio non dimostra che il solo logaritmo fosse il problema.
Il target resta basato sui log-rendimenti futuri. Cambiare anche il target misurerebbe un compito diverso.
Le 28 feature Fourier precedenti sono quote di potenza normalizzate: non conservano l'energia assoluta complessiva del segnale. La fusione aggiunge anche livello e ampiezza tramite altri canali.

## Stabilità numerica e limiti

Sei degli otto addestramenti si sono conclusi. Con i prezzi non normalizzati si è verificato un overflow in entrambi i periodi, rispettivamente durante la conversione numerica e durante una moltiplicazione. Le metriche mancanti non sono state sostituite con zeri. Il confronto con la fusione completa è esplorativo perché cambia anche il numero di parametri. Il target, la funzione di perdita e la normalizzazione interna restano invariati.

[Descrizione delle caratteristiche](../../docs/experiments/2026-11-05-model-inputs.md) · [Tabella dei risultati](summary.csv)
