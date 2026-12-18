# Ultimo controllo: calibrazione causale

Nessun gruppo trasformato supera il criterio storico congiunto dopo la correzione. Le probabilità restano invariate: la correzione di classificazione non è stata ammessa dai due fold di sviluppo del controllo tradizionale. La correzione della volatilità, selezionata soltanto in sviluppo, dà risultati storici misti. Nessuna conferma indipendente: tutte le 90 settimane erano già state osservate.

Si corregge il livello della previsione con un fattore moltiplicativo ricavato dai residui di validazione passati, limitato a [0,5;2]. Il candidato correttivo delle probabilità è un offset dei log-odds limitato a [-5;5], stimato sulla prevalenza realmente osservata in validazione. Non si modificano candele, prezzi, volumi o target. Nessuna nuova rete o regressione di mercato viene riaddestrata.

Decisioni congelate prima del replay: correzione regressione attiva in entrambi gli studi, classificazione disattiva in entrambi. Sono calcolate 64 coppie di parametri: 16 di sviluppo e 48 storiche. I checkpoint dei 72 modelli dei due studi restano identici.

| Studio | Gruppo | RMSE prima | RMSE dopo | Brier invariato |
|---|---|---:|---:|---:|
| transform-increment | traditional | 0.026795 | 0.028328 | 0.232636 |
| transform-increment | fourier | 0.027046 | 0.028342 | 0.233432 |
| transform-increment | scattering | 0.026990 | 0.028095 | 0.248796 |
| transform-increment | combined | 0.027066 | 0.028261 | 0.234488 |
| multisignal-transform | traditional | 0.026788 | 0.027286 | 0.226617 |
| multisignal-transform | fourier | 0.033481 | 0.030131 | 0.241916 |
| multisignal-transform | scattering | 0.037399 | 0.036299 | 0.257165 |
| multisignal-transform | combined | 0.029805 | 0.027680 | 0.262900 |

Il modello multisignal con Fourier riduce il proprio RMSE da 0,033481 a 0,030131 (circa 10%), ma rimane peggiore del tradizionale calibrato 0,027286. La riduzione del bias medio non assicura una riduzione del RMSE: il controllo boosting peggiora da 0,026795 a 0,028328. Non si attribuisce alle trasformate un vantaggio ottenuto dalla sola calibrazione.

Il confronto appaiato considera intervalli al 95% con blocchi circolari di 13 settimane. Le 72 configurazioni dei due studi sono state valutate senza modificare gli addestramenti di partenza. I risultati si riferiscono a periodi già osservati.

[Tabella dei risultati](summary.csv)
