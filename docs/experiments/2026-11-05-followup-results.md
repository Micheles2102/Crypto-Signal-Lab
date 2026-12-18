# Contributo incrementale delle trasformate | 5 novembre 2026

Il vantaggio osservato durante lo sviluppo non si conferma sulle 90 settimane storiche già esaminate. Le tre analisi sono esplorative: l'uso dello stesso periodo non costituisce una verifica indipendente.

1. **Indicatori e trasformate.** Su 40 configurazioni complete (208 stime dei modelli, 80 adattamenti degli scaler), sono stati confrontati 15 indicatori tradizionali con gruppi ampliati a 43, 49 e 77 caratteristiche. In sviluppo il boosting con Fourier riduce RMSE e Brier rispettivamente del 12,64% e del 5,07%. Sulle settimane storiche gli errori aumentano invece dello 0,94% e dello 0,34%.
2. **Intervallo dei prezzi e volume.** Il secondo studio aggiunge il range e il log-volume relativo, con gruppi di 29, 113, 131 e 215 caratteristiche. Le 32 configurazioni comprendono 320 stime dei modelli e 64 adattamenti degli scaler. Fourier ottiene RMSE 0,033481 e Brier 0,241916, contro 0,026788 e 0,226617 del modello tradizionale.
3. **Calibrazione.** Sono state valutate 64 coppie di parametri senza riaddestrare i modelli. La correzione della regressione produce risultati misti; la correzione delle probabilità non supera i criteri di sviluppo. Nessun gruppo migliora in modo robusto entrambe le metriche.

Resoconti: [indicatori e trasformate](../../output/transform-increment-2026-11-05/report.md), [prezzi e volumi](../../output/multisignal-transform-2026-11-05/report.md) e [calibrazione](../../output/causal-bias-calibration-2026-11-05/report.md).
