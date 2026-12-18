# Correzioni 1 e 3 alle trasformate — 6 dicembre 2026

## Protocollo (scritto prima del replay)

Stessa coorte del replay del 29 ottobre 2026: cache `BTCUSDT` `1d`, 3.221 candele
dal 1 gennaio 2018 al 26 ottobre 2026, 90 settimane non sovrapposte dal 4 febbraio
2025, tre blocchi da 30. Stesso target (volatilità realizzata a sette giorni), stessa
soglia mediana causale, stessi split interni con purge, stesse griglie `alpha` e `C`,
stesso bootstrap circolare (blocchi di 4 settimane, 5.000 repliche, seed `20261029`).
Modulo: `crypto_signal_lab/transform_fixes.py`. Il codice già pubblicato non è modificato.

**Correzione 1 — WST normalizzata per volatilità.** Ogni finestra di 256 log-rendimenti
è divisa per la propria deviazione standard prima della WST. La trasformata è omogenea,
quindi cambiano soltanto le 6 energie (`−2·log σ`) e le 10 S1 (`−log σ`); le altre 18
caratteristiche restano identiche (verificato da test).

**Correzione 3 — penalità per blocchi.** La penalità L2 sulle colonne delle trasformate
è moltiplicata per `k ∈ {1, 10, 100, 1.000, 10.000}`, scelto insieme ad `alpha`/`C` sulla
validazione causale interna; a parità si preferisce la regolarizzazione più forte.

**Controllo di identità.** `tradizionali/uniforme`, `tradizionali_scattering/uniforme`
e `tradizionali_fourier_scattering/uniforme` devono riprodurre il replay del 29 ottobre
(RMSE 0,026568 / 0,029915 / 0,028154; Brier 0,122958 / 0,135968 / 0,142998). Se non
coincidono, i risultati delle correzioni non vengono interpretati.

**Confronto principale:** `tradizionali_fourier_scattering_norm/blocchi` contro
`tradizionali/uniforme`, per RMSE e Brier. Robusto solo se: 90/90 settimane,
miglioramento ≥ 2%, intervallo bootstrap del delta interamente sotto zero, almeno 2 blocchi
su 3 vinti, baseline ingenua superata. Gli altri sei confronti sono ablazioni descrittive.

**Limite dichiarato.** Queste 90 settimane non sono un holdout nuovo: sono note dal
29 ottobre, e l'analisi del 6 dicembre che ha motivato le correzioni usava un test
(ultimi ~630 giorni) sovrapposto. Un esito positivo andrebbe quindi confermato su dati
non ancora visti (altri asset o settimane successive al 26 ottobre 2026).

## Risultati

Esempio di esecuzione (previa generazione del manifest e delle cache descritti nel README): `python -m crypto_signal_lab.transform_fixes --reference-manifest
output/repliche/2026-10-27-wavelet-scattering-90-weeks/manifest.json --cache-dir data/cache
--output-dir output/transform-fixes-2026-12-06`. 90/90 settimane valide per ogni metodo.

**Controllo di identità.** I cinque valori dei metodi `tradizionali` e
`tradizionali_fourier_scattering` coincidono al sesto decimale e previsione per previsione.
`tradizionali_scattering`: RMSE identico; Brier 0,135867 invece di 0,135968 per **una sola
settimana** (61). Lì la logistica con `C=10` su 49 colonne collineari è mal condizionata: il
codice originale e il nuovo si fermano entro tolleranza in punti diversi (247 contro 182
iterazioni lbfgs, coefficienti diversi fino a 0,53, Brier di validazione 0,15703 contro
0,15806), quindi viene scelto `C=1`. Il codice originale rieseguito oggi riproduce il 29 ottobre
(stesse versioni: numpy 2.2.6, scikit-learn 1.7.2). Il riferimento del confronto principale è
esatto; la differenza riguarda un'ablazione descrittiva.

| Metodo | RMSE | Brier | `k` scelto (regressione / classificazione) |
|---|---:|---:|---|
| tradizionali (riferimento) | **0,026568** | **0,122958** | — |
| completo originale | 0,028154 | 0,142998 | — |
| correzione 1 (WST normalizzata) | 0,028775 | 0,145855 | — |
| correzione 3 (penalità per blocchi) | 0,027462 | 0,123769 | 10.000 in 90/90 · 10.000 in 89/90 |
| correzioni 1 + 3 (principale) | 0,027339 | 0,126390 | 10.000 in 90/90 · 10.000 in 83/90 |
| persistenza / prevalenza | 0,034795 | 0,219907 | — |

| Confronto | Δ relativo RMSE | IC 95% RMSE | Blocchi | Δ relativo Brier | IC 95% Brier | Blocchi |
|---|---:|---:|---:|---:|---:|---:|
| **1+3 vs tradizionali (gate)** | −2,90% | [0,000031; 0,002072] | 0/3 | −2,79% | [0,000466; 0,007688] | 0/3 |
| 1 vs tradizionali | −8,31% | [−0,000241; 0,004991] | 0/3 | −18,62% | [0,004122; 0,044270] | 0/3 |
| 3 vs tradizionali | −3,37% | [0,000046; 0,002187] | 0/3 | −0,66% | [−0,001305; 0,002985] | 2/3 |
| 1 vs completo originale | −2,20% | [−0,000033; 0,001302] | 0/3 | −1,99% | [−0,006924; 0,014323] | 1/3 |
| 3 vs completo originale | +2,46% | [−0,002600; 0,000796] | 3/3 | **+13,45%** | **[−0,033366; −0,005931]** | 3/3 |
| 1+3 vs completo originale | +2,89% | [−0,002771; 0,000691] | 3/3 | **+11,61%** | **[−0,031094; −0,002831]** | 3/3 |

Relativo positivo = migliore del riferimento. Intervallo del delta candidato − riferimento.

**Verdetto prestabilito: `nessun_miglioramento`** per entrambi i compiti. Il confronto
principale peggiora le sole tradizionali, e per entrambe le metriche l'intervallo è interamente
sopra zero: il peggioramento è statisticamente distinguibile.

**Lettura.**

- La correzione 3 limita i danni: rispetto al modello completo originale il Brier migliora del
  13,45% con intervallo interamente favorevole e 3/3 blocchi; l'RMSE del 2,46% (3/3 blocchi,
  intervallo che attraversa lo zero). Ma la validazione causale sceglie quasi sempre il massimo
  della griglia (`k=10.000`): in ogni settimana i dati chiedono di spegnere le trasformate, e
  anche così il modello resta peggiore delle sole tradizionali.
- La correzione 1 elimina gran parte dello spostamento di distribuzione (|z| mediano delle 34
  feature WST fra ~2018–2024 e ~2025–2026 da 0,64 a 0,19, massimo da 2,35 a 1,29) ma non migliora
  le previsioni. L'ipotesi che lo spostamento fosse la causa principale è **smentita** in
  questo protocollo.
- Nessuna delle due correzioni fa emergere informazione predittiva aggiuntiva nelle
  trasformate sui rendimenti giornalieri di BTC. Le direzioni più promettenti restano più
  dati (più asset, intraday) e trasformate su segnali dove la struttura multiscala ha
  contenuto, non nuove regolarizzazioni sulle stesse feature.

File: `output/transform-fixes-2026-12-06/` (`detail.csv`, `summary.csv`, `comparisons.csv`,
`manifest.json` con SHA-256).
