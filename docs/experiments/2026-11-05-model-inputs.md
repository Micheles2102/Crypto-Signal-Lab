# Dati e ingressi dei modelli — 5 novembre 2026

## Dati osservati e finestre

Candele Binance Spot reali OHLCV giornaliere, chiuse e consecutive, senza interpolazione. Le date indicano l'apertura UTC della candela, estremi inclusi:

| Coppia | Candele | Prima apertura | Ultima apertura |
|---|---:|---|---|
| BTCUSDT | 3.367 | 2017-08-17 | 2026-11-04 |
| ETHUSDT | 3.367 | 2017-08-17 | 2026-11-04 |
| BNBUSDT | 3.286 | 2017-11-06 | 2026-11-04 |
| LTCUSDT | 3.249 | 2017-12-13 | 2026-11-04 |

Ogni esempio usa 256 candele. I 12.221 esempi maturati sono sovrapposti, non indipendenti. Split comuni agli asset; training limitato a target osservabili.

## Le 15 caratteristiche tradizionali

Con `r=diff(log(close))`, le 256 candele forniscono **255 rendimenti chiusura-chiusura**. Nessuna di queste caratteristiche è il livello assoluto del prezzo.

| Nomi | Definizione |
|---|---|
| `past_volatility_1d`, `_3d`, `_7d` | Radice della somma dei quadrati degli ultimi 1, 3, 7 rendimenti; senza annualizzazione. |
| `abs_log_return_1d`, `_3d`, `_7d` | Valore assoluto della variazione cumulata del log-prezzo su 1, 3, 7 giorni. |
| `mean_relative_range_1d`, `_3d`, `_7d` | Media di `(high-low)/close` sulle ultime 1, 3, 7 candele. |
| `log_volume_change_1d`, `_7d` | Differenza fra log-volume corrente e quello di 1 o 7 giorni prima. |
| `volume_zscore_256` | Scarto del volume corrente dalla media dei 256 volumi, diviso per la loro deviazione standard. |
| `return_mean_256`, `return_std_256` | Media e deviazione standard dei 255 rendimenti interni. |
| `return_autocorr_lag1` | Correlazione fra rendimenti consecutivi sull'intera finestra. |

Deviazioni standard con `ddof=0`; correlazione indefinita e z-score con varianza nulla valgono zero.

## Fourier: 28 numeri

Il segnale contiene **256 log-rendimenti**: il primo è `log(close[0]/open[0])`, i successivi 255 sono chiusura-chiusura. Fourier usa il loro valore assoluto, separatamente sulle ultime 32, 64, 128 e 256 osservazioni.

Per scala: sottrae la media, applica Hann, calcola rFFT ortonormale, esclude il bin DC; raddoppia la potenza dei bin positivi salvo Nyquist e normalizza la somma a uno. Sono quote di potenza, non una PSD con unità fisiche per hertz. Frequenze espresse come frazione di Nyquist, fra zero e uno.

I sette descrittori sono frequenza dominante, quota di potenza dominante, potenza nelle bande `(0,1/8]`, `(1/8,1/2]`, `(1/2,1]`, centroide e entropia normalizzata. Quattro scale per sette descrittori fanno 28. Potenza totale nulla produce sette zeri.

## Scattering: sequenza e riassunto

La WST Kymatio/Morlet opera sui medesimi 256 log-rendimenti **con segno**, senza normalizzazione interna della finestra. Configurazione: `J=5`, `Q=(2,1)`, `T=32`, ordine massimo 2, oversampling 1. Il runtime osservato restituisce **16 posizioni × 30 cammini**, compreso l'ordine zero: 480 valori numerici.

I **34 aggregati** sono: 6 energie logaritmiche S1 nelle bande di periodo 2–4, 4–8, 8–16, 16–32, 32–64, 64+ campioni; 4 entropie; 4 concentrazioni; 4 variazioni recenti dell'energia; 10 medie assolute S1 logaritmiche; 6 interazioni S2 normalizzate sul genitore S1. Energia: media quadratica dei coefficienti, non decomposizione ortonormale.

Precisamente, con `ε=1e-12`, le sei energie sono `log(ε+media(coefficienti²))`, mediando sui cammini S1 della banda e sulle 16 posizioni. Le bande includono il limite inferiore ed escludono quello superiore.

Le quattro entropie usano popolazioni differenti: sei energie di scala sull'intera finestra; sei energie di scala nell'ultimo quarto; quattro energie temporali, una per quarto della finestra, su tutti i cammini S1; sei energie delle celle S2. Per ciascuna popolazione, `p_i=energia_i/somma(energie)` ed entropia `−somma(p_i log(p_i))/log(numero_categorie)`. Energia totale nulla restituisce zero.

Le quattro concentrazioni sono: HHI `somma(p_i²)` delle sei quote di scala; quota della scala maggiore; somma delle due quote maggiori; quota energetica dei `ceil(10% × numero_cammini)` cammini più forti fra tutti gli S1 e S2. Quest'ultima usa, per ciascun cammino, la media quadratica sulle 16 posizioni; denominatore nullo restituisce zero.

Le quattro variazioni recenti sono `log(ε+E[12:16])−log(ε+E[8:12])`: confronto dell'ultimo quarto con il precedente, su tutti gli S1 oppure su scale fini (prime due bande), medie (successive due), grossolane (ultime due). Gli indici sono posizioni dell'uscita WST, non giorni puntuali.

Le dieci S1 selezionano cammini distinti più vicini, in distanza logaritmica, ai periodi-obiettivo `2^(1+k/2)`, `k=0,…,9`: circa 2; 2,83; 4; 5,66; 8; 11,31; 16; 22,63; 32; 45,25 campioni. I periodi effettivi provengono dai filtri Kymatio e possono differire. Ogni caratteristica è `log(ε+media_tempo(abs(S1)))`.

Le sei celle S2 incrociano tre bande della portante, `[2,4)`, `[4,8)`, `[8,16)`, con due bande della modulazione, `[16,64)` e `[64,∞)`. Per ogni cammino si calcola la mediana temporale di `log(ε+abs(S2))−log(ε+abs(S1_genitore))`; la caratteristica della cella è la mediana fra i suoi cammini. È quindi una normalizzazione sul genitore, non la semplice energia S2.

## Ingressi delle reti precedenti

| Variante | Ingresso effettivo |
|---|---|
| Transformer `raw` | 256 log-rendimenti disposti in 16 token × 16 canali. **Non prezzi.** |
| Transformer `wst` | 16 token × 30 cammini WST. |
| Transformer `fourier` | 4 token × 7 descrittori, uno per scala. |
| Transformer `hybrid` | 16 token WST più un token di contesto ricavato dai 28 descrittori Fourier; non comprende tradizionali o raw. |
| `mlp_summary` / lineare completo | 77 numeri: 15 tradizionali + 28 Fourier + 34 aggregati WST. |
| Lineare tradizionale | Soltanto le 15 caratteristiche tradizionali. |
| `mlp_flat` | Appiattimento degli stessi ingressi della variante confrontata; hybrid: 480+28. |

## Target, scala e nuove ablation

Il target è `sqrt(sum(r_futuri**2))` sui sette rendimenti giornalieri successivi. La classe alta supera la mediana del solo training, separatamente per asset. La regressione apprende `log(target+1e-12)`, standardizzato sul training; l'inversione usa esponenziale e correzione di Duan stimata sui residui del training. Anche gli scaler degli ingressi precedenti sono stimati solo sul training.

Le nuove ablation richiedono **8 fit: quattro casi per due fold di sviluppo**:

1. 256 prezzi di chiusura senza logaritmo, standardizzati sul solo training, disposti in 16 token × 16 valori.
2. Gli stessi 256 prezzi senza scaling esterno; LayerNorm interna attiva.
3. 256 rendimenti semplici standardizzati sul training: primo `close[0]/open[0]-1`, poi `close[t]/close[t-1]-1`; disposizione 16 × 16.
4. `fusion_complete`: **16 token × 147 canali**, composti come segue.

| Componente della fusione | Canali per token |
|---|---:|
| Prezzi di chiusura, blocchi consecutivi di 16 valori | 16 |
| WST sui 256 log-rendimenti con segno | 30 |
| WST direttamente sui 256 livelli del prezzo | 30 |
| Caratteristiche tradizionali | 15 |
| Fourier sul valore assoluto dei log-rendimenti | 28 |
| Fourier direttamente sui livelli del prezzo | 28 |

La Fourier-prezzo applica alle ultime 32/64/128/256 chiusure rimozione della media, Hann e normalizzazione della potenza: **non differenze di prezzo**. WST-prezzo e Fourier-prezzo sono nuove rappresentazioni. Le 71 caratteristiche globali (`15+28+28`) sono ripetute nelle 16 posizioni. I 147 canali restano distinti, senza conversioni artificiali in “unità BTC”.

Tutti i nuovi ingressi ricevono scaling stimato soltanto sul training, salvo il caso esplicitamente senza scaling esterno; la LayerNorm interna viene mantenuta. Il riferimento `raw` precedente sui log-rendimenti riusa i **due fit già disponibili** sugli stessi fold, senza riaddestramento. Target, allenamento sul log-target e inversione restano quelli della volatilità dei log-rendimenti futuri a sette giorni, così il confronto varia gli ingressi.

Fonti: `volatility.py`, `fourier_wavelet_features.py`, `scattering.py`, `transformer_features.py`, `transformer_models.py`.
