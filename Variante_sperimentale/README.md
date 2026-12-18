# Laboratorio sui segnali: criptovalute, Fourier e Haar

Progetto didattico in Python con applicazione Streamlit e notebook Jupyter per
trattare il prezzo di una coppia crypto come segnale discreto. Il progetto scarica
candele OHLCV reali dalla Binance Spot
Public API, confronta trasformata discreta di Fourier e trasformata di Haar,
controlla la stabilità dei picchi in finestre differenti e valuta esperimenti
supervisionati mediante split cronologico e walk-forward.
Due esperimenti supervisionati separati confrontano caratteristiche tradizionali,
Fourier/Haar e combinate per stimare, nei sette giorni successivi, la volatilità
realizzata e la direzione/rendimento del prezzo. La volatilità misura l'intensità,
non il segno del movimento; la direzione è una previsione sperimentale distinta.

Il progetto **non fornisce consigli finanziari** e non genera dati di mercato.
Tutti i risultati dipendono dai dati realmente restituiti al momento
dell'esecuzione o da una cache esatta, accompagnata da metadati e hash SHA-256.

## Avvio rapido

È consigliato Python 3.10 o successivo.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'applicazione si apre normalmente su `http://localhost:8501`. Le schede
Panoramica, Segnale, Fourier, Haar e Confronto descrivono il segnale e la
ricostruzione. Volatilità e Direzione riportano le stime a sette giorni,
le metriche sul test cronologico e la verifica walk-forward su tre periodi.
La variante include anche la scheda **Previsioni sperimentali**.
Le coppie suggerite
(`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BTCEUR`, `ETHEUR`) sono soltanto scorciatoie
per simboli Binance. La cartella principale include una sola serie di esempio, BTCUSDT giornaliera.

Il notebook resta la relazione scientifica completa e si avvia separatamente:

```powershell
jupyter lab ../analisi_segnali_crypto.ipynb
```

Nel notebook si può modificare la cella di configurazione oppure usare il
pannello interattivo. I parametri disponibili sono:

- coppia spot Binance, per esempio `BTCUSDT`, `ETHEUR` o `SOLUSDT`;
- intervallo `1h`, `4h` oppure `1d`;
- data iniziale e finale inclusiva;
- uso facoltativo della cache locale;
- massimo 20.000 campioni per impostazione predefinita.

Lanciare **Run All** per eseguire la configurazione testuale predefinita. Il
pannello in fondo consente poi di ripetere l'analisi senza modificare il codice.
La configurazione predefinita della relazione usa `BTCUSDT`, `1d`, i sei anni
precedenti fino a ieri in UTC (calcolato a ogni Run All).
Per il campione BTCUSDT e gli esempi della relazione si veda il [README principale](../README.md).

## Dati e riproducibilità

Il client usa soltanto gli endpoint pubblici documentati da Binance:

- [`GET /api/v3/exchangeInfo`](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#exchange-information);
- [`GET /api/v3/klines`](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#klinecandlestick-data).

Non è necessaria una API key. Le pagine da 1.000 candele sono concatenate in
ordine temporale e poi validate. Timestamp duplicati, valori non finiti, prezzi
non positivi e candele incoerenti causano un errore esplicito.
La candela ancora aperta al momento del download viene esclusa: l'analisi usa
soltanto intervalli già chiusi.

I buchi temporali non vengono interpolati. L'analisi usa il segmento continuo
più recente; per Haar e per il confronto viene preso l'ultimo blocco di lunghezza
`2^n`. Le date effettive sono sempre mostrate nel notebook.

Quando la cache è attiva, i file vengono salvati in `data/cache/` e ignorati da
Git. Il JSON associato contiene richiesta, fonte, istante UTC, intervallo reale e
hash del CSV. Se la rete non è disponibile viene accettata soltanto una cache con
richiesta identica e hash valido; non viene mai sostituito automaticamente un
simbolo o un periodo.

## Metodo

1. Il prezzo di chiusura viene convertito in log-prezzo, detrendizzato con una
   retta e standardizzato.
2. Lo spettro Fourier usa una finestra di Hann per ridurre la dispersione
   spettrale. Sono mostrati soltanto picchi con almeno tre cicli completi; restano
   candidati descrittivi, non prove di stagionalità.
3. I cinque periodi principali vengono verificati in tre finestre lunghe metà
   segnale e sovrapposte al 50%. Ampiezza e varianza spiegata sono stimate con
   regressione seno-coseno dopo un nuovo detrending locale; sono ammessi soltanto
   periodi con almeno due cicli nella finestra.
4. Haar è implementata esplicitamente come trasformata ortonormale veloce. Le
   approssimazioni descrivono scale crescenti e i dettagli localizzano variazioni
   in intervalli temporali precisi.
5. Fourier e Haar ricostruiscono lo stesso segnale mantenendo dall'1% al 100% dei
   coefficienti. Il conteggio compatibile con le coppie coniugate Fourier viene
   determinato prima e Haar conserva esattamente lo stesso numero. Il confronto
   usa RMSE, NRMSE, SNR ed energia conservata; non misura direttamente i byte.
6. L'esperimento di volatilità usa finestre passate di 256 candele e un target
   `sqrt(sum(r_future**2))` sui sette giorni successivi: 7 candele per `1d`,
   42 per `4h`, 168 per `1h`. I tre gruppi di caratteristiche alimentano una
   regressione logistica e una Ridge sul log-target: sei modelli condivisi,
   implementati con `scikit-learn>=1.4,<2`. Split 70/15/15 senza shuffle e purge
   dei target che raggiungono il blocco successivo proteggono il test holdout;
   tre fold walk-forward controllano il risultato su periodi diversi. Brier
   e RMSE sono le metriche primarie, confrontate con prevalenza, media e
   persistenza. Le conclusioni non assumono un vantaggio delle trasformate.

### Direzione del prezzo a sette giorni

Il target regressivo è `log(close[t+H] / close[t])`; quello classificativo è
**crescita soltanto se il target è > 0**, altrimenti non crescita (incluso zero).
H vale 7/42/168 per `1d`/`4h`/`1h`. La finestra passata usa W=256 candele
concluse. Per ciascuno dei tre gruppi si addestrano gli stessi algoritmi:
regressione logistica L2 e regressione Ridge sul log-rendimento firmato,
senza clipping dei valori negativi.

- `tradizionali`: statistiche OHLCV, volatilità e rendimenti passati, range,
  volume e autocorrelazione;
- `trasformate`: caratteristiche spettrali Fourier e multiscala Haar estratte
  soltanto dalla finestra storica detrendizzata;
- `combinate`: concatenazione delle due famiglie sulle medesime osservazioni.

La classificazione riporta Brier (primaria), balanced accuracy, precision,
recall, F1 e ROC-AUC; la regressione RMSE (primaria), MAE, R² e accuratezza del
segno (confronto -1/0/+1). La probabilità è convertita in classe con soglia 0.5.
Baseline: probabilità costante pari alla prevalenza del **solo training purged**;
rendimento zero e media del **solo training purged**, usando la migliore delle
due per il confronto regressivo primario.

Split cronologico 70/15/15 senza shuffle, purge di H candele ai confini (anche
un target che termina esattamente all'inizio del blocco successivo è escluso).
Scaler stimati soltanto sul fit ammesso; C e alpha scelti sulla validazione, mai sul test.
Dopo il tuning si rifitta train+validation ammessi. Tre fold consecutivi con
storia crescente stimano medie e deviazioni standard, non intervalli di
confidenza. Selezioni separate sul minimo Brier e RMSE medio, solo con tre fold
validi per candidato e baseline. Il notebook e l'app confrontano esplicitamente
**sole trasformate vs tradizionali** e **combinate vs tradizionali** per entrambe
le metriche: battere una baseline non dimostra da solo valore aggiunto Fourier/Haar.

La stima corrente rifitta sulla sola storia con target osservato e usa l'ultima
finestra senza target futuro: mostra i tre gruppi, i selezionati, probabilità,
log-rendimento `r` e percentuale `100*expm1(r)`. Il periodo UTC va dall'apertura
della prima candela futura alla **fine esclusiva** dopo sette giorni; è ancorato
all'ultima candela disponibile, anche quando la cache è storica. Non è una
garanzia né un consiglio finanziario. Servono le stesse 512 righe supervisionate
dell'esperimento di volatilità.

Il notebook include una prova pseudo-live: per `1d` nasconde le ultime sette
candele concluse, produce e congela il forecast sul solo prefisso e solo dopo
confronta le stime con rendimento/direzione osservati. È **un singolo caso
informativo, non una prova statistica**; non viene usato per scegliere il modello.

### Esperimento complementare su 30 settimane

Il modulo `rolling_evaluation.py` esegue una verifica retrospettiva sugli ultimi 30 blocchi da
sette giorni. A ogni cutoff, il software costruisce il modello usando soltanto
la storia disponibile in quel momento, congela probabilità e stime numeriche e
solo dopo considera la settimana di test. I target settimanali non si sovrappongono;
le storie di addestramento invece crescono e si sovrappongono, quindi le 30 prove
non vanno interpretate come esperimenti statisticamente indipendenti.

Per ciascuno dei tre gruppi (`tradizionali`, `trasformate`, `combinate`) sono
riportati:

- Brier pooled per la classificazione di volatilità alta e della crescita;
- RMSE pooled per la volatilità realizzata e il log-rendimento firmato;
- accuratezza, MAE e accuratezza del segno dove applicabili;
- numero di settimane valide e supporto comune;
- baseline congelate sullo stesso cutoff.

Il rango viene mostrato solo se tutti e tre i gruppi sono valutabili sulle stesse
30 settimane. È un riepilogo descrittivo post-hoc, non un ulteriore test
indipendente e non garantisce prestazioni future. Con finestra passata `W=256`
e almeno 512 righe supervisionate, servono almeno 984 candele per `1d`, 2.069
per `4h` e 5.975 per `1h`; con meno dati il modulo non esegue la verifica.

Per la volatilità servono almeno **512 righe supervisionate**, non 512 candele:
con `W=256` e orizzonte `H` occorrono almeno `W + H + 511` candele concluse,
finite e consecutive (774 per `1d`, 809 per `4h`, 935 per `1h`). Con meno dati
le altre schede proseguono e quelle predittive spiegano disponibilità e requisito.
La stima corrente è ancorata all'ultima candela disponibile; una volatilità alta
non indica aumento o diminuzione del prezzo e non è un consiglio finanziario.

La relazione integra interpretazione dei grafici, esempi matematici deterministici
non finanziari e glossario. RMSE/MAE della direzione sono in scala dei
log-rendimenti, non USDT. USDT non equivale automaticamente a USD o EUR.

Il fatto che Fourier ricostruisca bene un segnale non implica che le sue
componenti continuino nel futuro. Per questo il notebook separa esplicitamente
compressione, interpretazione e capacità predittiva.

## Struttura

```text
app.py                        applicazione Streamlit
../analisi_segnali_crypto.ipynb  notebook della versione principale
crypto_signal_lab/
  app_helpers.py               validazione UI e pipeline condivisa
  data.py                      Binance, validazione, gap e cache
  analysis.py                  preprocessing, Nyquist, spettro e stabilità
  transforms.py                FFT/Haar e confronto
  forecast.py                  regressione armonica, backtest e walk-forward
  volatility.py                target a 7 giorni, sei modelli, purge e baseline
  direction.py                 log-rendimento a 7 giorni, crescita e baseline
  rolling_evaluation.py        30/90 settimane congelate e metriche pooled
  return_decomposition.py      segno, ampiezza e composizione del rendimento
  return_decomposition_stats.py metriche, confronti e regole di evidenza
  return_decomposition_evaluation.py runner causale sulle 90 settimane WST
  return_decomposition_experiment.py replay da cache e artefatti verificabili
  return_stacking.py           meta-modelli causali sulle previsioni degli esperti
  return_stacking_evaluation.py ledger OOF e valutazione progressiva a 90 settimane
  return_stacking_stats.py     metriche, bootstrap e regole di evidenza dello stacking
  return_stacking_experiment.py replay cache-only e artefatti verificabili
  fourier_wavelet_features.py  preprocessing causale Fourier + Scattering
  fourier_wavelet_volatility_evaluation.py valutazione RV7 su 90 settimane
  fourier_wavelet_volatility_stats.py metriche, bootstrap e gate di robustezza
  fourier_wavelet_volatility_experiment.py replay cache-only e sei CSV verificati
  plots.py                     grafici Matplotlib condivisi
```

## Esperimento Wavelet Scattering su 90 settimane

Il confronto aggiuntivo usa 34 caratteristiche Wavelet Scattering causali e
mantiene invariati regressione logistica, Ridge, target a sette giorni e
baseline. I cinque gruppi confrontati sulle stesse settimane sono:
`tradizionali`, `trasformate` Fourier/Haar, `combinate`, `scattering` e
`scattering_fourier_haar`. Il protocollo principale è fissato a `BTCUSDT`,
candele giornaliere ed esattamente 90 settimane future storiche non
sovrapposte, divise in tre blocchi da 30.

I comandi seguenti riguardano esperimenti separati dall'app. Richiedono le
serie relative ai rispettivi periodi, non il solo campione allegato.
I comandi che operano senza rete richiedono anche il manifest generato dal
primo esperimento e le cache corrispondenti. I percorsi di output sono esempi.

L'esperimento può essere eseguito e salvato senza avviare Streamlit:

```python
from crypto_signal_lab import (
    DataRequest,
    run_wst_90_week_experiment,
    save_wst_experiment,
)

request = DataRequest(
    symbol="BTCUSDT",
    interval="1d",
    start_date="2020-01-01",
    end_date="2026-10-26",
    max_rows=20_000,
    use_cache=True,
)
run = run_wst_90_week_experiment(request, cache_dir="data/cache")
paths = save_wst_experiment(
    run,
    "output/repliche/2026-10-27-wavelet-scattering-90-weeks",
)
```

Vengono salvati dettaglio settimanale, riepilogo, metriche per blocco,
confronti appaiati, regole di evidenza e un manifest con date, hash dei dati,
versioni e configurazione Kymatio. Un vantaggio numerico della WST viene
definito robusto soltanto se supera tutte le soglie dichiarate nel protocollo;
anche un esito positivo resta una verifica storica e non implica prevedibilità
finanziaria futura.

## Fourier + Wavelet Scattering come preprocessing della volatilità

Questo esperimento verifica direttamente la domanda: **le informazioni estratte
da Fourier e dalla Wavelet Scattering migliorano un modello già alimentato con
caratteristiche OHLCV tradizionali?** Non usa Haar e non sceglie il modello dopo
avere osservato le 90 settimane finali.

Per ogni origine temporale vengono usate soltanto le 256 candele giornaliere già
concluse. Il preprocessing avviene in questo ordine:

1. dalla prima candela si calcola il log-rendimento apertura-chiusura; i
   successivi 255 rendimenti sono calcolati tra chiusure consecutive;
2. le 15 caratteristiche tradizionali descrivono volatilità, rendimenti, range,
   volume e autocorrelazione;
3. Fourier opera sul valore assoluto dei log-rendimenti, separatamente sulle
   ultime 32, 64, 128 e 256 osservazioni. Dopo rimozione della media e finestra
   di Hann, la `rFFT` monolaterale fornisce potenza dominante, potenza in tre
   bande, centroide ed entropia: 28 caratteristiche complessive;
4. la Wavelet Scattering di Morlet opera sui log-rendimenti firmati e produce 34
   caratteristiche causali: energia per scala, entropia, concentrazione,
   variazione recente dell'energia, coefficienti di primo ordine e interazioni
   principali di secondo ordine;
5. il gruppo completo concatena `15 + 28 + 34 = 77` caratteristiche prima del
   modello. Standardizzazione, scelta degli iperparametri e fitting usano sempre
   e soltanto la storia disponibile al cutoff.

Gli output sono distinti. Una Ridge stima numericamente la volatilità realizzata
dei sette giorni successivi, `sqrt(sum(r_future**2))`, dopo fitting sul suo
logaritmo e inversione con correzione di Duan. Una regressione logistica stima la
probabilità che quella volatilità superi la mediana calcolata causalmente sul
solo training disponibile. RMSE e Brier sono le metriche primarie.

Il replay usa la cache esatta `BTCUSDT`, intervallo `1d`, 3.221 candele dal
1 gennaio 2018 al 26 ottobre 2026. Le 90 settimane storiche di test vanno dal
4 febbraio 2025 al 26 ottobre 2026, sono consecutive e non sovrapposte e formano
tre blocchi fissi da 30. Il confronto principale è sempre il gruppo completo
contro le sole caratteristiche tradizionali. La robustezza richiede insieme:
90/90 settimane, miglioramento almeno del 2%, intervallo bootstrap del delta
interamente sotto zero, almeno due blocchi vinti su tre e superamento della
baseline ingenua. Il bootstrap circolare usa blocchi da quattro settimane,
5.000 repliche e seed `20261029`.

Il comando riproducibile non avvia Streamlit e non usa la rete:

```powershell
.\.venv\Scripts\python.exe -m crypto_signal_lab.fourier_wavelet_volatility_experiment `
  --reference-manifest output/repliche/2026-10-27-wavelet-scattering-90-weeks/manifest.json `
  --cache-dir data/cache `
  --output-dir output/repliche/2026-10-29-fourier-wavelet-volatility-90-weeks
```

La cartella finale contiene `detail`, `summary`, `calibration`, metriche dei tre
blocchi, confronti appaiati ed evidenza, oltre al manifest. Ogni CSV ha SHA-256 e
conteggio righe; la cartella viene pubblicata soltanto dopo una rilettura completa
e non viene mai sovrascritta.

### Esito del replay congelato del 29 ottobre 2026

Il risultato principale è negativo rispetto al modello tradizionale:

| Target | Completo | Tradizionale | Delta completo − tradizionale | Variazione relativa | IC bootstrap 95% | Blocchi vinti |
|---|---:|---:|---:|---:|---:|---:|
| Volatilità, RMSE | 0,028154 | 0,026568 | +0,001586 | −5,97% | [−0,000448; 0,003967] | 0/3 |
| Volatilità alta, Brier | 0,142998 | 0,122958 | +0,020040 | −16,30% | [0,006072; 0,034722] | 0/3 |

Una variazione relativa negativa indica un peggioramento, perché per entrambe le
metriche un valore minore è migliore. Il gruppo completo non raggiunge quindi
nessuno dei tre gate di efficacia rispetto alle feature tradizionali: non supera
la soglia del 2%, l'intervallo non è interamente favorevole e non vince almeno
due blocchi. I verdetti separati di regressione e classificazione sono entrambi
`nessun_miglioramento`.

Il gruppo completo supera invece le baseline ingenue, ma questo non dimostra
valore aggiunto delle trasformate. Per la regressione ottiene RMSE `0,028154`
contro `0,034795` della persistenza, un vantaggio del `19,08%` e 3 blocchi vinti.
Per la classificazione ottiene Brier `0,142998` contro `0,219907` della prevalenza
causale, un vantaggio del `34,97%` e 3 blocchi vinti. Il gate baseline passa in
entrambi i casi; fallisce il confronto più importante con le feature
tradizionali.

Le quattro ablazioni dichiarate prima del replay chiariscono dove si perde
accuratezza:

| Target | Confronto | Candidato | Riferimento | Delta | Variazione relativa | IC bootstrap 95% | Blocchi vinti |
|---|---|---:|---:|---:|---:|---:|---:|
| RMSE | tradizionali + Fourier vs tradizionali | 0,026733 | 0,026568 | +0,000165 | −0,62% | [−0,001548; 0,002030] | 1/3 |
| RMSE | tradizionali + Scattering vs tradizionali | 0,029915 | 0,026568 | +0,003347 | −12,60% | [0,001635; 0,005342] | 0/3 |
| RMSE | completo vs tradizionali + Fourier | 0,028154 | 0,026733 | +0,001421 | −5,32% | [−0,000763; 0,003772] | 0/3 |
| RMSE | completo vs tradizionali + Scattering | 0,028154 | 0,029915 | −0,001761 | +5,89% | [−0,003695; 0,000314] | 2/3 |
| Brier | tradizionali + Fourier vs tradizionali | 0,143858 | 0,122958 | +0,020900 | −17,00% | [0,007674; 0,034590] | 0/3 |
| Brier | tradizionali + Scattering vs tradizionali | 0,135968 | 0,122958 | +0,013010 | −10,58% | [−0,004472; 0,033178] | 1/3 |
| Brier | completo vs tradizionali + Fourier | 0,142998 | 0,143858 | −0,000860 | +0,60% | [−0,018770; 0,018518] | 1/3 |
| Brier | completo vs tradizionali + Scattering | 0,142998 | 0,135968 | +0,007030 | −5,17% | [−0,006342; 0,019645] | 0/3 |

L'unico vantaggio descrittivo non trascurabile è il completo rispetto al gruppo
Scattering nella regressione (`+5,89%`, 2 blocchi vinti), ma l'intervallo
attraversa lo zero. Inoltre entrambi restano peggiori del modello tradizionale.
Non è quindi un miglioramento robusto né una base per una previsione finanziaria.

Un verificatore indipendente, basato soltanto su libreria standard, NumPy e
pandas, ha ricalcolato dal `detail.csv` hash, righe, chiavi 90 settimane,
blocchi 30/30/30, RMSE, Brier, delta, bootstrap e gate. Il controllo è passato;
l'hash SHA-256 del manifest pubblicato è
`e439942c8e7ef07ffc57fd548d423f0f53ed52b11663ab164331b1a2a97c8f75`.

## Esperimento decomposto sul rendimento a sette giorni

Questo esperimento verifica se separare il rendimento futuro in **segno** e
**ampiezza** aggiunge informazione rispetto alla Ridge diretta già usata per la
direzione. Il target osservato rimane il log-rendimento firmato a sette giorni:

`r[t] = log(close[t+7] / close[t])`.

La regressione logistica stima `p = P(r[t] > 0)`; una Ridge distinta stima
`m = |r[t]|` dopo la trasformazione `log(m + 1e-12)` e l'inversa con correzione
di Duan. Le due composizioni predefinite sono:

- soft: `r_soft = (2p - 1) * m`;
- hard: `r_hard = +m` se `p >= 0.5`, altrimenti `-m`.

Il riferimento principale è una Ridge che stima direttamente il rendimento
firmato `r[t]` sulle **stesse feature, stesse origini e stesse partizioni**. I
cinque gruppi restano quelli dell'esperimento WST: tradizionali, Fourier/Haar,
combinati, scattering e scattering con Fourier/Haar. Non viene selezionato un
nuovo gruppo dopo aver visto i risultati.

Il replay è fissato allo stesso segmento reale `BTCUSDT` giornaliero e alle
stesse 90 settimane storiche, consecutive e non sovrapposte del manifest WST,
divise in tre blocchi da 30. Carica soltanto la cache esatta: simbolo, intervallo,
numero di righe, estremi UTC, hash del segmento, hash del CSV e tutti i cutoff
devono coincidere. In caso contrario l'esecuzione si ferma senza rete, fallback
o dati sintetici.

La metrica primaria è l'RMSE pooled del rendimento firmato. Il confronto
prestabilito è `scattering_fourier_haar / soft` contro la Ridge diretta dello
stesso gruppo. Sono inoltre riportati MAE, accuratezza del segno, Brier,
RMSE/MAE dell'ampiezza, correlazioni quando definite, tre blocchi da 30 e
confronto con la baseline a rendimento zero. Il bootstrap circolare usa blocchi
di quattro settimane, 5.000 repliche e seed fisso. Un miglioramento è chiamato
robusto soltanto se ha supporto completo, guadagno RMSE almeno del 2%, intervallo
bootstrap interamente favorevole, almeno due blocchi vinti e baseline zero
superata.

Il comando riproducibile, senza Streamlit e senza download, è:

```powershell
.\.venv\Scripts\python.exe -m crypto_signal_lab.return_decomposition_experiment `
  --reference-manifest output/repliche/2026-10-27-wavelet-scattering-90-weeks/manifest.json `
  --cache-dir data/cache `
  --output-dir output/repliche/2026-10-27-signed-return-decomposition-90-weeks
```

La directory finale viene creata soltanto dopo avere scritto e riletto cinque
CSV, verificato i rispettivi SHA-256 e completato il manifest. Se la directory
esiste già non viene sovrascritta. L'esperimento è una verifica storica
esplorativa: una probabilità o un errore migliore sulle 90 settimane non è una
garanzia di rendimento futuro né un consiglio finanziario.

### Esito del replay congelato del 27 ottobre 2026

Il replay sulla cache reale verificata ha prodotto 1.530 righe settimanali e
supporto completo di 90 settimane. Per il confronto primario
`scattering_fourier_haar`, la Ridge diretta ha ottenuto RMSE `0,055835`, mentre
la composizione soft ha ottenuto `0,057154` e quella hard `0,075995`. Il delta
soft meno diretta è quindi positivo (`0,001319`): rispetto alla Ridge diretta
la soft peggiora l'RMSE di circa il `2,36%`. La soft non supera neppure la
baseline a rendimento zero, il cui RMSE è `0,056072`.

L'intervallo bootstrap del delta è circa `[-0,003560; 0,005943]`, attraversa lo
zero, e la soft vince un solo blocco su tre. Il verdetto prestabilito è pertanto
`nessun_miglioramento`. La MAE soft (`0,045021`) è leggermente inferiore a
quella della Ridge diretta (`0,046362`), ma è una metrica secondaria e non cambia
il verdetto RMSE. Tutti questi valori sono stati ricalcolati indipendentemente
dal solo `detail.csv`; i cinque hash del manifest, le 90 settimane e i tre
blocchi da 30 sono risultati coerenti.

## Stacking causale delle previsioni

L'esperimento successivo verifica se sia possibile migliorare il rendimento
firmato a sette giorni combinando le **previsioni** di tre esperti, invece di
unire nuovamente tutte le loro caratteristiche. Gli esperti di base sono:

- caratteristiche tradizionali;
- coefficienti Fourier/Haar;
- Wavelet Scattering.

Per la regressione ciascun esperto produce una stima del log-rendimento firmato.
Una Ridge di secondo livello riceve soltanto queste tre stime. Per la direzione,
ciascun esperto produce `P(r > 0)` e una regressione logistica di secondo livello
combina le tre probabilità. Come controllo secondario viene calcolata anche la
media aritmetica dei tre esperti, priva di parametri appresi.

Il protocollo impedisce al meta-modello di vedere il futuro. Si costruisce un
ledger di 180 previsioni settimanali out-of-fold; le prime 90 costituiscono la
storia iniziale del meta-modello e le ultime 90 sono la coorte finale congelata.
Alla settimana `t`, Ridge e logistica vengono rifitte esclusivamente sulle righe
del ledger il cui rendimento futuro è già completamente osservabile entro
l'istante `t`. I loro iperparametri vengono scelti con un ulteriore split
cronologico 70/30 all'interno di quella sola storia. Non vi sono shuffle, previsioni
in-sample impiegate come feature o selezioni effettuate sulla coorte finale.

I riferimenti prestabiliti sono `scattering_fourier_haar/ridge_direct` per
l'RMSE del rendimento e `combinate/logistic_regression` per il Brier della
direzione. La robustezza richiede contemporaneamente 90 settimane comuni,
miglioramento relativo almeno del 2%, intervallo bootstrap del delta interamente
sotto zero, almeno due blocchi da 30 vinti e superamento della baseline ingenua.
Il bootstrap circolare usa blocchi di quattro settimane, 5.000 repliche e seed
`20261023`.

Il replay è eseguibile senza Streamlit e senza rete:

```powershell
.\.venv\Scripts\python.exe -m crypto_signal_lab.return_stacking_experiment `
  --reference-manifest output/repliche/2026-10-27-wavelet-scattering-90-weeks/manifest.json `
  --cache-dir data/cache `
  --output-dir output/repliche/2026-10-28-causal-return-stacking-90-weeks
```

### Esito del replay congelato del 28 ottobre 2026

Lo stacking **appreso non ha migliorato la previsione**. In regressione la Ridge
di stacking ha ottenuto RMSE `0,057075`, contro `0,055835` del riferimento
Fourier/Haar + Scattering e `0,056072` della baseline a rendimento zero. Il
peggioramento relativo rispetto al riferimento è circa `2,22%`; l'intervallo
bootstrap del delta è `[-0,004441; 0,006660]` e viene vinto un solo blocco su
tre. Il verdetto prestabilito è `nessun_miglioramento`.

Anche lo stacking logistico peggiora: Brier `0,260658`, contro `0,255764` del
riferimento combinato e `0,253813` della prevalenza storica causale. Il delta
rispetto al riferimento è `0,004894`, l'intervallo bootstrap è
`[-0,007934; 0,017331]` e viene vinto un solo blocco. Anche qui il verdetto è
`nessun_miglioramento`.

La media semplice dei tre esperti è un risultato secondario interessante ma non
conclusivo. In regressione raggiunge RMSE `0,054994`, circa `1,51%` meglio del
riferimento, e vince due blocchi su tre. Tuttavia il vantaggio resta sotto la
soglia fissata del 2% e il relativo intervallo bootstrap
`[-0,005287; 0,003194]` attraversa lo zero. Non è quindi corretto presentarlo
come un miglioramento robusto. Per la classificazione anche la media semplice
peggiora il riferimento, con Brier `0,257647`.

Il risultato suggerisce che i tre esperti sono parzialmente correlati e/o
individualmente deboli: non forniscono informazione complementare stabile
sufficiente. I pesi appresi risultano piccoli e la regolarizzazione selezionata
cambia sensibilmente nel tempo: aggiungere un meta-modello non crea informazione
predittiva assente nelle previsioni di base. È quindi un esito
negativo ma utile: sul segmento reale e sul protocollo fissato, né Fourier/Haar
né Scattering diventano più predittivi semplicemente combinandone le uscite.

## Ottimizzazione causale F1 della volatilità alta a sette giorni

Questo esperimento finale verifica se Fourier e/o Wavelet Scattering possano
produrre un classificatore della **volatilità alta nei sette giorni successivi**
con F1 pooled strettamente superiore al 78%. Il target non è stato modificato:
una settimana è positiva soltanto quando la volatilità realizzata supera la
mediana ricalcolata sui soli target maturi disponibili a quell'origine.

Il protocollo è stato fissato prima del replay:

- 180 origini settimanali consecutive dal 25 maggio 2023 al 29 ottobre 2026;
- sei blocchi esterni da 30 settimane;
- storia mobile massima di 1.095 giorni e validazione interna di 365 giorni con
  purge completo del target a sette giorni;
- candidati tradizionali + Fourier, tradizionali + Scattering e completi;
- regressione logistica pesata e boosting condizionale soltanto quando la
  migliore logistica interna non raggiungeva F1 0,78;
- selezione causale di gruppo, numero di feature, peso positivo, parametri e
  soglia probabilistica all'inizio di ogni blocco;
- rifit settimanale sui soli target maturi, senza tuning sulle 180 previsioni
  esterne.

Il replay usa esclusivamente la cache Binance Spot reale e verificata. Il loader
controlla manifest, sorgenti congelati, ledger precedenti, CSV del pannello,
cache NPZ e relativi SHA-256; non dispone di fallback di rete o ricostruzione.
Il comando è:

    python -m crypto_signal_lab.transform_f1_experiment \
      --input-root <repository-con-cache-verificata> \
      --output-dir output/transform-f1-2026-11-05

La generazione contiene esattamente sei CSV e un manifest. Non viene
sovrascritta e un tentativo interrotto non può essere addestrato nuovamente.

### Esito preregistrato del 5 novembre 2026

**Obiettivo non raggiunto.** Sulle 180 settimane esterne il modello trasformato
selezionato in ciascun blocco ha ottenuto:

| Metrica pooled | Valore | IC bootstrap circolare 95% |
|---|---:|---:|
| Precision | 0,430769 | [0,310333; 0,547619] |
| Recall | 0,400000 | [0,257125; 0,549296] |
| F1 | 0,414815 | [0,293578; 0,516129] |
| Balanced accuracy | 0,531818 | [0,460952; 0,600887] |
| Brier | 0,361749 | [0,315420; 0,410700] |
| ROC-AUC | 0,444286 | [0,358107; 0,533753] |

La matrice di confusione è TP=28, FP=37, TN=73, FN=42: erano presenti
70 settimane realmente positive e il modello ne ha previste 65. Il recall
migliora il precedente massimo trasformato di 0,214286, ma precisione e F1
non raggiungono le soglie dichiarate.

| Gate prestabilito | Esito |
|---|---:|
| F1 pooled > 0,78 | No |
| Precision > 0,50 | No |
| Recall > 0,214286 | Sì |
| Tutte le 180 origini causali e valutabili | Sì |
| Almeno 4 blocchi con F1 > 0,50 | No, 1/6 |

Le prestazioni esterne cambiano sensibilmente tra i blocchi:

| Blocco | TP | FP | TN | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 23 | 7 | 0,000000 | 0,000000 | 0,000000 |
| 2 | 0 | 0 | 16 | 14 | 0,000000 | 0,000000 | 0,000000 |
| 3 | 13 | 13 | 1 | 3 | 0,500000 | 0,812500 | 0,619048 |
| 4 | 10 | 20 | 0 | 0 | 0,333333 | 1,000000 | 0,500000 |
| 5 | 5 | 4 | 12 | 9 | 0,555556 | 0,357143 | 0,434783 |
| 6 | 0 | 0 | 21 | 9 | 0,000000 | 0,000000 | 0,000000 |

I vincitori interni non sono stabili: tre blocchi scelgono Scattering, due il
gruppo completo e uno Fourier; tre scelgono la logistica e tre il boosting.
Anche le soglie probabilistiche variano da 0,038605 a 0,996337. F1 interno
compreso tra circa 0,596 e 0,795 non si trasferisce quindi in modo affidabile
alle settimane esterne.

Tra le caratteristiche trasformate selezionate più regolarmente nei blocchi
Scattering compaiono energia sui periodi 2–4 e 4–8, entropia multiscala,
concentrazione HHI e coefficienti di primo e secondo ordine. Nel blocco Fourier
ricorrono potenza ed entropia sulle finestre 32, 64, 128 e 256. Nei due blocchi
completi tutte le 77 feature erano ammesse: questa presenza non equivale a
importanza causale e non ha prodotto stabilità esterna.

Un verificatore indipendente, basato soltanto su libreria standard, NumPy e
pandas, ha ricalcolato hash, conteggi, calendario 180/180, sei blocchi,
etichette, predizioni, matrice di confusione, metriche, 5.000 bootstrap circolari
e cinque gate. Il controllo è passato. SHA-256 del manifest:
8b41f0e73d07f70968a466dbff026b0a70f3199826c7e358c6dc31c6d1257e46.

I dati sono storici ed erano già disponibili al momento dell'esperimento.
L'esito non dimostra che le trasformate siano inutili per descrivere il segnale;
mostra invece che, in questo protocollo causale e con questo target, le feature
Fourier/Scattering non raggiungono una capacità classificativa sufficientemente
alta e stabile. Non vengono effettuate ulteriori espansioni post-hoc della
griglia dopo questo risultato.

## Scheda `Previsioni sperimentali`

L'app Streamlit riunisce in una sola scheda le stime correnti prodotte per la
coppia Binance selezionata:

- probabilità di alta volatilità nei sette giorni successivi;
- volatilità numerica prevista a sette giorni;
- probabilità di crescita del prezzo;
- variazione percentuale prevista a sette giorni.

La modalità automatica seleziona separatamente classificazione e regressione
in base alla metrica primaria media dei tre fold walk-forward. Perciò le quattro
stime possono usare gruppi differenti. La tabella di provenienza dichiara se il
modello usa caratteristiche tradizionali, Fourier + Haar oppure entrambe, e
mostra il confronto con la baseline.

Il selettore manuale serve soltanto a confrontare i tre gruppi. Non cambia il
criterio scientifico di selezione e non rende vincitore il gruppo scelto. Il
61,9% ottenuto nel migliore singolo blocco storico non viene utilizzato come
accuratezza attesa né come criterio live: la sua scelta sarebbe post-hoc.

Il grafico mostra probabilità ed endpoint stimati, non una traiettoria futura
giorno per giorno. Volatilità e direzione rimangono compiti distinti e nessuna
stima rappresenta una certezza o un consiglio finanziario.
