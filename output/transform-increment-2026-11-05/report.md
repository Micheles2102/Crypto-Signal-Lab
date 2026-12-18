# Incremento controllato di Fourier e Scattering

**Il vantaggio osservato in sviluppo non si ripete nelle 90 settimane storiche.** La miscela con Fourier ottiene RMSE 0,027046 e Brier 0,233432, contro 0,026795 e 0,232636 del controllo tradizionale: errori maggiori rispettivamente dello 0,94% e dello 0,34%. Nessun gruppo trasformato supera il criterio storico congiunto. Tutte le settimane storiche erano già state esaminate nel progetto: questo studio fornisce evidenza retrospettiva esplorativa, senza conferma indipendente.

[Tabella dei risultati](summary.csv)

## Domanda e dati

Lo studio misura quanto aggiungano le trasformate a una base tradizionale, mantenendo comuni learner, target, date, soglie e frequenza di aggiornamento. Riusa esclusivamente osservazioni reali BTCUSDT Binance e le feature già congelate; non introduce dati sintetici o nuovi download. Il target è `sqrt(sum(r²))` dei sette log-rendimenti giornalieri successivi, senza annualizzazione. Ogni ingresso deriva da una finestra causale di 256 giornate.

| Gruppo | Contenuto | Numero di feature |
|---|---|---:|
| Tradizionale | 15 indicatori tradizionali | 15 |
| Fourier | Tradizionali + 28 descrittori Fourier | 43 |
| Scattering | Tradizionali + 34 aggregati Scattering | 49 |
| Combinato | Tradizionali + Fourier + Scattering | 77 |

I 15 indicatori tradizionali comprendono volatilità passata, rendimento assoluto e range relativo a 1/3/7 giorni; variazioni logaritmiche del volume a 1/7 giorni; z-score del volume a 256 giorni; media, deviazione standard e autocorrelazione lag 1 dei rendimenti. I 28 Fourier descrivono la forma spettrale dei rendimenti assoluti a quattro scale, 32/64/128/256 giorni: frequenza e quota di potenza dominanti, tre bande, centroide ed entropia. La normalizzazione della potenza non conserva l'energia assoluta; questa rimane disponibile negli indicatori tradizionali. Scattering usa i 34 aggregati congelati, non la sequenza completa 16×30 del precedente Transformer.

## Disegno e selezione causale

Si confrontano due ricette fisse: Ridge su log-volatilità con correzione di smearing più regressione logistica; gradient boosting a istogrammi, poco profondo, su volatilità diretta più classificatore. Il target economico resta identico. Ridge seleziona alpha fra 0,1/1/10/100 e la logistica C fra 0,01/0,1/1/10. Il boosting usa learning rate 0,05, profondità massima 3, al massimo 7 foglie e almeno 60 osservazioni per foglia; il numero di iterazioni viene scelto sul periodo di validazione, entro 200 iterazioni. Seed: 20261105.

Per ogni origine si considerano 1095 giorni di storia recente. Gli ultimi 180 giorni costituiscono la validazione cronologica; si escludono dal training interno i target che non sono ancora maturi al suo confine. Dopo la scelta dei parametri si rifanno scaler e modelli su tutte le osservazioni mature precedenti all'origine, inclusa la validazione. Nei casi registrati: 909 righe di training interno, 174 di validazione e 1089 nel refit. La soglia di volatilità alta è la mediana dei target del training interno; rimane comune ai quattro gruppi e viene mantenuta durante il refit.

Per ogni gruppo aggiuntivo si sceglie sul solo passato una miscela `previsione = (1−w) × tradizionale + w × gruppo`, con `w` in 0/0,25/0,5/0,75/1. I pesi di regressione e classificazione sono separati; in caso di parità si preferisce il peso minore. Un peso zero seleziona soltanto il controllo e non rappresenta un beneficio delle trasformate. Sono conservate anche le previsioni senza miscela, indicate come *raw*.

Lo sviluppo comprende due periodi di 26 settimane, con inizio il 3 gennaio 2023 e il 2 gennaio 2024. La selezione minimizza la somma di RMSE e Brier, ciascuno normalizzato rispetto al miglior valore tradizionale di sviluppo. La ricetta selezionata è boosting con Fourier; anche il controllo tradizionale più forte secondo il criterio congiunto è boosting. La valutazione usa quindi lo stesso learner per tutti i gruppi e coincide con il confronto contro il controllo tradizionale selezionato in sviluppo. Non viene scelto un vincitore sulle settimane finali.

## Risultati di sviluppo

RMSE e Brier sono medie delle metriche dei due fold, per 52 settimane complessive. La tabella mostra le miscele; i risultati raw completi sono in `screen_summary.csv`.

| Ricetta | Gruppo | RMSE ↓ | Brier ↓ |
|---|---|---:|---:|
| Boosting | Tradizionale | 0,034205 | 0,211361 |
| Boosting | + Fourier | 0,029882 | 0,200649 |
| Boosting | + Scattering | 0,038919 | 0,222754 |
| Boosting | + Fourier + Scattering | 0,032511 | 0,233890 |
| Lineare | Tradizionale | 0,034317 | 0,214231 |
| Lineare | + Fourier | 0,031234 | 0,203551 |
| Lineare | + Scattering | 0,031453 | 0,214231 |
| Lineare | + Fourier + Scattering | 0,038103 | 0,201828 |

Fourier con boosting riduce l'RMSE del 12,64% e il Brier del 5,07% rispetto al tradizionale con lo stesso learner. È un risultato di selezione sullo sviluppo, non una stima indipendente della generalizzazione.

## Risultati sulle 90 settimane storiche

Le origini vanno dal 4 febbraio 2025 al 20 ottobre 2026. I sei blocchi consecutivi di 15 settimane hanno inizio il 4 febbraio, 20 maggio, 2 settembre e 16 dicembre 2025, poi il 31 marzo e 14 luglio 2026. Ogni blocco rifà il fit usando esclusivamente il passato disponibile. Le metriche seguenti sono calcolate sulle 90 settimane complessive, non come media degli RMSE dei blocchi.

| Gruppo boosting | RMSE raw ↓ | RMSE miscela ↓ | Brier raw ↓ | Brier miscela ↓ |
|---|---:|---:|---:|---:|
| Tradizionale | 0,026795 | 0,026795 | 0,232636 | 0,232636 |
| + Fourier | 0,028339 | 0,027046 | 0,237527 | 0,233432 |
| + Scattering | 0,029313 | 0,026990 | 0,265262 | 0,248796 |
| + Fourier + Scattering | 0,028704 | 0,027066 | 0,247974 | 0,234488 |

La miscela riduce il danno rispetto alle previsioni raw, ma nessun gruppo aggiuntivo riduce entrambe le metriche rispetto al controllo. Il bias medio, previsione meno realizzato, è +0,007792 per il controllo e +0,008974 per Fourier miscelato. La frequenza della classe alta è 30%; le probabilità medie sono rispettivamente 47,51% e 47,47%. La sovrastima resta quindi una limitazione comune: la sola media delle probabilità non esaurisce la valutazione della calibrazione.

### Incertezza appaiata

Si usa bootstrap circolare appaiato con blocchi di 13 settimane e 2000 ricampionamenti. Gli intervalli al 95% riguardano il delta *errore candidato − errore tradizionale*: valori negativi favoriscono il gruppo aggiuntivo. Le dipendenze temporali sono trattate a blocchi; gli intervalli restano descrittivi dopo l'esame precedente della storia e non correggono una ricerca ripetuta sullo stesso periodo.

| Miscela | Delta RMSE [IC 95%] | Delta Brier [IC 95%] | Blocchi vinti RMSE / Brier |
|---|---|---|---:|
| + Fourier | +0,000251 [−0,000150; +0,000860] | +0,000795 [−0,005878; +0,008755] | 0/6 · 1/6 |
| + Scattering | +0,000195 [−0,000222; +0,000789] | +0,016160 [+0,000615; +0,037758] | 1/6 · 0/6 |
| + Fourier + Scattering | +0,000271 [−0,000216; +0,000906] | +0,001851 [−0,000923; +0,005562] | 0/6 · 0/6 |

Il criterio storico richiede, per entrambe le metriche, miglioramento almeno del 2%, limite superiore dell'IC inferiore a zero e almeno quattro blocchi vinti su sei. Nessun gruppo lo soddisfa. Anche i confronti raw non superano il criterio. Per Fourier, gli intervalli attraversano zero: non sostengono un vantaggio e neppure una conclusione di equivalenza.

### Contributi selezionati sul passato

Ogni cella riporta `peso regressione / peso classificazione` del gruppo aggiuntivo. Il controllo ha sempre peso aggiuntivo zero.

| Blocco | + Fourier | + Scattering | + Fourier + Scattering |
|---|---:|---:|---:|
| 1 | 0,50 / 0 | 0,75 / 0,50 | 0,75 / 0 |
| 2 | 0,25 / 0,50 | 0,25 / 1 | 0,25 / 0,50 |
| 3 | 0 / 0 | 0 / 0 | 0 / 0 |
| 4 | 0 / 0 | 0 / 0 | 0 / 0 |
| 5 | 0 / 0,50 | 0 / 0 | 0 / 0,75 |
| 6 | 0 / 0 | 0 / 0,25 | 0 / 0 |

La regressione seleziona un contributo trasformato soltanto nei primi due blocchi per tutti i gruppi; nei quattro successivi torna al controllo. Per la classificazione i blocchi con contributo non nullo sono due per Fourier, tre per Scattering e due per il combinato.

## Costi registrati e decisioni di ricerca

Il registro riporta **40 bundle completi su un limite di 48**, senza tentativi falliti o interrotti registrati. Un bundle comprende selezione, due compiti e refit: non equivale a un singolo estimatore.

| Fase | Bundle | Fit di estimatori sklearn | Fit di scaler |
|---|---:|---:|---:|
| Sviluppo | 16 | 112 | 32 |
| Storico | 24 | 96 | 48 |
| Totale | 40 | 208 | 80 |

Le scelte adottate sono: correggere la distanza tra training e origine con storia recente e refit completo; isolare l'incremento delle feature mantenendo il learner comune; usare una miscela limitata che possa rifiutare le trasformate; conservare risultati raw, negativi e contributi nulli; congelare la selezione prima del replay. Lo studio non modifica il precedente Transformer né i suoi risultati e non implica che un'architettura Transformer sia stata migliorata.

## Limiti, identità e riproduzione

Le nuove soglie mediane e i sei aggiornamenti producono un problema di classificazione diverso da quello del precedente replay a tre blocchi. Anche la storia di training e il refit sono cambiati: i Brier dei due studi non sono direttamente confrontabili. Il miglioramento numerico rispetto a vecchi modelli non identifica da solo il valore delle trasformate; il confronto rilevante rimane quello interno con il nuovo controllo tradizionale.

Si usa un solo asset e un seed; finestre giornaliere e target settimanali in sviluppo/validazione presentano dipendenze temporali. I pesi e gli iperparametri condividono la stessa validazione interna e possono sovradattarsi a essa. La scelta di una ricetta sui fold di sviluppo non elimina il rischio di cambio di regime. Il mancato vantaggio in questa prova non dimostra che tutte le possibili trasformate siano inutili.

La [tabella riepilogativa](summary.csv) documenta le metriche del confronto. Le previsioni individuali e i registri completi di addestramento non sono inclusi.
