"""Interfaccia Streamlit del laboratorio didattico Fourier–Haar."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from crypto_signal_lab.analysis import sampling_summary, summarize_comparison
from crypto_signal_lab.app_helpers import (
    CUSTOM_SYMBOL_OPTION,
    AnalysisBundle,
    build_request,
    estimate_observations,
    round_numeric_columns,
    run_analysis,
)
from crypto_signal_lab.data import MarketDataError
from crypto_signal_lab.forecast import summarize_forecast, summarize_walk_forward
from crypto_signal_lab.prediction_dashboard import build_prediction_dashboard
from crypto_signal_lab.plots import (
    plot_compression,
    plot_direction_predictions,
    plot_direction_walk_forward,
    plot_forecast,
    plot_harmonic_components,
    plot_haar_multiscale,
    plot_overview,
    plot_peak_stability,
    plot_prediction_dashboard,
    plot_prepared_signal,
    plot_reconstructions,
    plot_rolling_evaluation,
    plot_spectrum,
    plot_volatility_metric_comparison,
    plot_volatility_predictions,
    plot_volatility_walk_forward,
    plot_walk_forward,
)
from crypto_signal_lab.transforms import fourier_components

import matplotlib.pyplot as plt


PRESET_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BTCEUR", "ETHEUR"]
TAB_NAMES = [
    "Panoramica",
    "Segnale",
    "Fourier",
    "Haar",
    "Confronto",
    "Previsioni sperimentali",
    "Volatilità",
    "Direzione",
]


st.set_page_config(
    page_title="Crypto Signal Lab",
    page_icon="〽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .hero {
        padding: 1.35rem 1.55rem;
        border: 1px solid rgba(45, 212, 191, .28);
        border-radius: 18px;
        background: linear-gradient(120deg, rgba(15,42,51,.94), rgba(9,35,45,.78));
        box-shadow: 0 16px 42px rgba(0,0,0,.18);
        margin-bottom: 1rem;
      }
      .hero-kicker { color: #5EEAD4; letter-spacing: .12em; font-size: .78rem; font-weight: 750; }
      .hero h1 { margin: .25rem 0 .35rem; font-size: clamp(2rem, 5vw, 3.45rem); }
      .hero p { color: #B9D8D7; max-width: 880px; margin-bottom: 0; }
      .concept-card {
        padding: .9rem 1rem; border-left: 4px solid #F59E0B;
        background: rgba(245,158,11,.08); border-radius: 6px 14px 14px 6px;
        margin: .65rem 0 1rem;
      }
      .stDataFrame { border-radius: 12px; overflow: hidden; }
      div[data-testid="stMetric"] { border: 1px solid rgba(45,212,191,.18); padding: .65rem; border-radius: 13px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _show_figure(figure: plt.Figure) -> None:
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def _concept(text: str) -> None:
    st.markdown(f'<div class="concept-card">{text}</div>', unsafe_allow_html=True)


def _format_timestamp(value: object) -> str:
    if value is None:
        return "—"
    return str(value)


def _render_overview(bundle: AnalysisBundle) -> None:
    segment = bundle.continuity.segment
    metadata = bundle.metadata
    quote_asset = metadata.get("quote_asset") or "quote asset"
    metrics = st.columns(4)
    metrics[0].metric("Coppia", bundle.request.symbol)
    metrics[1].metric("Campioni continui", f"{len(segment):,}".replace(",", "."))
    metrics[2].metric(
        f"Ultima chiusura ({quote_asset})", f"{float(segment['close'].iloc[-1]):,.6g}"
    )
    metrics[3].metric("Ultima candela chiusa", _format_timestamp(segment["open_time"].iloc[-1]))

    source = "cache verificata" if metadata.get("loaded_from_cache") else "API Binance Spot"
    st.success(
        f"Fonte: {source}. Download UTC: {_format_timestamp(metadata.get('retrieved_at_utc'))}. "
        "Nessuna osservazione è stata inventata o interpolata."
    )
    if metadata.get("api_warning"):
        st.warning(f"API non disponibile; è stata usata la cache esatta: {metadata['api_warning']}")
    if bundle.continuity.gaps.empty:
        st.info("La serie richiesta è regolare: non sono stati rilevati gap temporali.")
    else:
        st.warning(
            f"Sono stati rilevati {len(bundle.continuity.gaps)} gap. L'analisi usa soltanto "
            "il segmento continuo più recente, senza interpolazione."
        )
        st.dataframe(bundle.continuity.gaps, width="stretch")

    _show_figure(plot_overview(segment))
    st.caption("Ultime candele chiuse restituite dalla fonte")
    st.dataframe(
        bundle.frame[["open_time", "open", "high", "low", "close", "volume"]].tail(12),
        width="stretch",
    )


def _render_signal(bundle: AnalysisBundle) -> None:
    prepared = bundle.prepared
    sampling = sampling_summary(bundle.request.interval)
    left, middle, right = st.columns(3)
    left.metric("Passo di campionamento", f"{sampling['passo_ore']:g} ore")
    middle.metric(
        "Frequenza di Nyquist", f"{sampling['frequenza_nyquist_cicli_giorno']:.4g} cicli/giorno"
    )
    right.metric("Campioni", f"{len(prepared.frame):,}".replace(",", "."))
    st.write(
        f"Il blocco analizzato va da **{prepared.frame['open_time'].iloc[0]}** a "
        f"**{prepared.frame['open_time'].iloc[-1]}**. Sono gli ultimi campioni reali del "
        "segmento continuo: non viene aggiunto padding."
    )
    _show_figure(plot_prepared_signal(prepared.frame["open_time"], prepared.standardized))


def _render_fourier(bundle: AnalysisBundle) -> None:
    peaks = bundle.peaks
    spectrum = bundle.spectrum
    columns = [
        "bin",
        "periodo_campioni",
        "periodo_giorni",
        "potenza",
        "potenza_relativa_percentuale",
        "cicli_nella_finestra",
    ]
    st.dataframe(peaks[columns].round(5), width="stretch")
    _show_figure(plot_spectrum(spectrum, peaks))
    top = peaks.head(3)
    bins = top["bin"].astype(int).tolist()
    components = fourier_components(bundle.prepared.standardized, bins)
    periods = dict(zip(top["bin"].astype(int), top["periodo_giorni"]))
    _show_figure(
        plot_harmonic_components(bundle.prepared.frame["open_time"], components, periods)
    )
    st.caption(
        "Lo spettro misura l'intensità dopo la finestra Hann; questi contributi sono invece "
        "ricostruiti sul segnale originale non finestrato."
    )

    st.subheader("Stabilità nelle sottofinestre")
    if bundle.stability.empty:
        st.warning(
            "Stabilità non valutabile: nessuno dei periodi candidati completa almeno due cicli "
            "nelle tre sottofinestre. L'analisi Haar e i backtest restano comunque disponibili."
        )
    else:
        st.dataframe(bundle.stability, width="stretch")
    _show_figure(plot_peak_stability(bundle.stability))


def _render_haar(bundle: AnalysisBundle) -> None:
    st.write(
        "Haar confronta medie e differenze a scale crescenti. Diversamente da una sinusoide "
        "globale, ogni coefficiente di dettaglio è associato anche a un intervallo temporale."
    )
    st.subheader("Energia per scala")
    st.dataframe(bundle.haar_energy.round(5), width="stretch")
    figures = plot_haar_multiscale(
        bundle.prepared.frame["open_time"],
        bundle.prepared.standardized,
        bundle.haar_coefficients,
    )
    for figure in figures:
        _show_figure(figure)
    detail_energy = bundle.haar_energy[bundle.haar_energy["componente"] == "dettaglio"]
    dominant = detail_energy.sort_values("energia_percentuale", ascending=False).iloc[0]
    _concept(
        f"<b>Risultato corrente:</b> la scala di dettaglio con più energia è il livello "
        f"{int(dominant['livello'])}, pari a {int(dominant['scala_campioni'])} campioni, "
        f"con il {float(dominant['energia_percentuale']):.2f}% dell'energia."
    )
    st.subheader("Coefficienti locali più intensi")
    st.dataframe(bundle.haar_regions, width="stretch")


def _render_comparison(bundle: AnalysisBundle) -> None:
    st.dataframe(bundle.comparison.round(6), width="stretch")
    st.info(summarize_comparison(bundle.comparison))
    _show_figure(plot_compression(bundle.comparison))
    _show_figure(
        plot_reconstructions(
            bundle.prepared.frame["open_time"],
            bundle.prepared.standardized,
            bundle.reconstructions,
            budget=0.10,
        )
    )


def _prediction_metric_value(item) -> str:
    if item.status != "ok" or item.value is None or not np.isfinite(item.value):
        return "Non valutabile"
    if item.unit == "probability":
        return f"{item.value:.1%}"
    if item.unit == "return":
        return f"{100 * item.value:+.2f}%"
    return f"{item.value:.6g}"


def _render_predictions(bundle: AnalysisBundle) -> None:
    if bundle.volatility is None or bundle.direction is None:
        messages = [bundle.volatility_message, bundle.direction_message]
        reason = next((message for message in messages if message), "Dati insufficienti per le stime a sette giorni.")
        st.info(f"Previsioni sperimentali non disponibili: {reason}")
        return

    option_to_group = {
        "Automatico (migliore media walk-forward)": None,
        "Tradizionali": "tradizionali",
        "Fourier + Haar": "trasformate",
        "Tradizionali + Fourier + Haar": "combinate",
    }
    selected_option = st.selectbox(
        "Modello da visualizzare",
        list(option_to_group),
        key="prediction_dashboard_group",
    )
    requested_group = option_to_group[selected_option]
    dashboard = build_prediction_dashboard(
        bundle.volatility.current_forecast,
        bundle.volatility.walk_forward_summary,
        bundle.direction.current_forecast,
        bundle.direction.walk_forward_summary,
        requested_group=requested_group,
    )
    items = dashboard.by_key()

    st.write(
        "Questa scheda riunisce le stime sperimentali per i **sette giorni successivi**. "
        "Volatilità indica l'intensità del movimento; direzione e rendimento indicano invece "
        "il possibile verso e l'ampiezza finale. Non viene costruita una traiettoria giornaliera futura."
    )
    if dashboard.mode == "automatico":
        st.info(
            "Modalità automatica: ogni compito usa indipendentemente il gruppo con la migliore "
            "metrica primaria media nei tre fold walk-forward. Classificazione e regressione "
            "possono quindi usare caratteristiche differenti."
        )
    else:
        st.warning(
            f"Confronto manuale: sono mostrate le stime del gruppo **{selected_option}**. "
            "Questa scelta non lo rende il modello migliore."
        )

    segment = bundle.continuity.segment
    st.caption(
        f"{bundle.request.symbol} · intervallo {bundle.request.interval} · ultima candela conclusa: "
        f"{segment['open_time'].iloc[-1]}"
    )

    columns = st.columns(4)
    ordered_keys = (
        "volatility_classification",
        "volatility_regression",
        "direction_classification",
        "direction_regression",
    )
    for column, key in zip(columns, ordered_keys):
        item = items[key]
        column.metric(item.label, _prediction_metric_value(item))

    _show_figure(plot_prediction_dashboard(dashboard))

    periods = []
    for domain, key in (("Volatilità", "volatility_classification"), ("Direzione", "direction_classification")):
        item = items[key]
        periods.append(
            {
                "Dominio": domain,
                "Inizio futuro UTC": item.future_start_time,
                "Fine futura UTC (esclusiva)": item.future_end_time,
            }
        )
    st.dataframe(pd.DataFrame(periods), width="stretch", hide_index=True)

    provenance = []
    for key in ordered_keys:
        item = items[key]
        provenance.append(
            {
                "Stima": item.label,
                "Gruppo": item.group_label,
                "Trasformazioni/caratteristiche": item.features,
                "Modello": item.model,
                "Metrica walk-forward": item.primary_metric.upper(),
                "Punteggio medio": item.primary_score,
                "Baseline": item.baseline_group,
                "Punteggio baseline": item.baseline_score,
                "Supera la baseline": item.beats_baseline,
                "Stato": item.status,
            }
        )
    st.subheader("Modelli e trasformazioni utilizzati")
    st.dataframe(pd.DataFrame(provenance), width="stretch", hide_index=True)
    st.caption(
        "Le caratteristiche trasformate disponibili in questa applicazione sono Fourier e Haar. "
        "Il valore del miglior singolo blocco storico non viene usato per scegliere la previsione: "
        "la scelta automatica considera la media walk-forward. Le stime non sono certezze né consigli finanziari."
    )


def _render_volatility(bundle: AnalysisBundle) -> None:
    result = bundle.volatility
    if result is None:
        st.info(bundle.volatility_message or "Analisi di volatilità non disponibile per questa richiesta.")
        return

    _concept(
        "<b>Obiettivo:</b> stimare la volatilità realizzata nei sette giorni successivi, "
        "non il prezzo o la sua direzione. Volatilità alta significa movimento più intenso, "
        "che può essere crescente o decrescente."
    )
    st.write(
        f"Finestra passata: **{result.window_size} candele concluse**. "
        f"Orizzonte: **7 giorni**, H = **{result.horizon_steps} candele** "
        f"con intervallo **{result.interval}**. Righe supervisionate: **{result.supervised_rows}**. "
        "Il target è la radice della somma dei quadrati dei log-rendimenti futuri, "
        "senza annualizzazione."
    )
    segment = bundle.continuity.segment
    source = "cache verificata" if bundle.metadata.get("loaded_from_cache") else "API Binance Spot"
    st.caption(
        f"{bundle.request.symbol} · {result.interval} · fonte: {source} · "
        f"segmento UTC: {segment['open_time'].iloc[0]} — {segment['open_time'].iloc[-1]} · "
        f"ultima candela chiusa: {segment['open_time'].iloc[-1]}"
    )

    holdout = result.holdout
    st.subheader("Split cronologico e purge")
    st.write(
        "Training 70%, validazione 15%, test 15%, senza shuffle. "
        f"Il purge elimina le righe il cui target di {result.horizon_steps} candele "
        "raggiunge il blocco successivo. Soglia e scaler non usano il test; "
        "C della logistica e alpha della Ridge sono scelti sulla validazione, poi i modelli sono ristimati su training e "
        "validazione ammessi."
    )
    boundaries = holdout.split.boundaries
    split = boundaries[[
        "partition", "feature_start_time", "feature_end_time", "target_end_time",
        "next_feature_time", "candidate_rows", "kept_rows", "purged_rows",
    ]].copy()
    times = segment["open_time"].reset_index(drop=True)
    for edge, position in (("purge_start_time", 0), ("purge_end_time", -1)):
        split[edge] = [
            times.iloc[result.window_size - 1 + indices[position]] if indices else pd.NaT
            for indices in boundaries["purged_indices"]
        ]
    st.dataframe(split, width="stretch", hide_index=True)
    st.caption(
        "Le date sono UTC e riferite alla fine informativa della finestra (open_time "
        "dell'ultima candela chiusa). target_end_time indica la fine del target osservato."
    )

    st.subheader("Metriche sul test")
    st.write(
        f"Volatilità alta: target sopra la mediana del solo training ({holdout.threshold:.6g}). "
        "Brier score e RMSE sono le metriche primarie: più bassi sono migliori. "
        "Balanced accuracy, precision, recall, F1 e ROC-AUC misurano la classificazione; "
        "MAE e RMSE l'errore numerico. R² può essere negativo; valori non valutabili "
        "restano mancanti con il relativo stato."
    )
    st.dataframe(holdout.classification_metrics, width="stretch", hide_index=True)
    st.dataframe(holdout.regression_metrics, width="stretch", hide_index=True)
    _show_figure(plot_volatility_metric_comparison(holdout.classification_metrics, holdout.regression_metrics))
    _show_figure(plot_volatility_predictions(holdout.predictions))

    st.subheader("Walk-forward su tre periodi")
    st.write(
        "Il controllo ripete la previsione su tre blocchi temporali consecutivi, con una "
        "**storia crescente**. "
        "Nel **fold 1** il modello usa soltanto la storia precedente al primo blocco e "
        "viene verificato sul blocco successivo. Nel **fold 2** la storia cresce e include "
        "anche il periodo già trascorso prima del secondo test. Nel **fold 3** la storia "
        "cresce ancora e il modello affronta l'ultimo blocco. In nessun fold vengono usati "
        "dati successivi al periodo da prevedere."
    )
    st.write(
        "Prima di ogni fold vengono rifatti purge, scaler e selezione degli iperparametri. "
        "La **media** indica la prestazione media nei tre periodi; la **deviazione standard** "
        "indica quanto il risultato cambia da un periodo all'altro. Una deviazione bassa "
        "indica maggiore stabilità. La classificazione viene scelta con il **Brier** medio, "
        "la regressione con l'**RMSE** medio: entrambi sono migliori quando più bassi. "
        "Il confronto richiede tutti e tre i fold validi per modello e baseline."
    )
    st.dataframe(result.walk_forward_summary, width="stretch", hide_index=True)
    _show_figure(plot_volatility_walk_forward(result.walk_forward_summary))

    st.subheader("Stima corrente sperimentale")
    current = result.current_forecast
    if current.empty:
        st.info("Stima corrente non disponibile")
    else:
        st.write(
            f"Ultima finestra disponibile: **{current['feature_time'].iloc[0]}**. "
            f"Periodo futuro coperto (UTC): **{current['future_start_time'].iloc[0]}** — "
            f"**{current['future_end_time'].iloc[0]}** (fine esclusiva). La stima usa tutta "
            "la storia etichettata disponibile, senza osservazioni future."
        )
        selected = current[current["selected_classification"].eq(True)]
        row = selected.iloc[0] if len(selected) == 1 else None
        probability = float(row["probability"]) if row is not None else np.nan
        scores_valid = row is not None and np.isfinite([
            row["selected_classification_score"],
            row["baseline_classification_score"],
        ]).all()
        valid = (
            row is not None
            and row["comparison_classification_status"] == "ok"
            and row["classification_status"] == "ok"
            and scores_valid
            and np.isfinite(probability)
            and 0 <= probability <= 1
        )
        st.metric(
            "Probabilità di volatilità alta",
            f"{probability:.1%}" if valid else "Non valutabile",
        )
        if not valid:
            st.warning(
                "Stima corrente di classificazione non valutabile: selezione, confronto "
                "o probabilità non disponibili."
            )
        else:
            st.write(
                f"Gruppo selezionato per la **classificazione: {row['group']}**. "
                f"Brier medio walk-forward: **{row['selected_classification_score']:.6g}**; "
                f"migliore baseline: **{row['baseline_classification_score']:.6g}**."
            )
            if not row["supera_baseline_classificazione"]:
                st.warning(
                    "Per la classificazione non è stata dimostrata capacità predittiva aggiuntiva "
                    "rispetto alla baseline nelle metriche primarie fuori campione."
                )
            else:
                st.info(
                    "Per la classificazione il gruppo selezionato supera la baseline nel "
                    "confronto storico walk-forward."
                )
        st.caption(
            "Una probabilità di volatilità alta indica la possibilità di movimenti più "
            "intensi della soglia storica, non crescita o diminuzione del prezzo. La stima "
            "non garantisce risultati futuri e non è un consiglio finanziario."
        )


def _direction_table(table: pd.DataFrame) -> None:
    """Mostra missing come celle vuote, mai come NaN/Inf; non muta il bundle."""
    clean = table.replace([np.inf, -np.inf], np.nan).copy()
    for name in clean.columns:
        if clean[name].isna().any():
            clean[name] = clean[name].astype(object).where(clean[name].notna(), None)
    st.dataframe(clean, width="stretch", hide_index=True)


def _render_direction(bundle: AnalysisBundle) -> None:
    result = bundle.direction
    if result is None:
        st.info(bundle.direction_message or "Analisi di direzione non disponibile per questa richiesta.")
        return

    _concept(
        "<b>Obiettivo:</b> stimare il log-rendimento futuro <code>log(P[t+H]/P[t])</code> "
        "e la probabilità di crescita del prezzo nei prossimi sette giorni. Crescita significa "
        "rendimento <b>strettamente positivo</b>; zero e rendimenti negativi sono non crescita. "
        "Direzione e volatilità sono compiti separati: intensità e segno del movimento non coincidono."
    )
    st.write(
        f"Finestra passata: **{result.window_size} candele concluse**. Orizzonte: **7 giorni**, "
        f"H = **{result.horizon_steps} candele** con intervallo **{result.interval}**. "
        f"Righe supervisionate: **{result.supervised_rows}**. Si confrontano gli stessi algoritmi: "
        "regressione logistica per la probabilità di crescita e regressione Ridge per il "
        "log-rendimento firmato, con caratteristiche tradizionali, trasformate Fourier/Haar e combinate."
    )
    segment = bundle.continuity.segment
    source = "cache verificata" if bundle.metadata.get("loaded_from_cache") else "API Binance Spot"
    st.caption(
        f"{bundle.request.symbol} · fonte: {source} · segmento continuo UTC: "
        f"{segment['open_time'].iloc[0]} — {segment['open_time'].iloc[-1]}. "
        "Stesso download e stesso segmento delle altre analisi."
    )
    holdout = result.holdout
    st.subheader("Split cronologico e purge")
    st.write(
        "Training 70%, validazione 15%, test 15%, senza shuffle. "
        f"Il purge esclude i target di {result.horizon_steps} candele che raggiungono il blocco successivo. "
        "Scaler e modelli vedono solo il passato; C della logistica e alpha della Ridge sono scelti sulla validazione, poi il refit usa "
        "training e validazione ammessi. Il test non partecipa alla selezione o all'addestramento. "
        "Il confronto storico walk-forward successivo usa i propri tre test e sceglie il gruppo "
        "che fornisce la stima corrente sperimentale. Perciò l'holdout non è un test finale indipendente "
        "del gruppo scelto dal walk-forward."
    )
    boundaries = holdout.split.boundaries.drop(
        columns=["candidate_indices", "kept_indices", "purged_indices"], errors="ignore",
    )
    _direction_table(boundaries)
    st.caption("Date in UTC; feature_time si riferisce all'ultima candela conclusa della finestra passata.")

    st.subheader("Metriche sul test")
    st.write(
        "Brier e RMSE sono le metriche primarie: più bassi sono migliori. Balanced accuracy, "
        "precision, recall, F1 e ROC-AUC valutano la crescita; MAE, R² e accuratezza del segno "
        "valutano il rendimento. R² può essere negativo; metriche non valutabili restano mancanti "
        "con il relativo stato. Baseline: prevalenza del training, rendimento zero e rendimento medio "
        "del training. La migliore baseline regressiva è usata nel confronto primario walk-forward."
    )
    _direction_table(holdout.classification_metrics)
    _direction_table(holdout.regression_metrics)
    _show_figure(plot_direction_predictions(holdout.predictions))

    st.subheader("Walk-forward su tre periodi")
    st.write(
        "Il controllo usa tre blocchi temporali consecutivi, cioè **tre fold**, con una "
        "**storia crescente**. Nel **fold 1** il modello viene "
        "addestrato soltanto sulla storia precedente e verificato sul primo blocco futuro. "
        "Nel **fold 2** la storia cresce includendo il periodo ormai trascorso, poi il modello "
        "viene verificato sul secondo blocco. Nel **fold 3** la storia cresce ancora e viene "
        "verificato l'ultimo blocco. Nessun fold può utilizzare dati successivi al proprio test."
    )
    st.write(
        "Purge, scaler e iperparametri vengono ricalcolati prima di ogni fold. La **media** "
        "riassume la prestazione sui tre periodi, mentre la **deviazione standard** mostra "
        "quanto il risultato è stabile nel tempo. La probabilità di crescita viene confrontata "
        "con il **Brier** medio; il rendimento numerico con l'**RMSE** medio. Più bassi sono "
        "migliori. Gruppo e baseline devono avere tutti e tre i fold validi."
    )
    _direction_table(result.walk_forward_summary)
    _direction_table(result.walk_forward_metrics)
    _show_figure(plot_direction_walk_forward(result.walk_forward_summary))

    st.subheader("Stima corrente sperimentale")
    current = result.current_forecast
    if current.empty:
        st.info("Stima corrente non disponibile")
    else:
        st.write(
            f"Ultima finestra disponibile: **{current['feature_time'].iloc[0]}**. "
            f"Periodo futuro coperto (UTC): **{current['future_start_time'].iloc[0]}** — "
            f"**{current['future_end_time'].iloc[0]}** (fine esclusiva). "
            "Il refit corrente usa tutta la storia etichettata disponibile, non il futuro."
        )
        selected = current[current["selected_classification"].eq(True)]
        row = selected.iloc[0] if len(selected) == 1 else None
        comparable = row is not None and row["comparison_classification_status"] == "ok"
        if comparable:
            comparable = (
                pd.notna(row["baseline_classification_group"])
                and np.isfinite([
                    row["selected_classification_score"],
                    row["baseline_classification_score"],
                ]).all()
            )
        probability = float(row["probability"]) if row is not None else np.nan
        valid = (
            comparable
            and row["classification_status"] == "ok"
            and np.isfinite(probability)
            and 0 <= probability <= 1
        )
        st.metric("Probabilità di crescita", f"{probability:.1%}" if valid else "Non valutabile")
        if not valid:
            st.warning(
                "Stima corrente di classificazione non valutabile: selezione, confronto "
                "o probabilità non disponibili."
            )
        st.caption(
            "La probabilità di crescita indica la possibilità che il prezzo finale sia "
            "superiore a quello iniziale dopo sette giorni; non è una direzione certa e "
            "non garantisce risultati futuri."
        )


def _render_rolling_evaluation(bundle: AnalysisBundle) -> None:
    result = bundle.rolling_evaluation
    if result is None:
        st.info(
            bundle.rolling_evaluation_message
            or "Verifica su 30 settimane non disponibile per questa richiesta."
        )
        return

    _concept(
        "<b>Verifica pseudo-live:</b> ogni previsione viene congelata prima di osservare "
        "la settimana successiva. I 30 periodi futuri sono settimane non sovrapposte; "
        "in ciascuno si misurano sia la volatilità sia la direzione realmente osservate."
    )
    st.write(
        "Per ogni scadenza il modello usa soltanto le candele precedenti, ricalcola le "
        "caratteristiche e produce le stime dei tre gruppi: tradizionali, sole trasformate "
        "Fourier/Haar e caratteristiche combinate. Le settimane di test non si sovrappongono, "
        "mentre le storie di addestramento si sovrappongono e crescono nel tempo: i 30 errori "
        "sono quindi prove cronologiche distinte, ma non 30 esperimenti indipendenti."
    )

    feature_summary = result.summary[
        result.summary["group"].isin(("tradizionali", "trasformate", "combinate"))
    ]

    def support(domain: str) -> str:
        task_support = []
        for task in ("classificazione", "regressione"):
            values = feature_summary.loc[
                feature_summary["domain"].eq(domain)
                & feature_summary["task"].eq(task),
                "common_weeks",
            ]
            task_support.append(int(values.min()) if len(values) else 0)
        common = min(task_support)
        return f"{common}/{result.weeks}"

    metrics = st.columns(4)
    metrics[0].metric("Settimane di test", str(result.weeks))
    metrics[1].metric("Orizzonte", f"{result.horizon_steps} candele")
    metrics[2].metric("Supporto volatilità", support("volatilita"))
    metrics[3].metric("Supporto direzione", support("direzione"))

    st.subheader("Risultati aggregati")
    st.write(
        "Brier valuta le probabilità: è la media dell'errore quadratico fra probabilità "
        "prevista ed evento osservato. RMSE misura l'errore delle stime numeriche; entrambi "
        "sono migliori quando più bassi. Il confronto usa solo le settimane comuni e conserva "
        "anche baseline semplici, così un modello complesso non viene premiato senza un riferimento."
    )
    _direction_table(result.summary)
    _show_figure(plot_rolling_evaluation(result.summary))

    st.subheader("Dettaglio delle previsioni congelate")
    st.write(
        "Ogni riga riporta il cutoff, l'intervallo futuro escluso dall'addestramento, la stima "
        "e il valore poi osservato. future_end_exclusive è la fine UTC non inclusa della settimana."
    )
    _direction_table(result.detail)

    st.caption(
        "Il rango fra i tre gruppi è un riepilogo post-hoc delle stesse 30 settimane: descrive "
        "chi ha avuto l'errore minore in questo campione, non è un nuovo test indipendente. "
        "Un risultato migliore delle baseline indica utilità storica in questa verifica, ma non "
        "garantisce che volatilità o direzione future vengano previste correttamente."
    )


def _render_robustness(bundle: AnalysisBundle) -> None:
    result = bundle.backtest
    segment = bundle.continuity.segment
    train_end, validation_end = result.train_end, result.validation_end
    split = pd.DataFrame(
        {
            "Partizione": ["Training 70%", "Validazione 15%", "Test 15%"],
            "Inizio": [segment["open_time"].iloc[0], segment["open_time"].iloc[train_end], segment["open_time"].iloc[validation_end]],
            "Fine": [segment["open_time"].iloc[train_end - 1], segment["open_time"].iloc[validation_end - 1], segment["open_time"].iloc[-1]],
            "Campioni": [train_end, validation_end - train_end, len(segment) - validation_end],
        }
    )
    st.dataframe(split, width="stretch")
    st.subheader("Selezione sulla validazione")
    st.dataframe(result.validation.round(6), width="stretch")
    if result.effective_harmonics:
        selected = pd.DataFrame(
            {
                "frequenza_cicli_per_campione": result.selected_frequencies,
                "periodo_campioni": result.selected_periods_samples,
            }
        )
        st.dataframe(selected.round(6), width="stretch")
    else:
        st.info("La validazione ha scelto K=0: nessuna armonica è stata aggiunta al trend log-lineare.")
    st.subheader("Metriche sul test")
    st.dataframe(result.metrics.round(6), width="stretch")
    st.info(summarize_forecast(result))
    _show_figure(plot_forecast(segment, result.predictions, result.validation_end))
    _concept(
        "<b>Che cosa misura:</b> è un backtest multi-step a origine fissa. Il modello viene "
        "stimato una volta prima del test e non si aggiorna dopo ogni candela. MAE e RMSE sono "
        "nella valuta quotata; sMAPE è percentuale e aiuta il confronto fra scale diverse."
    )

    st.subheader("Walk-forward su tre periodi")
    if bundle.walk_forward is None:
        st.warning(
            "Il segmento contiene meno di 256 campioni: il backtest singolo resta valido, "
            "ma tre test del 10% sarebbero troppo corti per un controllo robusto."
        )
        return
    walk = bundle.walk_forward
    st.dataframe(walk.selections, width="stretch")
    st.dataframe(round_numeric_columns(walk.fold_metrics, 6), width="stretch")
    st.dataframe(walk.aggregate_metrics.round(6), width="stretch")
    st.info(summarize_walk_forward(walk))
    _show_figure(plot_walk_forward(walk.fold_metrics, walk.aggregate_metrics))


st.title("Crypto Signal Lab")
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">LABORATORIO DI ELABORAZIONE DEI SEGNALI</div>
      <h1>Fourier × Haar sui mercati crypto</h1>
      <p>Analizza candele Binance Spot reali con trasformata discreta di Fourier e Haar.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Configura l’analisi")
    with st.form("analysis_form"):
        preset = st.selectbox(
            "Coppia Binance Spot",
            [*PRESET_SYMBOLS, CUSTOM_SYMBOL_OPTION],
            index=0,
        )
        custom_symbol = st.text_input(
            "Coppia personalizzata",
            placeholder="es. ADABTC",
            disabled=preset != CUSTOM_SYMBOL_OPTION,
        )
        interval = st.selectbox("Intervallo", ["1d", "4h", "1h"], index=0)
        default_end = date.today()
        default_start = default_end - timedelta(days=6 * 365)
        start_date = st.date_input("Data iniziale", value=default_start)
        end_date = st.date_input("Data finale", value=default_end)
        use_cache = st.checkbox("Usa/salva cache verificata", value=True)
        submitted = st.form_submit_button("Avvia analisi", type="primary", width="stretch")

    try:
        estimate = estimate_observations(start_date, end_date, interval)
        st.caption(f"Stima preventiva: circa {estimate:,} candele".replace(",", "."))
    except MarketDataError as exc:
        st.caption(str(exc))
    st.divider()
    st.caption("Solo candele chiuse · massimo 20.000 osservazioni · nessuna API key")

if submitted:
    try:
        request = build_request(
            preset,
            custom_symbol,
            interval,
            start_date,
            end_date,
            use_cache,
        )
        with st.spinner("Download, validazione e analisi in corso…"):
            st.session_state["analysis_bundle"] = run_analysis(request)
        st.toast("Analisi completata", icon="✅")
    except (MarketDataError, ValueError) as exc:
        st.session_state.pop("analysis_bundle", None)
        st.error(f"Analisi non avviata: {exc}")

bundle = st.session_state.get("analysis_bundle")
tabs = st.tabs(TAB_NAMES)

if bundle is None:
    for tab in tabs:
        with tab:
            st.info("Configura la richiesta nella barra laterale e premi **Avvia analisi**.")
else:
    renderers = [
        _render_overview,
        _render_signal,
        _render_fourier,
        _render_haar,
        _render_comparison,
        _render_predictions,
        _render_volatility,
        _render_direction,
    ]
    for tab, renderer in zip(tabs, renderers):
        with tab:
            renderer(bundle)
