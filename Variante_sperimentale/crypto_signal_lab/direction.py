"""Previsioni sperimentali e causali del rendimento a sette giorni.

I target di direzione sono indipendenti da quelli di volatilità; feature e
strumenti statistici generici condividono le garanzie del modulo volatilità.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from . import volatility as _v
from . import modeling as _m
from .data import INTERVAL_MS


class InsufficientDirectionData(ValueError):
    """Numero di righe disponibili e richieste per il compito di direzione."""

    def __init__(self, available: int, required: int) -> None:
        self.available = available
        self.required = required
        super().__init__(f"Disponibili {available} campioni; ne servono almeno {required} per la direzione a sette giorni.")


@dataclass(frozen=True)
class DirectionTargets:
    feature_end_positions: np.ndarray
    target_start_positions: np.ndarray
    target_end_positions: np.ndarray
    feature_times: np.ndarray
    target_end_times: np.ndarray
    target_log_return: np.ndarray
    target_positive: np.ndarray
    latest_window: pd.DataFrame
    horizon_steps: int
    window_size: int


@dataclass(frozen=True)
class DirectionDataset:
    features: dict[str, pd.DataFrame]
    target_log_return: pd.Series
    target_positive: pd.Series
    feature_times: pd.Series
    target_end_times: pd.Series
    latest_features: dict[str, pd.DataFrame]
    latest_feature_time: object
    latest_close: float
    horizon_steps: int
    window_size: int
    decision_times: pd.Series | None = None
    latest_decision_time: object = None


def build_direction_targets(frame: pd.DataFrame, interval: str, window_size: int = 256) -> DirectionTargets:
    """Target completo log(close[t+H]/close[t]); zero non significa crescita.

    La validazione OHLCV/tempi e le posizioni sono identiche alla volatilità.
    Differenze dei log evitano overflow nel rapporto di prezzi finiti.
    """
    try:
        positions = _v.build_volatility_targets(frame, interval, window_size)
    except _v.InsufficientVolatilityData as error:
        raise InsufficientDirectionData(error.available, error.required) from None
    log_close = np.log(frame['close'].to_numpy(dtype=float))
    target = log_close[positions.target_end_positions] - log_close[positions.feature_end_positions]
    return DirectionTargets(
        positions.feature_end_positions, positions.target_start_positions,
        positions.target_end_positions, positions.feature_times, positions.target_end_times,
        target, target > 0, positions.latest_window, positions.horizon_steps, positions.window_size,
    )


def build_direction_dataset(
    frame: pd.DataFrame, interval: str, window_size: int = 256, *,
    feature_version: _v.FeatureVersion = "multiscale",
    feature_store: _v.FeatureStore | None = None,
) -> DirectionDataset:
    """Stesse feature causali, target distinto, ultima finestra senza etichetta."""
    targets = build_direction_targets(frame, interval, window_size)
    source = _v.build_volatility_dataset(frame, interval, window_size,
                                        feature_version=feature_version, feature_store=feature_store)
    return DirectionDataset(
        features=source.features,
        target_log_return=pd.Series(targets.target_log_return, name='target_log_return'),
        target_positive=pd.Series(targets.target_positive, name='target_positive'),
        feature_times=source.feature_times,
        target_end_times=source.target_end_times,
        latest_features=source.latest_features,
        latest_feature_time=source.latest_feature_time,
        latest_close=float(frame['close'].iloc[-1]),
        horizon_steps=source.horizon_steps,
        window_size=source.window_size,
        decision_times=source.decision_times,
        latest_decision_time=source.latest_decision_time,
    )


@dataclass(frozen=True)
class DirectionHoldoutResult:
    split: _v.PurgedSplit
    selected_c: pd.DataFrame
    classification_metrics: pd.DataFrame
    regression_metrics: pd.DataFrame
    predictions: pd.DataFrame
    calibration: pd.DataFrame
    confusion_matrices: dict[str, np.ndarray]
    feature_importance: pd.DataFrame
    selected_alpha: pd.DataFrame = field(default_factory=pd.DataFrame)


def _direction_split(dataset: DirectionDataset, stops: tuple[int, int, int, int]) -> _v.PurgedSplit:
    # The shared purge reads target_volatility only to determine row count.
    adapter = SimpleNamespace(target_volatility=dataset.target_log_return,
                              feature_times=dataset.feature_times, target_end_times=dataset.target_end_times)
    return _v._purged_split(adapter, stops)


def _regression_scores(actual, predicted, status):
    scores = _v._regression_scores(actual, predicted, status)
    scores['sign_accuracy'] = (
        float(np.mean(np.sign(actual) == np.sign(predicted))) if status == 'ok' and len(actual) else np.nan
    )
    return scores


def run_direction_holdout(dataset: DirectionDataset, c_grid=_m.LOGISTIC_C_GRID, alpha_grid=_m.RIDGE_ALPHA_GRID) -> DirectionHoldoutResult:
    """Split 70/15/15 purged; C su validation, refit senza target del test.

    Le baseline usano esclusivamente la partizione train purged, non il test.
    Le regressioni predicono log-rendimenti firmati senza clipping.
    """
    length = len(dataset.target_log_return)
    split = _direction_split(dataset, (0, int(.70 * length), int(.85 * length), length))
    return _evaluate_direction_split(dataset, split, c_grid, alpha_grid)


def _evaluate_direction_split(dataset, split, c_grid=_m.LOGISTIC_C_GRID, alpha_grid=_m.RIDGE_ALPHA_GRID):
    candidates = tuple(c_grid)
    train, validation, test = split.train, split.validation, split.test
    origins = _v._validation_origins(validation, dataset.horizon_steps)
    alpha_candidates = tuple(alpha_grid)
    admitted = np.concatenate([train, validation])
    target = dataset.target_log_return.to_numpy(dtype=float)
    labels = dataset.target_positive.to_numpy(dtype=int)
    classification, regression, selections, predictions, calibration, importance = [], [], [], [], [], []
    matrices, alpha_selections = {}, []

    def prediction_rows(group, model, status, probability=None, predicted=None):
        for position, row in enumerate(test):
            predictions.append({
                'feature_time': dataset.feature_times.iloc[row], 'target_end_time': dataset.target_end_times.iloc[row],
                'target_log_return': target[row], 'actual_class': labels[row], 'group': group, 'model': model,
                'stato': status, 'probability': probability[position] if probability is not None else np.nan,
                'predicted_class': int(probability[position] >= .5) if probability is not None else np.nan,
                'predicted_log_return': predicted[position] if predicted is not None else np.nan,
            })

    def add_classification(group, model, probability, status, include_matrix=False):
        scores = _v._classification_scores(labels[test], probability, status)
        classification.append({'group': group, 'model': model, **scores})
        calibration.extend(_v._calibration_rows(group, model, labels[test], probability, status))
        prediction_rows(group, model, scores['stato'], probability=probability if status == 'ok' else None)
        if include_matrix:
            matrices[group] = (confusion_matrix(labels[test], (probability >= .5).astype(int), labels=[0, 1])
                               if status == 'ok' and len(test) else np.full((2, 2), np.nan))

    def add_regression(group, model, predicted, status):
        scores = _regression_scores(target[test], predicted, status)
        regression.append({'group': group, 'model': model, **scores})
        prediction_rows(group, model, scores['stato'], predicted=predicted if status == 'ok' else None)

    for group, features in dataset.features.items():
        probability, predicted, logistic, ridge, c_audit, alpha_audit, ridge_audit = _v._fit_selected_models(
            features, labels, target, train, origins, admitted, features.iloc[test],
            candidates, alpha_candidates, "identity")
        c_audit.update(group=group, validation_rows=len(validation))
        alpha_audit.update(group=group, validation_rows=len(validation))
        selections.append(c_audit)
        alpha_selections.append(alpha_audit)
        if logistic is not None:
            importance.extend(_v._model_audit(group, "logistic_regression", features, logistic, len(admitted)))
        if ridge is not None:
            importance.extend(_v._model_audit(group, "ridge_regression", features, ridge.pipeline, len(admitted), **ridge_audit))
        add_classification(group, "logistic_regression", probability, c_audit["stato"], True)
        add_regression(group, "ridge_regression", predicted, alpha_audit["stato"])

    status = 'ok' if len(train) else 'not_evaluable_empty_train'
    probability = np.full(len(test), np.mean(labels[train]) if len(train) else np.nan)
    add_classification('baseline_prevalenza', 'constant_probability', probability, status)
    add_regression('baseline_zero', 'zero_return', np.zeros(len(test)), 'ok')
    add_regression('baseline_media', 'mean_return', np.full(len(test), np.mean(target[train]) if len(train) else np.nan), status)
    return DirectionHoldoutResult(
        split, pd.DataFrame(selections), pd.DataFrame(classification), pd.DataFrame(regression),
        pd.DataFrame(predictions, columns=['feature_time', 'target_end_time', 'target_log_return', 'actual_class',
                                         'group', 'model', 'stato', 'probability', 'predicted_class', 'predicted_log_return']),
        pd.DataFrame(calibration), matrices, pd.DataFrame(importance, columns=_v._IMPORTANCE_COLUMNS),
        pd.DataFrame(alpha_selections),
    )


@dataclass(frozen=True)
class DirectionAnalysisResult:
    interval: str
    window_size: int
    horizon_steps: int
    supervised_rows: int
    holdout: DirectionHoldoutResult
    walk_forward_metrics: pd.DataFrame
    walk_forward_summary: pd.DataFrame
    walk_forward_predictions: pd.DataFrame
    current_forecast: pd.DataFrame
    conclusion: str


def _walk_forward_tables(dataset):
    length = len(dataset.target_log_return)
    size = length // 10
    if not size:
        raise InsufficientDirectionData(length, 10)
    metrics, predictions = [], []
    for fold, start in enumerate(range(length - 3 * size, length, size), 1):
        split = _direction_split(dataset, (0, start - max(1, int(np.ceil(.15 * start))), start, start + size))
        result = _evaluate_direction_split(dataset, split)
        audit = {'fold': fold}
        for row in split.boundaries.to_dict('records'):
            audit.update({f"{row['partition']}_{key}": value for key, value in row.items()
                          if key not in ('partition', 'candidate_indices', 'kept_indices', 'purged_indices')})
        selections = result.selected_c.set_index('group')
        alphas = result.selected_alpha.set_index('group')
        for task, table, names in [
            ('classificazione', result.classification_metrics, _v._CLASSIFICATION_METRICS),
            ('regressione', result.regression_metrics, (*_v._REGRESSION_METRICS, 'sign_accuracy')),
        ]:
            for row in table.to_dict('records'):
                c = selections.loc[row['group'], 'C'] if row['model'] == 'logistic_regression' else np.nan
                ridge_audit = alphas.loc[row['group'], ['alpha', 'validation_rmse', 'target_transform', 'smearing_factor']].to_dict() if row['model'] == 'ridge_regression' else {}
                for metric in names:
                    metrics.append({**audit, **ridge_audit, 'task': task, 'group': row['group'], 'model': row['model'],
                                    'metric': metric, 'value': row[metric], 'stato': row['stato'], 'C': c})
        predictions.append(result.predictions.assign(fold=fold))
    tidy = pd.DataFrame(metrics)
    return tidy, _v._summarize_walk_forward(tidy), pd.concat(predictions, ignore_index=True)


def _primary_selection(summary, task, metric, model, baseline_groups, candidate_groups):
    scores = summary[(summary.task == task) & (summary.metric == metric)
                     & (summary.folds_valid == 3) & np.isfinite(summary['mean'])]
    candidates = scores[(scores.model == model) & scores.group.isin(candidate_groups)]
    baselines = scores[scores.group.isin(baseline_groups)]
    if candidates.empty or baselines.empty:
        return None, None
    return (candidates.sort_values(['mean', 'group'], kind='stable').iloc[0],
            baselines.sort_values(['mean', 'group'], kind='stable').iloc[0])


def _current_forecast(dataset, interval, summary):
    length = len(dataset.target_log_return)
    split = _v._current_split(dataset, interval)
    labels = dataset.target_positive.to_numpy(dtype=int)
    target = dataset.target_log_return.to_numpy(dtype=float)
    candidate_groups = tuple(dataset.features)
    selected_class, baseline_class = _primary_selection(
        summary, 'classificazione', 'brier', 'logistic_regression',
        ['baseline_prevalenza'], candidate_groups,
    )
    selected_reg, baseline_reg = _primary_selection(
        summary, 'regressione', 'rmse', 'ridge_regression',
        ['baseline_zero', 'baseline_media'], candidate_groups,
    )
    step = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    rows = []
    decision_time = dataset.latest_decision_time
    if decision_time is None:
        decision_time = dataset.latest_feature_time + step
    for group, features in dataset.features.items():
        probability, predicted, _, _, c_audit, alpha_audit, ridge_audit = _v._fit_selected_models(
            features, labels, target, split.train, split.validation_origins, np.arange(length),
            dataset.latest_features[group], _m.LOGISTIC_C_GRID, _m.RIDGE_ALPHA_GRID, "identity")
        class_status, reg_status = c_audit["stato"], alpha_audit["stato"]
        if not len(split.train):
            class_status = reg_status = "not_evaluable_insufficient_history"
        probability, predicted_log = float(probability[0]), float(predicted[0])
        with np.errstate(over='ignore', invalid='ignore'):
            predicted_simple = float(np.expm1(predicted_log))
        if reg_status == 'ok' and not np.isfinite([predicted_log, predicted_simple]).all():
            reg_status = 'not_evaluable_nonfinite_prediction'
        if reg_status != 'ok':
            predicted_log = predicted_simple = np.nan
        row = {
            'group': group, 'probability': probability, 'predicted_log_return': predicted_log,
            'predicted_simple_return': predicted_simple, 'C': c_audit['C'],
            'validation_brier': c_audit['validation_brier'], **ridge_audit,
            'validation_origins': len(split.validation_origins),
            'tuning_train_rows': len(split.train), 'tuning_validation_rows': len(split.validation), 'fit_rows': length,
            'latest_close': dataset.latest_close, 'feature_time': dataset.latest_feature_time,
            'decision_time': decision_time, 'future_start_time': decision_time,
            'future_end_time': decision_time + dataset.horizon_steps * step,
            'classification_status': class_status, 'regression_status': reg_status,
            'stato': f'classificazione: {class_status}; regressione: {reg_status}',
        }
        for suffix, task, selected, baseline in [
            ('classification', 'classificazione', selected_class, baseline_class),
            ('regression', 'regressione', selected_reg, baseline_reg),
        ]:
            chosen = selected is not None and group == selected['group']
            row.update({
                f'selected_{suffix}': chosen,
                f'selected_{suffix}_score': float(selected['mean']) if chosen else np.nan,
                f'baseline_{suffix}_score': float(baseline['mean']) if baseline is not None else np.nan,
                f'baseline_{suffix}_group': baseline['group'] if baseline is not None else None,
                f'comparison_{suffix}_status': 'ok' if selected is not None else 'not_evaluable_walk_forward',
                f'supera_baseline_{task}': bool(chosen and selected['mean'] < baseline['mean']),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def run_direction_analysis(
    frame, interval, window_size=256, min_supervised_rows=512, *,
    feature_version: _v.FeatureVersion = "multiscale", feature_store: _v.FeatureStore | None = None,
) -> DirectionAnalysisResult:
    """Holdout, tre fold crescenti e stima corrente indipendenti dalla volatilità."""
    if (isinstance(min_supervised_rows, (bool, np.bool_))
            or not isinstance(min_supervised_rows, (int, np.integer)) or min_supervised_rows < 10):
        raise ValueError('min_supervised_rows deve essere un intero almeno pari a 10.')
    try:
        targets = build_direction_targets(frame, interval, window_size)
    except InsufficientDirectionData:
        raise InsufficientDirectionData(0, min_supervised_rows) from None
    available = len(targets.target_log_return)
    if available < min_supervised_rows:
        raise InsufficientDirectionData(available, min_supervised_rows)
    dataset = build_direction_dataset(frame, interval, window_size,
                                      feature_version=feature_version, feature_store=feature_store)
    holdout = run_direction_holdout(dataset)
    metrics, summary, predictions = _walk_forward_tables(dataset)
    result = DirectionAnalysisResult(interval, window_size, dataset.horizon_steps, available, holdout,
                                     metrics, summary, predictions, _current_forecast(dataset, interval, summary), '')
    return replace(result, conclusion=summarize_direction(result))


def summarize_direction(result: DirectionAnalysisResult) -> str:
    """Confronti Brier/RMSE separati; nessuna conclusione su fold incompleti."""
    messages = []
    summary = result.walk_forward_summary
    candidate_groups = tuple(result.current_forecast['group'].drop_duplicates())
    for task, suffix, metric, model, baselines in [
        ('classificazione', 'classification', 'brier', 'logistic_regression', ['baseline_prevalenza']),
        ('regressione', 'regression', 'rmse', 'ridge_regression', ['baseline_zero', 'baseline_media']),
    ]:
        selected, baseline = _primary_selection(
            summary, task, metric, model, baselines, candidate_groups,
        )
        label = 'Brier' if metric == 'brier' else 'RMSE'
        if selected is None:
            messages.append(f'{label}: nessun gruppo selezionabile; confronto con la baseline non valutabile (servono tre fold validi).')
        else:
            comparison = 'supera' if selected['mean'] < baseline['mean'] else 'non supera'
            messages.append(f"{label}: gruppo selezionato {selected['group']} (media {selected['mean']:.4g}); "
                            f"{comparison} la baseline {baseline['group']} (media {baseline['mean']:.4g}).")
            current = result.current_forecast[result.current_forecast.group == selected['group']]
            if not current.empty and current.iloc[0][f'{suffix}_status'] != 'ok':
                messages.append(f"Stima corrente di {task} non valutabile ({current.iloc[0][f'{suffix}_status']}).")
        scores = summary[(summary.task == task) & (summary.metric == metric) & (summary.model == model)
                         & (summary.folds_valid == 3) & np.isfinite(summary['mean'])].set_index('group')
        for group in ['trasformate', 'combinate']:
            if selected is None or group not in scores.index or 'tradizionali' not in scores.index:
                messages.append(f'{label}: confronto {group} rispetto a tradizionali non valutabile.')
            else:
                comparison = 'batte' if scores.loc[group, 'mean'] < scores.loc['tradizionali', 'mean'] else 'non batte'
                messages.append(f'{label}: {group} {comparison} tradizionali.')
    messages.append('Queste stime non garantiscono risultati futuri e non sono consigli finanziari.')
    return ' '.join(messages)
