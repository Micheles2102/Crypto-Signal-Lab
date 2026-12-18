"""Strumenti didattici per analizzare dati crypto come segnali discreti."""

from importlib import import_module as _import_module

from .analysis import (
    PreparedSignal,
    dominant_fourier_frequencies,
    fourier_peak_stability,
    fourier_spectrum,
    prepare_transform_signal,
    sampling_summary,
    summarize_comparison,
)
from .app_helpers import (
    CUSTOM_SYMBOL_OPTION,
    AnalysisBundle,
    build_request,
    estimate_observations,
    resolve_symbol,
    run_analysis,
)
from .data import (
    BinanceClient,
    ContinuityResult,
    DataRequest,
    MarketDataError,
    fetch_market_data,
    most_recent_contiguous_segment,
)
from .forecast import (
    ForecastResult,
    WalkForwardResult,
    run_backtest,
    run_walk_forward,
    summarize_forecast,
    summarize_walk_forward,
)
from .transforms import (
    compare_transforms,
    haar_detail_regions,
    haar_energy_by_level,
    haar_forward,
    haar_inverse,
    haar_matrix,
)
from .scattering import (
    MAIN_WST_CONFIG,
    WST_FEATURE_NAMES,
    ScatteringCompatibilityError,
    ScatteringConfig,
    extract_wst_feature_frame,
    extract_wst_features,
    scattering_runtime_metadata,
)
from .fourier_wavelet_features import (
    FOURIER_ACTIVITY_FEATURE_NAMES,
    FOURIER_ACTIVITY_SCALES,
    FOURIER_WAVELET_VOLATILITY_GROUPS,
    FourierWaveletFeatureStore,
    build_fourier_wavelet_feature_store,
    build_fourier_wavelet_volatility_dataset,
    extract_fourier_activity_features,
)
from .fourier_wavelet_volatility_evaluation import (
    FourierWaveletVolatilityResult,
    evaluate_fourier_wavelet_volatility,
    run_fourier_wavelet_volatility_90_week_evaluation,
)
from .volatility import (
    FeatureStore,
    FeatureVersion,
    MULTISCALE_WINDOWS,
    MULTISCALE_TRANSFORM_FEATURE_NAMES,
    build_feature_store,
    extract_multiscale_transform_features,
    VolatilityAnalysisResult,
    run_volatility_analysis,
    summarize_volatility,
    volatility_horizon_steps,
)
from .direction import (
    DirectionTargets,
    DirectionDataset,
    DirectionHoldoutResult,
    DirectionAnalysisResult,
    InsufficientDirectionData,
    build_direction_targets,
    build_direction_dataset,
    run_direction_holdout,
    run_direction_analysis,
    summarize_direction,
)
from .rolling_evaluation import (
    InsufficientRollingEvaluationData,
    RollingEvaluationResult,
    WST_EXPERIMENT_GROUPS,
    build_rolling_cutoffs,
    available_extended_weeks,
    run_extended_rolling_evaluation,
    required_rolling_rows,
    run_rolling_evaluation,
    run_wst_rolling_evaluation,
)
from .evaluation_stats import (
    BOOTSTRAP_SEED,
    BOOTSTRAP_REPLICATIONS,
    BOOTSTRAP_BLOCK_WEEKS,
    circular_block_bootstrap_indices,
    build_block_metrics,
    build_paired_comparisons,
    build_evidence,
    build_wst_evidence,
    build_wst_paired_comparisons,
)
from .wst_experiment import (
    WSTExperimentRun,
    run_wst_90_week_experiment,
    save_wst_experiment,
)
from .return_decomposition_evaluation import (
    ReturnDecompositionResult,
    run_return_decomposition_90_week_evaluation,
)
from .return_stacking import (
    STACK_BASE_GROUPS,
    StackingForecast,
    fit_causal_prediction_stack,
)
from .return_stacking_evaluation import (
    ReturnStackingResult,
    build_causal_base_prediction_ledger,
    run_return_stacking_90_week_evaluation,
)
from .return_stacking_stats import (
    build_return_stacking_blocks,
    build_return_stacking_comparisons,
    build_return_stacking_evidence,
    summarize_return_stacking,
)
from .transform_f1_stats import (
    build_transform_f1_blocks,
    build_transform_f1_evidence,
    summarize_transform_f1,
)

_RETURN_EXPERIMENT_EXPORTS = {
    "ReturnDecompositionExperimentRun",
    "load_verified_return_decomposition_generation",
    "run_return_decomposition_experiment",
    "save_return_decomposition_experiment",
}

_STACKING_EXPERIMENT_EXPORTS = {
    "ReturnStackingExperimentRun",
    "load_verified_return_stacking_generation",
    "run_return_stacking_experiment",
    "save_return_stacking_experiment",
}

_FOURIER_WAVELET_EXPERIMENT_EXPORTS = {
    "FourierWaveletVolatilityExperimentRun",
    "load_verified_fourier_wavelet_volatility_generation",
    "run_fourier_wavelet_volatility_experiment",
    "save_fourier_wavelet_volatility_experiment",
}

_TRANSFORM_F1_EXPERIMENT_EXPORTS = {
    "TransformF1AttemptStore",
    "load_frozen_transform_f1_inputs",
    "load_verified_transform_f1_generation",
    "run_transform_f1_experiment",
    "save_transform_f1_generation",
}


def __getattr__(name: str):
    """Load CLI-backed experiment exports without pre-importing ``python -m``."""

    if name in _RETURN_EXPERIMENT_EXPORTS:
        module = _import_module(".return_decomposition_experiment", __name__)
        return getattr(module, name)
    if name in _STACKING_EXPERIMENT_EXPORTS:
        module = _import_module(".return_stacking_experiment", __name__)
        return getattr(module, name)
    if name in _FOURIER_WAVELET_EXPERIMENT_EXPORTS:
        module = _import_module(
            ".fourier_wavelet_volatility_experiment", __name__
        )
        return getattr(module, name)
    if name in _TRANSFORM_F1_EXPERIMENT_EXPORTS:
        module = _import_module(".transform_f1_experiment", __name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "FOURIER_ACTIVITY_FEATURE_NAMES",
    "FOURIER_ACTIVITY_SCALES",
    "FOURIER_WAVELET_VOLATILITY_GROUPS",
    "FourierWaveletFeatureStore",
    "build_fourier_wavelet_feature_store",
    "build_fourier_wavelet_volatility_dataset",
    "extract_fourier_activity_features",
    "FourierWaveletVolatilityResult",
    "evaluate_fourier_wavelet_volatility",
    "run_fourier_wavelet_volatility_90_week_evaluation",
    "FourierWaveletVolatilityExperimentRun",
    "run_fourier_wavelet_volatility_experiment",
    "save_fourier_wavelet_volatility_experiment",
    "load_verified_fourier_wavelet_volatility_generation",
    "TransformF1AttemptStore",
    "build_transform_f1_blocks",
    "build_transform_f1_evidence",
    "load_frozen_transform_f1_inputs",
    "load_verified_transform_f1_generation",
    "run_transform_f1_experiment",
    "save_transform_f1_generation",
    "summarize_transform_f1",
    "ReturnStackingExperimentRun",
    "ReturnStackingResult",
    "STACK_BASE_GROUPS",
    "StackingForecast",
    "BOOTSTRAP_SEED",
    "BOOTSTRAP_REPLICATIONS",
    "BOOTSTRAP_BLOCK_WEEKS",
    "circular_block_bootstrap_indices",
    "build_block_metrics",
    "build_paired_comparisons",
    "build_evidence",
    "build_wst_evidence",
    "build_wst_paired_comparisons",
    "build_return_stacking_blocks",
    "build_return_stacking_comparisons",
    "build_return_stacking_evidence",
    "WSTExperimentRun",
    "ReturnDecompositionResult",
    "ReturnDecompositionExperimentRun",
    "run_wst_90_week_experiment",
    "save_wst_experiment",
    "run_return_decomposition_90_week_evaluation",
    "run_return_stacking_90_week_evaluation",
    "run_return_stacking_experiment",
    "run_return_decomposition_experiment",
    "save_return_decomposition_experiment",
    "save_return_stacking_experiment",
    "load_verified_return_decomposition_generation",
    "load_verified_return_stacking_generation",
    "MAIN_WST_CONFIG",
    "WST_FEATURE_NAMES",
    "ScatteringCompatibilityError",
    "ScatteringConfig",
    "extract_wst_feature_frame",
    "extract_wst_features",
    "scattering_runtime_metadata",
    "FeatureStore",
    "FeatureVersion",
    "MULTISCALE_WINDOWS",
    "MULTISCALE_TRANSFORM_FEATURE_NAMES",
    "build_feature_store",
    "extract_multiscale_transform_features",
    "DirectionTargets",
    "DirectionDataset",
    "DirectionHoldoutResult",
    "DirectionAnalysisResult",
    "InsufficientDirectionData",
    "InsufficientRollingEvaluationData",
    "RollingEvaluationResult",
    "WST_EXPERIMENT_GROUPS",
    "build_direction_targets",
    "build_direction_dataset",
    "build_rolling_cutoffs",
    "available_extended_weeks",
    "run_extended_rolling_evaluation",
    "run_direction_holdout",
    "run_direction_analysis",
    "run_rolling_evaluation",
    "run_wst_rolling_evaluation",
    "summarize_direction",
    "summarize_return_stacking",
    "BinanceClient",
    "CUSTOM_SYMBOL_OPTION",
    "ContinuityResult",
    "DataRequest",
    "ForecastResult",
    "WalkForwardResult",
    "VolatilityAnalysisResult",
    "MarketDataError",
    "PreparedSignal",
    "AnalysisBundle",
    "build_request",
    "build_causal_base_prediction_ledger",
    "compare_transforms",
    "dominant_fourier_frequencies",
    "fetch_market_data",
    "fit_causal_prediction_stack",
    "estimate_observations",
    "fourier_peak_stability",
    "fourier_spectrum",
    "haar_detail_regions",
    "haar_energy_by_level",
    "haar_forward",
    "haar_inverse",
    "haar_matrix",
    "most_recent_contiguous_segment",
    "prepare_transform_signal",
    "resolve_symbol",
    "run_backtest",
    "run_analysis",
    "run_walk_forward",
    "run_volatility_analysis",
    "sampling_summary",
    "summarize_comparison",
    "summarize_forecast",
    "summarize_walk_forward",
    "summarize_volatility",
    "volatility_horizon_steps",
    "required_rolling_rows",
]
