from scipy.interpolate import interp1d
from pandas import DataFrame, Series


def linear_interpolate(
    low_freq_ms: Series, high_freq_ms: Series, high_freq_features: DataFrame
) -> DataFrame:
    interp_fn = interp1d(high_freq_ms, high_freq_features, axis=0)
    aligned = interp_fn(low_freq_ms)
    return aligned
