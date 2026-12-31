import numpy as np

from scipy.signal import welch


def extract_band_power(times, signals):

    dt_ms = np.median(np.diff(times)) 

    sampling_rate = 1000.0 / dt_ms  # Convert dt from ms to Hz

    nperseg = min(
        len(signals),
        max(4096, int(np.ceil(sampling_rate / 2.0)))
    )

    frequencies, psd = welch ( #estimates the power spectral density (psd) 
        signals, 
        fs=sampling_rate, 
        axis=0,
        nperseg=nperseg
        )

    

    bands = {
        "theta": (4.0, 8.0),
        "alpha": (8.0, 13.0),
        "beta": (13.0, 30.0)
    }

    features = []

    for low, high in bands.values():

        mask = (
            (frequencies >= low)
            & (frequencies < high)
        )

        if np.count_nonzero(mask) < 2:
            raise ValueError(
                "Insufficient frequency resolution for band power calculation"
            )

        power = np.trapezoid( #integrates psd over a frequency band
            psd[mask],
            frequencies[mask],
            axis=0
        )

        features.append(
            float(np.mean(power))
        )

    return np.asarray(
        features,
        dtype=np.float32
    )

# Averaging psd across regions produces a compact 3D observation, yet it disregards regional information. Later, it is essential to account for this, as the agent needs to distinguish responses 