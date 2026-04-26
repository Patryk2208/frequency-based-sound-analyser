import numpy as np
import scipy.io.wavfile as wavfile


def load_audio(filepath, convert_to_mono=True, normalize=True):
    """
    Wczytuje plik WAV i zwraca jego przebieg oraz inne metadane
    """
    sample_rate, data = wavfile.read(filepath)

    if data.dtype == np.int16:
        samples = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        samples = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.float32:
        samples = data.astype(np.float32)
    else:
        samples = data.astype(np.float32)

    if samples.ndim == 1:
        num_channels = 1
    else:
        num_channels = samples.shape[1]

    if convert_to_mono and num_channels > 1:
        samples = np.mean(samples, axis=1)
        num_channels = 1

    if normalize and not convert_to_mono:
        # Dla stereo normalizujemy każdy kanał osobno
        if samples.ndim == 2:
            for ch in range(num_channels):
                max_val = np.max(np.abs(samples[:, ch]))
                if max_val > 0:
                    samples[:, ch] = samples[:, ch] / max_val
        else:
            max_val = np.max(np.abs(samples))
            if max_val > 0:
                samples = samples / max_val

    duration = len(samples) / sample_rate if samples.ndim == 1 else samples.shape[0] / sample_rate

    return sample_rate, samples, num_channels, duration


def get_audio_info(filepath):
    """
    Zwraca podstawowe informacje o pliku audio bez wczytywania całego sygnału.

    Returns:
    --------
    dict : Słownik z informacjami (sample_rate, num_frames, num_channels, duration)
    """
    sample_rate, data = wavfile.read(filepath)

    if data.ndim == 1:
        num_channels = 1
        num_frames = len(data)
    else:
        num_channels = data.shape[1]
        num_frames = data.shape[0]

    return {
        'sample_rate': sample_rate,
        'num_frames': num_frames,
        'num_channels': num_channels,
        'duration': num_frames / sample_rate,
        'dtype': data.dtype
    }