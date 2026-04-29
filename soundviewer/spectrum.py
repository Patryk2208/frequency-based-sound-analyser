import numpy as np

from soundviewer.window_functions import get_window


def _compute_spectrum(signal, fs, window_type=None, normalize=True):
    """
    Oblicza widmo sygnału za pomocą FFT.

    Parametry:
    signal (np.ndarray): sygnał wejściowy (1D) lub macierz ramek (2D: n_frames, N)
    fs (int): częstotliwość próbkowania [Hz]
    window_type (str or None): typ okna (jeśli None -> brak okienkowania)
    normalize (bool): czy normalizować amplitudę przez długość sygnału
    Zwraca:
    freqs (np.ndarray): wektor częstotliwości [Hz] (1D)
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    Uwaga:
    - Dla sygnału 1D zwraca widmo jednostronne (dodatnie częstotliwości)
    - Dla sygnału 2D (wiele ramek) oblicza FFT dla każdej ramki osobno
    """
    # Sprawdzenie wymiarów
    if signal.ndim == 1:
        signal = signal.reshape(1, -1)
        return_1d = True
    else:
        return_1d = False

    n_frames, N = signal.shape
    windowed_signals = np.zeros_like(signal)

    if window_type is not None:
        window = get_window(window_type, N)
        for i in range(n_frames):
            windowed_signals[i] = signal[i] * window
    else:
        windowed_signals = signal.copy()

    # FFT dla każdej ramki
    # Używamy rfft (Real FFT) – tylko dodatnie częstotliwości
    X = np.fft.rfft(windowed_signals, axis=1)

    magnitude = np.abs(X)

    if normalize:
        magnitude = magnitude / N
        # Dla widma jednostronnego: podwojenie amplitud (oprócz DC)
        magnitude[:, 1:] *= 2

    spectrum = magnitude
    freqs = np.fft.rfftfreq(N, 1 / fs)

    if return_1d:
        return freqs, spectrum[0]
    return freqs, spectrum


def compute_spectrum_for_signal(signal, fs, window_type=None):
    """
    Oblicza widmo dla pojedynczego sygnału (wygodna nakładka).
    Parametry:
    signal (np.ndarray): sygnał wejściowy (1D)
    fs (int): częstotliwość próbkowania [Hz]
    window_type (str or None): typ okna
    Zwraca:
    freqs (np.ndarray): oś częstotliwości [Hz]
    spectrum (np.ndarray): widmo (1D)
    """
    freqs, spectrum = _compute_spectrum(signal, fs, window_type, normalize=True)
    return freqs, spectrum


def get_spectrum_segment(signal, fs, center_time, frame_ms, window_type=None, return_power=False):
    """
    Wycina fragment sygnału wokół zadanego czasu i oblicza jego widmo.
    Parametry:
    signal (np.ndarray): cały sygnał (1D)
    fs (int): częstotliwość próbkowania [Hz]
    center_time (float): czas środka ramki [s]
    frame_ms (float): długość ramki w milisekundach
    window_type (str or None): typ okna
    Zwraca:
    freqs (np.ndarray): oś częstotliwości [Hz]
    spectrum (np.ndarray): widmo (1D)
    segment (np.ndarray): wycięty fragment sygnału (opcjonalnie, tylko jeśli potrzebny)
    """
    frame_length = int(frame_ms * fs / 1000)
    center_sample = int(center_time * fs)

    start = center_sample - frame_length // 2
    end = start + frame_length

    if start < 0:
        start = 0
        end = start + frame_length
    if end > len(signal):
        end = len(signal)
        start = max(0, end - frame_length)

    segment = signal[start:end]

    # Jeśli segment krótszy niż zakładany – uzupełnij zerami
    if len(segment) < frame_length:
        padded = np.zeros(frame_length)
        padded[:len(segment)] = segment
        segment = padded

    freqs, spectrum = _compute_spectrum(segment, fs, window_type, normalize=True)

    return freqs, spectrum, segment
