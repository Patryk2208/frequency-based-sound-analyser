import numpy as np


def window_rect(N):
    """
    Okno prostokątne (brak modyfikacji sygnału).
    Parametry:
    N (int): długość okna
    Zwraca:
    np.ndarray: wektor wag (same 1)
    """
    return np.ones(N)


def window_triangular(N):
    """
    Okno trójkątne (Bartlett).
    Parametry:
    N (int): długość okna
    Zwraca:
    np.ndarray: wagi okna trójkątnego
    """
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    # Wzór: 1 - |2*(n - (N-1)/2)/(N-1)|
    return 1 - np.abs(2 * (n - (N - 1) / 2) / (N - 1))


def window_hamming(N):
    """
    Okno Hamminga.
    Parametry:
    N (int): długość okna
    Zwraca:
    np.ndarray: wagi okna Hamminga (a0 = 0.54, a1 = 0.46)
    """
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def window_hann(N):
    """
    Okno Hana (von Hann).
    Parametry:
    N (int): długość okna
    Zwraca:
    np.ndarray: wagi okna Hana (a0 = 0.5, a1 = 0.5)
    """
    n = np.arange(N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / (N - 1))


def window_blackman(N):
    """
    Okno Blackmana.
    Parametry:
    N (int): długość okna
    Zwraca:
    np.ndarray: wagi okna Blackmana (a0=0.42, a1=0.5, a2=0.08)
    """
    n = np.arange(N)
    a0 = 0.42
    a1 = 0.50
    a2 = 0.08
    return a0 - a1 * np.cos(2 * np.pi * n / (N - 1)) + a2 * np.cos(4 * np.pi * n / (N - 1))


def get_window(window_type, N):
    """
    Fabryka okien – zwraca odpowiednią funkcję okna.
    Parametry:
    window_type (str): typ okna ('rect', 'triangular', 'hamming', 'hann', 'blackman')
    N (int): długość okna
    Zwraca:
    np.ndarray: wektor wag
    """
    window_map = {
        'rect': window_rect,
        'triangular': window_triangular,
        'hamming': window_hamming,
        'hann': window_hann,
        'blackman': window_blackman
    }
    if window_type not in window_map:
        raise ValueError(f"Nieznane okno: {window_type}. Dostępne: {list(window_map.keys())}")
    return window_map[window_type](N)


def apply_window(signal, window_type):
    """
    Nakłada okno na sygnał (mnoży próbki przez wagi okna).
    Parametry:
    signal (np.ndarray): sygnał wejściowy (1D)
    window_type (str): typ okna
    Zwraca:
    np.ndarray: sygnał po okienkowaniu
    """
    N = len(signal)
    window = get_window(window_type, N)
    return signal * window

