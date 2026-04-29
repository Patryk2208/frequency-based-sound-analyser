import numpy as np


def spectral_volume(spectrum):
    """
    Oblicza głośność spektralną (Spectral Volume).
    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    Zwraca:
    float lub np.ndarray: głośność spektralna (ta sama co Volume w dziedzinie czasu)
    Wzór:
    Vol = (1/N) * sum(spectrum^2)
    """
    power = spectrum ** 2
    mean_power = np.mean(power, axis=-1)
    return mean_power


def spectral_centroid(spectrum, freqs):
    """
    Oblicza środek ciężkości widma (Spectral Centroid).
    Jest to średnia ważona częstotliwości, gdzie wagami są amplitudy widma.
    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    freqs (np.ndarray): częstotliwości dla każdego binu – kształt (N_freq,)
    Zwraca:
    float lub np.ndarray: środek ciężkości [Hz]
    Wzór:
    FC = (sum(f * S(f))) / (S(f)))
    """
    # Upewnij się, że widmo jest 2D dla jednolitego przetwarzania
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, -1)
        return_float = True
    else:
        return_float = False

    numerator = np.sum(freqs * spectrum, axis=1)
    denominator = np.sum(spectrum, axis=1)

    denominator = np.where(denominator < 1e-10, 1e-10, denominator)
    centroid = numerator / denominator

    if return_float:
        return float(centroid[0])
    return centroid


def effective_bandwidth(spectrum, freqs, centroid=None):
    """
    Oblicza efektywną szerokość pasma (Effective Bandwidth).
    Jest to odchylenie standardowe rozkładu energii wokół centroidu.
    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    freqs (np.ndarray): częstotliwości dla każdego binu – kształt (N_freq,)
    centroid (float lub np.ndarray): wcześniej obliczony centroid (opcjonalnie)
    Zwraca:
    float lub np.ndarray: szerokość pasma [Hz]
    Wzór:
    BW^2 = (sum((f - FC)^2 * S^2)) / (sum(S^2))
    """
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, -1)
        return_float = True
    else:
        return_float = False

    if centroid is None:
        centroid = spectral_centroid(spectrum, freqs, use_power)

    spectrum2 = spectrum ** 2

    # Dla każdej ramki: suma((f - FC)^2 * waga)
    # Uwaga: centroid może być skalarem lub wektorem
    if np.isscalar(centroid) or centroid.ndim == 0:
        # Pojedynczy centroid dla wszystkich ramek
        diff = freqs - centroid
        weighted_diff_sq = (diff ** 2) * spectrum2
    else:
        # Osobny centroid dla każdej ramki
        # Rozszerzenie wymiarów dla broadcastingu
        centroid_expanded = centroid.reshape(-1, 1)
        diff = freqs - centroid_expanded
        weighted_diff_sq = (diff ** 2) * spectrum2

    numerator = np.sum(weighted_diff_sq, axis=1)
    denominator = np.sum(spectrum2, axis=1)
    denominator = np.where(denominator < 1e-10, 1e-10, denominator)

    bandwidth = np.sqrt(numerator / denominator)

    if return_float:
        return float(bandwidth[0])
    return bandwidth


def band_energy_ratio(spectrum, freqs, subbands=None, use_power=True):
    """
    Oblicza współczynniki energii w podpasmach (ERSB - Energy Ratio SubBand).
    Domyślnie dzieli pasmo na 4 podpasma zgodne z krytycznymi pasmami słuchu:
    - 0-630 Hz      (ERSB1)
    - 630-1720 Hz   (ERSB2)
    - 1720-4400 Hz  (ERSB3)
    - 4400-11025 Hz (ERSB4) – zwracane opcjonalnie
    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    freqs (np.ndarray): częstotliwości dla każdego binu – kształt (N_freq,)
    subbands (list of tuples): lista przedziałów [(f0, f1), ...] – jeśli None, domyślne
    Zwraca:
    dict: {
        'ersb1': float/np.ndarray,   # 0-630 Hz
        'ersb2': float/np.ndarray,   # 630-1720 Hz
        'ersb3': float/np.ndarray,   # 1720-4400 Hz
        'ersb4': float/np.ndarray,   # 4400-max
        'bands': List[(int. int)]
    }

    Wzór dla pasma [f0, f1]:
    ERSB = (sum(S^2 w paśmie)) / (sum(S^2 w całym paśmie))
    """
    if subbands is None:
        subbands = [
            (0, 630),  # ERSB1 – niskie tony, bas
            (630, 1720),  # ERSB2 – średnica, formaty samogłosek
            (1720, 4400),  # ERSB3 – wysokie tony, spółgłoski
            (4400, 11025)  # ERSB4 – bardzo wysokie, sybilanty
        ]

    # Upewnij się, że widmo jest 2D
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, -1)
        return_float = True
    else:
        return_float = False

    power = spectrum ** 2

    total_energy = np.sum(power, axis=1)
    total_energy = np.where(total_energy < 1e-10, 1e-10, total_energy)

    # Obliczenie energii w każdym podpaśmie
    results = {}
    for i, (f_low, f_high) in enumerate(subbands):
        mask = (freqs >= f_low) & (freqs < f_high)
        band_energy = np.sum(power[:, mask] if power.ndim == 2 else power[mask], axis=1)
        ersb = band_energy / total_energy
        results[f'ersb{i + 1}'] = ersb

    results['bands'] = subbands

    if return_float:
        for key in ['ersb1', 'ersb2', 'ersb3', 'ersb4']:
            if key in results:
                results[key] = float(results[key][0])

    return results


def spectral_flatness(spectrum, use_power=True, epsilon=1e-10):
    """
    Oblicza współczynnik płaskości widma (SFM - Spectral Flatness Measure).
    Jest to stosunek średniej geometrycznej do średniej arytmetycznej.

    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    epsilon (float): mała wartość zapobiegająca log(0)
    Zwraca:
    float lub np.ndarray: SFM w zakresie [0, 1]
        1.0 – widmo całkowicie płaskie (biały szum)
        0.0 – widmo z pojedynczym pikiem (czysty ton)
    Wzór:
    SFM = sr. geometryczna / sr. arytmetyczna
    """
    # Upewnij się, że widmo jest 2D
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, -1)
        return_float = True
    else:
        return_float = False

    values = spectrum ** 2
    values = np.maximum(values, epsilon)
    N = values.shape[1]

    log_values = np.log(values)
    geometric_mean = np.exp(np.mean(log_values, axis=1)) # iloczyn wartosci to exp(sum(log(x))) z wlasnosci logarytmu
    arithmetic_mean = np.mean(values, axis=1)
    sfm = geometric_mean / arithmetic_mean
    sfm = np.clip(sfm, 0.0, 1.0)

    if return_float:
        return float(sfm[0])
    return sfm


def spectral_crest(spectrum, use_power=True):
    """
    Oblicza współczynnik grzebieniasty widma (SCF - Spectral Crest Factor).
    Jest to stosunek maksymalnej wartości do średniej wartości w widmie.
    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    Zwraca:
    float lub np.ndarray: SCF >= 1
        Wysoki SCF (>5) – widmo zdominowane przez jeden pik (ton harmoniczny)
        Niski SCF (~1-2) – widmo płaskie (szum)
    Wzór:
    SCF = max(S^2) / ( (1/N) * sum(S^2) )
    """
    # Upewnij się, że widmo jest 2D
    if spectrum.ndim == 1:
        spectrum = spectrum.reshape(1, -1)
        return_float = True
    else:
        return_float = False

    values = spectrum ** 2

    max_val = np.max(values, axis=1)
    mean_val = np.mean(values, axis=1)
    mean_val = np.where(mean_val < 1e-10, 1e-10, mean_val)
    scf = max_val / mean_val

    if return_float:
        return float(scf[0])
    return scf


def compute_all_spectral_features(spectrum, freqs, use_power=True):
    """
    Kompleksowa funkcja obliczająca wszystkie parametry częstotliwościowe.

    Parametry:
    spectrum (np.ndarray): widmo – kształt (N_freq,) lub (n_frames, N_freq)
    freqs (np.ndarray): częstotliwości dla każdego binu – kształt (N_freq,)
    use_power (bool): czy używać mocy (|X|^2) zamiast amplitudy (|X|)

    Zwraca:
    dict: słownik ze wszystkimi parametrami
    """
    features = {}

    # Podstawowe parametry
    features['spectral_volume'] = spectral_volume(spectrum, use_power)
    features['spectral_centroid'] = spectral_centroid(spectrum, freqs, use_power)
    features['spectral_bandwidth'] = effective_bandwidth(spectrum, freqs,
                                                         centroid=features['spectral_centroid'],
                                                         use_power=use_power)

    # Energia w podpasmach (ERSB)
    ersb_results = band_energy_ratio(spectrum, freqs, use_power=use_power)
    features['ersb1'] = ersb_results['ersb1']
    features['ersb2'] = ersb_results['ersb2']
    features['ersb3'] = ersb_results['ersb3']
    if 'ersb4' in ersb_results:
        features['ersb4'] = ersb_results['ersb4']

    # Płaskość i grzebieniastość
    features['spectral_flatness'] = spectral_flatness(spectrum, use_power)
    features['spectral_crest'] = spectral_crest(spectrum, use_power)

    return features