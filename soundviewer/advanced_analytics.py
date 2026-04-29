import numpy as np

def compute_spectrogram(signal, fs, frame_ms, overlap_percent, window_type):
    """
    Oblicza spektrogram sygnału – własna implementacja.
    Parametry:
    signal (np.ndarray): sygnał wejściowy (1D)
    fs (int): częstotliwość próbkowania [Hz]
    frame_ms (float): długość ramki w milisekundach
    overlap_percent (float): procent nakładania ramek (0-100)
    window_type (str): typ okna ('rect', 'triangular', 'hamming', 'hann', 'blackman')
    Zwraca:
    T (np.ndarray): osie czasu (środki ramek) [s]
    F (np.ndarray): osie częstotliwości [Hz]
    S (np.ndarray): macierz spektrogramu (dB) o wymiarach (len(F), len(T))
    """
    from soundviewer.spectrum import get_window

    frame_length = int(frame_ms * fs / 1000)
    hop = int(frame_length * (1 - overlap_percent / 100))

    N = len(signal)
    num_frames = 1 + (N - frame_length) // hop
    if num_frames <= 0:
        raise ValueError("Sygnał za krótki dla podanej długości ramki.")

    window = get_window(window_type, frame_length)

    freqs = np.fft.rfftfreq(frame_length, 1 / fs)

    S = np.zeros((len(freqs), num_frames))

    for i in range(num_frames):
        start = i * hop
        end = start + frame_length
        frame = signal[start:end]

        frame_windowed = frame * window

        X = np.fft.rfft(frame_windowed)

        magnitude = np.abs(X) / frame_length
        magnitude[1:] *= 2

        S[:, i] = 20 * np.log10(magnitude + 1e-10)

    time_centers = (np.arange(num_frames) * hop + frame_length / 2) / fs

    return time_centers, freqs, S


def plot_spectrogram_on_axis(ax, T, F, S, dynamic_range_db=60):
    """
    Rysuje spektrogram na podanym axes matplotlib.

    Parametry:
    ax (matplotlib.axes.Axes): obiekt osi
    T (np.ndarray): wektor czasu [s]
    F (np.ndarray): wektor częstotliwości [Hz]
    S (np.ndarray): macierz spektrogramu (dB)
    dynamic_range_db (float): zakres dynamiki do wyświetlenia (od max-... do max)

    Zwraca:
    im (matplotlib.image.AxesImage): obiekt do colorbar
    """
    vmin = np.max(S) - dynamic_range_db
    im = ax.pcolormesh(T, F, S, shading='auto', cmap='inferno', vmin=vmin, vmax=np.max(S))
    ax.set_xlabel('Czas [s]')
    ax.set_ylabel('Częstotliwość [Hz]')
    ax.set_title('Spektrogram')
    return im

def _compute_cepstrum(frame, fs):
    """
    Oblicza cepstrum rzeczywiste dla pojedynczej ramki.
    Cepstrum = IFFT( log(|FFT(frame)|^2) )
    Parametry:
    frame (np.ndarray): ramka sygnału (po okienkowaniu)
    fs (int): częstotliwość próbkowania [Hz]
    Zwraca:
    quefrency (np.ndarray): oś quefrency (czasu cepstralnego) [s]
    cepstrum (np.ndarray): wartość cepstrum
    """
    N = len(frame)

    X = np.fft.fft(frame)
    power_spec = np.abs(X) ** 2

    log_power = np.log(power_spec + 1e-10)

    c = np.fft.ifft(log_power).real

    quefrency = np.arange(N) / fs

    return quefrency, c


def estimate_pitch_cepstrum(frame, fs, min_freq=50, max_freq=500):
    """
    Estymacja tonu podstawowego (pitch) metodą cepstralną.
    Poszukuje piku w cepstrum w zakresie odpowiadającym okresom.
    Parametry:
    frame (np.ndarray): ramka sygnału (po okienkowaniu)
    fs (int): częstotliwość próbkowania [Hz]
    min_freq (float): minimalna spodziewana częstotliwość [Hz]
    max_freq (float): maksymalna spodziewana częstotliwość [Hz]
    Zwraca:
    pitch (float): estymowana częstotliwość podstawowa [Hz] lub 0
    confidence (float): miara ufności (0-1)
    """
    quefrency, c = _compute_cepstrum(frame, fs)

    # Zakres queffrency odpowiadający okresom: T = 1/f
    min_period = 1.0 / max_freq
    max_period = 1.0 / min_freq

    # Indeksy w zakresie
    idx_min = int(min_period * fs)
    idx_max = int(max_period * fs)

    if idx_min < 0:
        idx_min = 0
    if idx_max >= len(quefrency):
        idx_max = len(quefrency) - 1

    if idx_min >= idx_max:
        return 0.0, 0.0

    # Wycięcie interesującego fragmentu cepstrum
    c_roi = c[idx_min:idx_max + 1]
    quef_roi = quefrency[idx_min:idx_max + 1]

    max_idx = np.argmax(c_roi)
    best_quef = quef_roi[max_idx]
    peak_value = c_roi[max_idx]

    # Ufność: stosunek piku do średniej
    mean_val = np.mean(c_roi)
    confidence = (peak_value - mean_val) / (peak_value + 1e-6)
    confidence = max(0.0, min(1.0, confidence))

    if best_quef > 0 and confidence > 0.2:
        pitch = 1.0 / best_quef
        if min_freq <= pitch <= max_freq:
            return pitch, confidence

    return 0.0, 0.0


def plot_cepstrum_on_axis(ax, quefrency, cepstrum, pitch=None):
    """
    Rysuje cepstrum na podanym axis.
    Parametry:
    ax (matplotlib.axes.Axes): obiekt osi
    quefrency (np.ndarray): oś queffrency [s] lub [ms]
    cepstrum (np.ndarray): wartości cepstrum
    pitch (float or None): opcjonalny pitch do zaznaczenia
    """
    quefrency_ms = quefrency * 1000

    ax.plot(quefrency_ms, cepstrum, 'b-', linewidth=1)
    ax.set_xlabel('Quefrency [ms]')
    ax.set_ylabel('Cepstrum')
    ax.set_title('Cepstrum rzeczywiste')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(quefrency_ms) * 0.5)  # ograniczenie do pierwszych 50% queffrency

    if pitch is not None and pitch > 0:
        period_ms = 1000.0 / pitch
        ax.axvline(x=period_ms, color='r', linestyle='--', alpha=0.7,
                   label=f'Pitch = {pitch:.1f} Hz (T = {period_ms:.2f} ms)')
        ax.legend()


def find_formants_peak_picking(spectrum, freqs, sample_rate=None, n_formants=3, freq_range=(200, 3500)):
    """
    Wyznacza formaty metodą peak picking (znajdowanie najwyższych pików w widmie).
    Parametry:
    spectrum (np.ndarray): widmo amplitudowe (|X|) - 1D
    freqs (np.ndarray): odpowiadające im częstotliwości [Hz] - 1D
    sample_rate (int): częstotliwość próbkowania (nieużywany, ale zostawiam dla zgodności z LPC)
    n_formants (int): liczba formatów do wyznaczenia (domyślnie 3)
    freq_range (tuple): zakres częstotliwości do przeszukania (min, max) [Hz]
    Zwraca:
    list: lista częstotliwości formatów [F1, F2, F3, ...] w Hz
    """
    from scipy.signal import find_peaks
    from scipy.ndimage import uniform_filter1d

    mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
    freqs_roi = freqs[mask]
    spectrum_roi = spectrum[mask]

    if len(spectrum_roi) == 0:
        return [0.0] * n_formants

    # Wygładzenie widma (średnia ruchoma z oknem ~5-7 punktów)
    # Usuwa małe piki harmoniczne, zostawia główne wzniesienia (formanty)
    window_size = max(3, len(spectrum_roi) // 100)  # dynamiczny rozmiar
    if window_size % 2 == 0:
        window_size += 1  # nieparzysty dla uniform_filter1d
    spectrum_smooth = uniform_filter1d(spectrum_roi, size=window_size, mode='reflect')

    # Znajdź piki w wygładzonym widmie
    # Parametry:
    # - height: minimalna wysokość piku (10% maksimum)
    # - distance: minimalna odległość między pikami (200 Hz)
    # - prominence: jak bardzo pik odstaje od otoczenia
    min_height = np.max(spectrum_smooth) * 0.1
    peaks, properties = find_peaks(
        spectrum_smooth,
        height=min_height,
        distance=int(200 / np.mean(np.diff(freqs_roi))),  # ~200 Hz w jednostkach indeksów
        prominence=np.max(spectrum_smooth) * 0.05
    )

    if len(peaks) == 0:
        return [0.0] * n_formants

    # Pobierz wysokości pików
    peak_heights = properties['peak_heights']

    # Sortuj piki według wysokości (malejąco)
    sorted_indices = np.argsort(peak_heights)[::-1]

    # Weź n najwyższych pików
    formants = []
    for i in sorted_indices[:n_formants]:
        if peaks[i] < len(freqs_roi):
            formants.append(freqs_roi[peaks[i]])

    while len(formants) < n_formants:
        formants.append(0.0)

    formants.sort()
    return formants


def compute_formants_peak_picking(frame, fs, window_type='hamming', n_formants=3):
    """
    Wyznacza formaty dla pojedynczej ramki sygnału (peak picking).
    Parametry:
    frame (np.ndarray): ramka sygnału
    fs (int): częstotliwość próbkowania [Hz]
    window_type (str): typ okna do FFT
    n_formants (int): liczba formatów do wyznaczenia
    Zwraca:
    list: [F1, F2, F3, ...] w Hz
    """
    from soundviewer.spectrum import compute_spectrum_for_signal

    freqs, spectrum = compute_spectrum_for_signal(frame, fs, window_type=window_type)
    formants = find_formants_peak_picking(spectrum, freqs, fs, n_formants)
    return formants


def plot_spectrum_with_formants(ax, freqs, spectrum_db, formants, title="Widmo z zaznaczonymi formatami"):
    """
    Rysuje widmo z zaznaczonymi formatami.

    Parametry:
    ax (matplotlib.axes.Axes): obiekt osi
    freqs (np.ndarray): częstotliwości [Hz]
    spectrum_db (np.ndarray): widmo w dB
    formants (list): lista formatów [F1, F2, F3, ...]
    title (str): tytuł wykresu
    """
    # Rysowanie widma
    ax.plot(freqs, spectrum_db, 'b-', linewidth=1, alpha=0.7, label='Widmo')

    # Kolory dla formatów
    colors = ['red', 'orange', 'green', 'purple', 'brown']
    labels = ['F1', 'F2', 'F3', 'F4', 'F5']

    # Zaznaczenie formatów pionowymi liniami
    for i, f in enumerate(formants):
        if f > 0 and f < max(freqs):
            ax.axvline(
                x=f,
                color=colors[i % len(colors)],
                linestyle='--',
                linewidth=1.5,
                alpha=0.8,
                label=f'{labels[i]} = {f:.0f} Hz'
            )

    # Adnotacja tekstowa z wartościami
    if any(f > 0 for f in formants[:3]):
        text = "Formanty: "
        for i, f in enumerate(formants[:3]):
            if f > 0:
                text += f"F{i + 1}={f:.0f}Hz  "
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    ax.set_xlabel('Częstotliwość [Hz]')
    ax.set_ylabel('Amplituda [dB]')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, min(5000, max(freqs)))
    ax.legend(loc='upper right', fontsize=8)


def analyze_frame_advanced(frame, fs, window_type='hamming'):
    """
    Kompleksowa analiza zaawansowana pojedynczej ramki.
    Oblicza cepstrum/pitch oraz formaty.
    Parametry:
    frame (np.ndarray): ramka sygnału
    fs (int): częstotliwość próbkowania [Hz]
    window_type (str): typ okna do wstępnego okienkowania
    Zwraca:
    dict: {
        'pitch_cepstrum': float,
        'pitch_confidence': float,
        'quefrency': np.ndarray,
        'cepstrum': np.ndarray,
        'formants_lpc': list,
        'formants_peaks': list
    }
    """
    from soundviewer.window_functions import apply_window

    # Okienkowanie
    frame_windowed = apply_window(frame, window_type)

    # Cepstrum
    quefrency, cepstrum = _compute_cepstrum(frame_windowed, fs)
    pitch, confidence = estimate_pitch_cepstrum(frame_windowed, fs)

    # Formanty
    formants = compute_formants_peak_picking(frame, fs)

    return {
        'pitch_cepstrum': pitch,
        'pitch_confidence': confidence,
        'quefrency': quefrency,
        'cepstrum': cepstrum,
        'formants_peaks': formants
    }
