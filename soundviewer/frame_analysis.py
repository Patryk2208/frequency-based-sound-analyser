import numpy as np

def segment_frames(signal, frame_length):
    """
    Podzial sygnalu na ramki
    """
    signal_length = len(signal)
    num_frames = signal_length // frame_length

    if num_frames == 0:
        raise ValueError(f"Sygnał za krótki: {signal_length} próbek, "
                         f"frame_length={frame_length}")

    trimmed = signal[:num_frames * frame_length]
    frames = trimmed.reshape(num_frames, frame_length)

    frame_starts = np.arange(num_frames) * frame_length

    return frames, frame_starts

def compute_ste(frames):
    return np.sum(frames ** 2, axis=1)


def compute_volume(frames):
    ste = compute_ste(frames)
    frame_length = frames.shape[1]
    return np.sqrt(ste / frame_length)


def compute_zcr(frames):
    num_frames, frame_length = frames.shape
    zcr = np.zeros(num_frames)

    for i in range(num_frames):
        frame = frames[i]
        sign_changes = np.sum(np.abs(np.diff(np.sign(frame)))) / 2
        zcr[i] = sign_changes / (frame_length - 1)

    return zcr


# ==================== AUTOKORELACJA I AMDF ====================

def compute_autocorrelation(frame, max_lag=None):
    """
    Autokorelacja dla pojedynczej ramki.
    """
    N = len(frame)
    if max_lag is None:
        max_lag = N // 2

    autocorr = np.zeros(max_lag)

    autocorr[0] = np.sum(frame * frame)
    for k in range(1, max_lag):
        autocorr[k] = np.sum(frame[:-k] * frame[k:])

    lags = np.arange(max_lag)
    return lags, autocorr


def compute_amdf(frame, max_lag=None):
    """
    AMDF (Average Magnitude Difference Function).
    """
    N = len(frame)
    if max_lag is None:
        max_lag = N // 2

    amdf = np.zeros(max_lag)

    for k in range(1, max_lag):
        amdf[k] = np.sum(np.abs(frame[k:] - frame[:-k]))

    lags = np.arange(max_lag)
    return lags, amdf


def estimate_pitch_autocorr(frame, sample_rate, min_freq=50, max_freq=500):
    """
    Estymacja tonu podstawowego metodą autokorelacji.
    """
    N = len(frame)
    min_lag = int(sample_rate / max_freq)
    max_lag = int(sample_rate / min_freq)

    if max_lag >= N:
        max_lag = N // 2

    if min_lag >= max_lag:
        return 0.0, 0.0

    lags, autocorr = compute_autocorrelation(frame, max_lag)

    # Ograniczenie do zakresu
    valid_idx = np.where((lags >= min_lag) & (lags < max_lag))[0]

    if len(valid_idx) == 0:
        return 0.0, 0.0

    valid_autocorr = autocorr[valid_idx]
    valid_lags = lags[valid_idx]

    # Normalizacja
    r0 = autocorr[0] if autocorr[0] > 0 else 1
    normalized = valid_autocorr / r0

    max_idx = np.argmax(normalized)
    best_lag = valid_lags[max_idx]
    confidence = normalized[max_idx]

    if best_lag > 0 and confidence > 0.3:
        pitch = sample_rate / best_lag
        return pitch, confidence

    return 0.0, 0.0


def estimate_pitch_amdf(frame, sample_rate, min_freq=50, max_freq=500):
    """
    Estymacja tonu podstawowego metodą AMDF.
    """
    N = len(frame)
    min_lag = int(sample_rate / max_freq)
    max_lag = int(sample_rate / min_freq)

    if max_lag >= N:
        max_lag = N // 2

    if min_lag >= max_lag:
        return 0.0, 0.0

    lags, amdf = compute_amdf(frame, max_lag)

    # Ograniczenie do zakresu
    valid_idx = np.where((lags >= min_lag) & (lags < max_lag))[0]

    if len(valid_idx) == 0:
        return 0.0, 0.0

    valid_amdf = amdf[valid_idx]
    valid_lags = lags[valid_idx]

    # Znajdź minimum
    min_idx = np.argmin(valid_amdf)
    best_lag = valid_lags[min_idx]

    # Ufność na podstawie głębokości minimum
    max_amdf = np.max(valid_amdf)
    if max_amdf > 0:
        confidence = 1 - (valid_amdf[min_idx] / max_amdf)
    else:
        confidence = 0.0

    if best_lag > 0 and confidence > 0.3:
        pitch = sample_rate / best_lag
        return pitch, confidence

    return 0.0, 0.0


def compute_crest_factor(frames):
    """
    Crest Factor = max(|x|) / RMS
    """
    volume = compute_volume(frames)
    max_amp = np.max(np.abs(frames), axis=1)
    crest = max_amp / (volume + 1e-6)
    return crest


def compute_harmonicity_from_ac(frame, max_lag=None):
    """
    Harmonicity = max_{k>0} R_n(k) / R_n(0)
    """
    lags, autocorr = compute_autocorrelation(frame, max_lag)
    r0 = autocorr[0]
    if r0 == 0:
        return 0.0
    max_ac = np.max(autocorr[1:]) if len(autocorr) > 1 else 0
    return max_ac / r0