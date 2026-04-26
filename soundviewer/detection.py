import numpy as np


def detect_silence(volume, zcr, volume_threshold, zcr_threshold):
    """
    Detekcja ciszy (SR - Silent Ratio).
    """
    silence_mask = (volume < volume_threshold) & (zcr < zcr_threshold)
    return silence_mask


def classify_voiced_unvoiced(volume, zcr, volume_threshold_ratio, voiced_zcr_threshold, unvoiced_zcr_threshold):
    """
    Klasyfikacja ramek na dźwięczne (voiced) i bezdźwięczne (unvoiced).
    """
    volume_threshold = volume_threshold_ratio * np.max(volume)

    voiced_mask = (volume > volume_threshold) & (zcr < voiced_zcr_threshold)
    unvoiced_mask = (zcr > unvoiced_zcr_threshold)

    return voiced_mask, unvoiced_mask


def classify_voiced_unvoiced_with_silence(volume, zcr, silence_mask, volume_threshold_ratio, voiced_zcr_threshold, unvoiced_zcr_threshold):
    """
    Klasyfikacja dźwięczne/bezdźwięczne z uwzględnieniem ciszy.
    Ramki oznaczone jako cisza nie są klasyfikowane.
    """
    voiced_mask, unvoiced_mask = classify_voiced_unvoiced(
        volume, zcr, volume_threshold_ratio, voiced_zcr_threshold, unvoiced_zcr_threshold
    )

    voiced_mask = voiced_mask & ~silence_mask
    unvoiced_mask = unvoiced_mask & ~silence_mask

    return voiced_mask, unvoiced_mask


def compute_voicing_statistics(voiced_mask, unvoiced_mask, silence_mask, frame_duration_sec):
    """
    Oblicza statystyki dotyczące fragmentów dźwięcznych, bezdźwięcznych i ciszy.
    """
    num_frames = len(voiced_mask)

    num_voiced = np.sum(voiced_mask)
    num_unvoiced = np.sum(unvoiced_mask)
    num_silence = np.sum(silence_mask)

    return {
        'num_frames_total': num_frames,
        'num_voiced_frames': num_voiced,
        'num_unvoiced_frames': num_unvoiced,
        'num_silence_frames': num_silence,
        'voiced_percent': 100 * num_voiced / num_frames if num_frames > 0 else 0,
        'unvoiced_percent': 100 * num_unvoiced / num_frames if num_frames > 0 else 0,
        'silence_percent': 100 * num_silence / num_frames if num_frames > 0 else 0,
        'voiced_time_sec': num_voiced * frame_duration_sec,
        'unvoiced_time_sec': num_unvoiced * frame_duration_sec,
        'silence_time_sec': num_silence * frame_duration_sec,
    }