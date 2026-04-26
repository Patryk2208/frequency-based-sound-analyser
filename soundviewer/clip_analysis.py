import numpy as np


def compute_clip_features(frame_features, sample_rate, frame_duration_sec):
    """
    Oblicza wszystkie parametry klipu na podstawie cech ramkowych.
    """
    volume = frame_features['volume']
    ste = frame_features['ste']
    zcr = frame_features['zcr']
    pitch = frame_features['pitch']
    voiced_mask = frame_features['voiced_mask']
    silence_mask = frame_features['silence_mask']
    time_centers = frame_features['time_centers']

    num_frames = len(volume)

    # ==================== 1. BAZUJĄCE NA GŁOŚNOŚCI ====================

    # VSTD - odchylenie standardowe normalizowane przez max volume
    v_std = np.std(volume)
    v_max = np.max(volume)
    vstd = v_std / v_max if v_max > 0 else 0

    # VDR - Volume Dynamic Range
    v_min = np.min(volume)
    vdr = (v_max - v_min) / v_max if v_max > 0 else 0

    # VU - Volume Undulation (falistość głośności)
    vu = 0
    if num_frames > 2:
        for i in range(1, num_frames - 1):
            if (volume[i] > volume[i - 1] and volume[i] > volume[i + 1]) or \
                    (volume[i] < volume[i - 1] and volume[i] < volume[i + 1]):
                vu += 1
        vu = vu / num_frames

    # ==================== 2. BAZUJĄCE NA ENERGII ====================

    # LSTER - Low Short Time Energy Ratio
    # Okno 1 sekundowe
    window_frames = int(1.0 / frame_duration_sec)
    if window_frames < 1:
        window_frames = 1

    lster_values = []
    for i in range(num_frames):
        # Okno wokół ramki i
        start = max(0, i - window_frames // 2)
        end = min(num_frames, i + window_frames // 2 + 1)
        av_ste = np.mean(ste[start:end])

        # Liczba ramek z STE < 50% średniej
        low_count = np.sum(ste[start:end] < 0.5 * av_ste)
        lster_values.append(low_count / (end - start))

    lster = np.mean(lster_values)

    # ==================== 3. BAZUJĄCE NA ZCR ====================

    # ZSTD - Standard Deviation of ZCR
    zstd = np.std(zcr)

    # HZCRR - High Zero Crossing Rate Ratio
    hzcrr_values = []
    for i in range(num_frames):
        start = max(0, i - window_frames // 2)
        end = min(num_frames, i + window_frames // 2 + 1)
        av_zcr = np.mean(zcr[start:end])

        # Liczba ramek z ZCR > 1.5 * średnia
        high_count = np.sum(zcr[start:end] > 1.5 * av_zcr)
        hzcrr_values.append(high_count / (end - start))

    hzcrr = np.mean(hzcrr_values)

    # ==================== 4. STATYSTYKI PODSTAWOWE ====================

    # Statystyki volume
    volume_mean = np.mean(volume)
    volume_std = np.std(volume)
    volume_max = v_max
    volume_min = v_min

    # Statystyki STE
    ste_mean = np.mean(ste)
    ste_std = np.std(ste)
    ste_max = np.max(ste)
    ste_min = np.min(ste)

    # Statystyki ZCR
    zcr_mean = np.mean(zcr)
    zcr_std = zstd
    zcr_max = np.max(zcr)
    zcr_min = np.min(zcr)

    # Statystyki pitch (tylko dla ramek dźwięcznych)
    pitch_voiced = pitch[voiced_mask] if np.any(voiced_mask) else []
    if len(pitch_voiced) > 0:
        pitch_mean = np.mean(pitch_voiced)
        pitch_std = np.std(pitch_voiced)
        pitch_median = np.median(pitch_voiced)
        pitch_min = np.min(pitch_voiced)
        pitch_max = np.max(pitch_voiced)
    else:
        pitch_mean = 0
        pitch_std = 0
        pitch_median = 0
        pitch_min = 0
        pitch_max = 0

    # ==================== 5. STATYSTYKI VOICING ====================

    num_voiced = np.sum(voiced_mask)
    num_silence = np.sum(silence_mask)
    num_unvoiced = num_frames - num_voiced - num_silence

    voiced_percent = 100 * num_voiced / num_frames if num_frames > 0 else 0
    unvoiced_percent = 100 * num_unvoiced / num_frames if num_frames > 0 else 0
    silence_percent = 100 * num_silence / num_frames if num_frames > 0 else 0

    # ==================== 6. ZMIENNOŚĆ W CZASIE ====================

    # Zmienność energii (dla klasyfikacji mowa/muzyka)
    energy_variability = ste_std / ste_mean if ste_mean > 0 else 0

    # ==================== 7. Dodatkowe ====================
    # Pobierz dodatkowe parametry
    crest = frame_features.get('crest_factor', np.zeros(num_frames))
    harmonicity = frame_features.get('harmonicity', np.zeros(num_frames))

    # Statystyki Crest Factor
    crest_mean = np.mean(crest)
    crest_std = np.std(crest)
    crest_max = np.max(crest)

    # Statystyki Harmonicity (tylko dla dźwięcznych)
    harmonicity_voiced = harmonicity[voiced_mask] if np.any(voiced_mask) else []
    if len(harmonicity_voiced) > 0:
        harmonicity_mean = np.mean(harmonicity_voiced)
        harmonicity_std = np.std(harmonicity_voiced)
    else:
        harmonicity_mean = 0
        harmonicity_std = 0

    # ==================== ZBIERZ WSZYSTKIE PARAMETRY ====================

    clip_features = {
        # Podstawowe
        'num_frames': num_frames,
        'frame_duration_ms': frame_duration_sec * 1000,

        # Volume
        'volume_mean': volume_mean,
        'volume_std': volume_std,
        'volume_max': volume_max,
        'volume_min': volume_min,
        'VSTD': vstd,
        'VDR': vdr,
        'VU': vu,

        # STE
        'ste_mean': ste_mean,
        'ste_std': ste_std,
        'ste_max': ste_max,
        'ste_min': ste_min,
        'LSTER': lster,

        # ZCR
        'zcr_mean': zcr_mean,
        'zcr_std': zstd,
        'zcr_max': zcr_max,
        'zcr_min': zcr_min,
        'HZCRR': hzcrr,

        # Pitch
        'pitch_mean': pitch_mean,
        'pitch_std': pitch_std,
        'pitch_median': pitch_median,
        'pitch_min': pitch_min,
        'pitch_max': pitch_max,

        # Voicing
        'voiced_percent': voiced_percent,
        'unvoiced_percent': unvoiced_percent,
        'silence_percent': silence_percent,
        'num_voiced_frames': num_voiced,
        'num_unvoiced_frames': num_unvoiced,
        'num_silence_frames': num_silence,

        # Zmienność
        'energy_variability': energy_variability,

        # Dodatkowe
        'crest_factor_mean': crest_mean,
        'crest_factor_std': crest_std,
        'crest_factor_max': crest_max,
        'harmonicity_mean': harmonicity_mean,
        'harmonicity_std': harmonicity_std,
    }

    return clip_features



def classify_audio_type(clip_features):
    voiced_pct = clip_features.get('voiced_percent', 0)
    unvoiced_pct = clip_features.get('unvoiced_percent', 0)
    silence_pct = clip_features.get('silence_percent', 0)
    lster = clip_features.get('LSTER', 0)
    energy_var = clip_features.get('energy_variability', 0)
    pitch_std = clip_features.get('pitch_std', 0)
    pitch_mean = clip_features.get('pitch_mean', 0)
    crest_mean = clip_features.get('crest_factor_mean', 0)
    crest_std = clip_features.get('crest_factor_std', 0)
    harmonicity_mean = clip_features.get('harmonicity_mean', 0)
    hzcrr = clip_features.get('HZCRR', 0)

    result = {
        'type': 'unknown',
        'gender': None,
        'confidence': 'low',
        'details': [],
        'scores': {}
    }

    # ===== MOWA vs MUZYKA =====

    # Cechy charakterystyczne dla MOWY:
    speech_score = 0
    # 1. Wysoki LSTER (dużo przerw)
    if lster > 0.25:
        speech_score += 2
        result['details'].append(f"LSTER={lster:.2f} (>0.25) – typowe dla mowy")
    elif lster < 0.15:
        speech_score -= 1

    # 2. Wysoka zmienność energii
    if energy_var > 0.4:
        speech_score += 2
        result['details'].append(f"Zmienność energii={energy_var:.2f} (>0.4) – typowa dla mowy")
    elif energy_var < 0.2:
        speech_score -= 1

    # 3. Wysoka zmienność pitch (intonacja)
    if pitch_std > 30:
        speech_score += 2
        result['details'].append(f"Zmienność pitch={pitch_std:.1f} Hz (>30) – typowa dla mowy")
    elif pitch_std < 15 and pitch_mean > 0:
        speech_score -= 1

    # 4. Wysoki HZCRR (dużo bezdźwięcznych)
    if hzcrr > 0.25:
        speech_score += 1
        result['details'].append(f"HZCRR={hzcrr:.2f} (>0.25) – typowe dla mowy")

    # 5. Dużo ciszy
    if silence_pct > 15:
        speech_score += 1

    # Cechy charakterystyczne dla MUZYKI:
    music_score = 0
    # 1. Niski LSTER (ciągły dźwięk)
    if lster < 0.15:
        music_score += 2
        result['details'].append(f"LSTER={lster:.2f} (<0.15) – typowe dla muzyki")

    # 2. Niska zmienność energii
    if energy_var < 0.25:
        music_score += 2
        result['details'].append(f"Zmienność energii={energy_var:.2f} (<0.25) – typowa dla muzyki")

    # 3. Stabilny pitch (mała zmienność)
    if pitch_std < 20 and pitch_mean > 0:
        music_score += 2
        result['details'].append(f"Zmienność pitch={pitch_std:.1f} Hz (<20) – stabilny ton")

    # 4. Wysoka harmonicity (czyste tony)
    if harmonicity_mean > 0.6:
        music_score += 3
        result['details'].append(f"Harmonicity={harmonicity_mean:.2f} (>0.6) – czysty ton")

    # 5. Wysoki Crest Factor (uderzenia/perkusja)
    if crest_mean > 2.5:
        music_score += 1
        result['details'].append(f"Crest Factor={crest_mean:.2f} (>2.5) – obecność uderzeń")

    # 6. Mało ciszy
    if silence_pct < 10:
        music_score += 1

    result['scores'] = {'speech': speech_score, 'music': music_score}

    # ===== DECYZJA =====

    if silence_pct > 50:
        result['type'] = 'cisza'
        result['confidence'] = 'high'
    elif speech_score > music_score + 2:
        result['type'] = 'mowa'
        result['confidence'] = 'high' if speech_score - music_score > 4 else 'medium'

        # Określenie płci
        if 80 < pitch_mean < 150:
            result['gender'] = 'męski'
        elif 150 < pitch_mean < 250:
            result['gender'] = 'żeński'
        elif pitch_mean > 0:
            result['gender'] = 'nieokreślony'

    elif music_score > speech_score + 2:
        result['type'] = 'muzyka'
        result['confidence'] = 'high' if music_score - speech_score > 4 else 'medium'

        # Podtyp muzyki
        if crest_mean > 3:
            result['subtype'] = 'perkusyjna/rytmiczna'
        elif harmonicity_mean > 0.7:
            result['subtype'] = 'tonalna (instrument melodyczny)'
        else:
            result['subtype'] = 'mieszana'
    else:
        result['type'] = 'mieszane (mowa + muzyka)'
        result['confidence'] = 'low'

    return result