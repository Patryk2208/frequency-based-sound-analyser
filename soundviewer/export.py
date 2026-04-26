import csv
import os
from datetime import datetime

from soundviewer.clip_analysis import classify_audio_type


def export_full_report(filepath, audio_filename, frame_data, clip_features, sample_rate, duration):
    """
    Eksportuje pełny raport analizy do pliku (automatycznie wykrywa format po rozszerzeniu).
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == '.csv':
        _export_csv(filepath, audio_filename, frame_data, clip_features, sample_rate, duration)
    elif ext == '.md':
        _export_markdown(filepath, audio_filename, frame_data, clip_features, sample_rate, duration)
    else:
        _export_txt(filepath, audio_filename, frame_data, clip_features, sample_rate, duration)


def _export_txt(filepath, audio_filename, frame_data, clip_features, sample_rate, duration):
    """Eksport do pliku TXT."""

    verdict = classify_audio_type(clip_features)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("RAPORT ANALIZY SYGNAŁU AUDIO\n")
        f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")

        # Podstawowe informacje
        f.write("=== PODSTAWOWE INFORMACJE ===\n")
        f.write(f"Plik: {audio_filename}\n")
        f.write(f"Częstotliwość próbkowania: {sample_rate} Hz\n")
        f.write(f"Czas trwania: {duration:.2f} s\n")
        f.write(f"Liczba ramek: {clip_features.get('num_frames', 0)}\n")
        f.write(f"Długość ramki: {clip_features.get('frame_duration_ms', 25):.0f} ms\n\n")

        # Klasyfikacja
        f.write("=== KLASYFIKACJA ===\n")
        f.write(f"Typ nagrania: {verdict['type'].upper()}\n")
        if verdict['gender']:
            f.write(f"Głos: {verdict['gender']}\n")
        f.write(f"Pewność: {verdict['confidence']}\n")
        f.write("Podstawy klasyfikacji:\n")
        for detail in verdict['details']:
            f.write(f"  - {detail}\n")
        f.write("\n")

        # Parametry klipu
        f.write("=== PARAMETRY KLIPU ===\n")

        f.write("\n--- Głośność (Volume) ---\n")
        f.write(f"Średnia: {clip_features.get('volume_mean', 0):.6f}\n")
        f.write(f"Odchylenie: {clip_features.get('volume_std', 0):.6f}\n")
        f.write(f"VSTD: {clip_features.get('VSTD', 0):.6f}\n")
        f.write(f"VDR: {clip_features.get('VDR', 0):.4f}\n")
        f.write(f"VU (falistość): {clip_features.get('VU', 0):.4f}\n")

        f.write("\n--- Energia (STE) ---\n")
        f.write(f"Średnia: {clip_features.get('ste_mean', 0):.6f}\n")
        f.write(f"LSTER: {clip_features.get('LSTER', 0):.4f}\n")

        f.write("\n--- ZCR ---\n")
        f.write(f"Średnia: {clip_features.get('zcr_mean', 0):.4f}\n")
        f.write(f"Odchylenie: {clip_features.get('zcr_std', 0):.4f}\n")
        f.write(f"HZCRR: {clip_features.get('HZCRR', 0):.4f}\n")

        f.write("\n--- Pitch ---\n")
        f.write(f"Średni (dźwięczne): {clip_features.get('pitch_mean', 0):.1f} Hz\n")
        f.write(f"Odchylenie: {clip_features.get('pitch_std', 0):.1f} Hz\n")
        f.write(f"Zakres: {clip_features.get('pitch_min', 0):.0f} - {clip_features.get('pitch_max', 0):.0f} Hz\n")

        f.write("\n--- Voicing ---\n")
        f.write(f"Dźwięczne: {clip_features.get('voiced_percent', 0):.1f}%\n")
        f.write(f"Bezdźwięczne: {clip_features.get('unvoiced_percent', 0):.1f}%\n")
        f.write(f"Cisza: {clip_features.get('silence_percent', 0):.1f}%\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("KONIEC RAPORTU\n")

    print(f"Zapisano raport TXT: {filepath}")


def _export_csv(filepath, audio_filename, frame_data, clip_features, sample_rate, duration):
    """Eksport do pliku CSV (dane ramkowe + podsumowanie w osobnym arkuszu)."""

    # Główny plik CSV z danymi ramkowymi
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Nagłówek z metadanymi
        writer.writerow(['# Raport analizy audio'])
        writer.writerow(['# Plik:', audio_filename])
        writer.writerow(['# Data:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
        writer.writerow(['# Częstotliwość próbkowania:', sample_rate, 'Hz'])
        writer.writerow(['# Czas trwania:', f'{duration:.2f}', 's'])
        writer.writerow([])

        # Klasyfikacja
        verdict = classify_audio_type(clip_features)
        writer.writerow(['# KLASYFIKACJA'])
        writer.writerow(['# Typ:', verdict['type']])
        if verdict['gender']:
            writer.writerow(['# Głos:', verdict['gender']])
        writer.writerow(['# Pewność:', verdict['confidence']])
        writer.writerow([])

        # Nagłówki kolumn
        writer.writerow([
            'ramka', 'czas[s]', 'volume', 'ste', 'zcr', 'pitch[Hz]',
            'cisza', 'dzwieczne', 'bezdzwieczne'
        ])

        # Dane ramkowe
        for i in range(frame_data['num_frames']):
            writer.writerow([
                i,
                f"{frame_data['time_centers'][i]:.3f}",
                f"{frame_data['volume'][i]:.6f}",
                f"{frame_data['ste'][i]:.6f}",
                f"{frame_data['zcr'][i]:.6f}",
                f"{frame_data['pitch'][i]:.1f}" if frame_data['pitch'][i] > 0 else "0",
                1 if frame_data['silence_mask'][i] else 0,
                1 if frame_data['voiced_mask'][i] else 0,
                1 if frame_data['unvoiced_mask'][i] else 0
            ])

    print(f"Zapisano raport CSV: {filepath}")


def _export_markdown(filepath, audio_filename, frame_data, clip_features, sample_rate, duration):
    """Eksport do pliku Markdown (ładne formatowanie)."""

    verdict = classify_audio_type(clip_features)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# Raport analizy audio\n\n")
        f.write(f"**Data:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"**Plik:** `{audio_filename}`  \n")
        f.write(f"**Częstotliwość próbkowania:** {sample_rate} Hz  \n")
        f.write(f"**Czas trwania:** {duration:.2f} s  \n\n")

        f.write("---\n\n")

        # Klasyfikacja
        f.write("## 🎯 Klasyfikacja\n\n")
        f.write(f"| Parametr | Wartość |\n")
        f.write(f"|----------|--------|\n")
        f.write(f"| Typ nagrania | **{verdict['type'].upper()}** |\n")
        if verdict['gender']:
            f.write(f"| Głos | {verdict['gender']} |\n")
        f.write(f"| Pewność | {verdict['confidence']} |\n\n")

        f.write("**Podstawy klasyfikacji:**\n")
        for detail in verdict['details']:
            f.write(f"- {detail}\n")
        f.write("\n")

        f.write("---\n\n")

        # Parametry klipu
        f.write("## 📊 Parametry klipu\n\n")

        f.write("### Głośność (Volume)\n")
        f.write(f"- Średnia: `{clip_features.get('volume_mean', 0):.6f}`\n")
        f.write(f"- Odchylenie: `{clip_features.get('volume_std', 0):.6f}`\n")
        f.write(f"- VSTD: `{clip_features.get('VSTD', 0):.6f}`\n")
        f.write(f"- VDR: `{clip_features.get('VDR', 0):.4f}`\n")
        f.write(f"- VU (falistość): `{clip_features.get('VU', 0):.4f}`\n\n")

        f.write("### Energia (STE)\n")
        f.write(f"- Średnia: `{clip_features.get('ste_mean', 0):.6f}`\n")
        f.write(f"- LSTER: `{clip_features.get('LSTER', 0):.4f}`\n")

        f.write("### ZCR\n")
        f.write(f"- Średnia: `{clip_features.get('zcr_mean', 0):.4f}`\n")
        f.write(f"- Odchylenie: `{clip_features.get('zcr_std', 0):.4f}`\n")
        f.write(f"- HZCRR: `{clip_features.get('HZCRR', 0):.4f}`\n\n")

        f.write("### Pitch\n")
        f.write(f"- Średni (dźwięczne): `{clip_features.get('pitch_mean', 0):.1f}` Hz\n")
        f.write(f"- Odchylenie: `{clip_features.get('pitch_std', 0):.1f}` Hz\n")
        f.write(
            f"- Zakres: `{clip_features.get('pitch_min', 0):.0f}` - `{clip_features.get('pitch_max', 0):.0f}` Hz\n\n")

        f.write("### Voicing\n")
        f.write(f"- Dźwięczne: `{clip_features.get('voiced_percent', 0):.1f}%`\n")
        f.write(f"- Bezdźwięczne: `{clip_features.get('unvoiced_percent', 0):.1f}%`\n")
        f.write(f"- Cisza: `{clip_features.get('silence_percent', 0):.1f}%`\n\n")

        f.write("---\n\n")
        f.write(f"*Raport wygenerowany automatycznie przez SoundViewer*")

    print(f"Zapisano raport Markdown: {filepath}")