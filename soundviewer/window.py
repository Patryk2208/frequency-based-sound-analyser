import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np
import os

from audio_loader import load_audio
from frame_analysis import (
    segment_frames,
    compute_volume,
    compute_ste,
    compute_zcr, compute_crest_factor, compute_harmonicity_from_ac
)
from detection import detect_silence, classify_voiced_unvoiced_with_silence, compute_voicing_statistics
from soundviewer.clip_analysis import compute_clip_features
from soundviewer.export import export_full_report
from soundviewer.frame_analysis import estimate_pitch_autocorr, estimate_pitch_amdf


class AudioAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio Analyzer - Cechy sygnału w dziedzinie czasu")
        self.root.geometry("1200x700")

        # Zmienne stanu
        self.current_file = None
        self.sample_rate = None
        self.samples = None
        self.duration = None
        self.frame_data = None
        self.current_frame_marker = None

        # Parametry analizy
        self.frame_length_ms = tk.IntVar(value=25)
        self.silence_volume_threshold = tk.DoubleVar(value=0.01)
        self.silence_zcr_threshold = tk.DoubleVar(value=0.1)
        self.voiced_volume_ratio = tk.DoubleVar(value=0.05)
        self.voiced_zcr_threshold = tk.DoubleVar(value=0.2)
        self.unvoiced_zcr_threshold = tk.DoubleVar(value=0.25)

        # Parametry wykresu
        self.show_waveform = tk.BooleanVar(value=True)
        self.show_volume = tk.BooleanVar(value=True)
        self.show_ste = tk.BooleanVar(value=True)
        self.show_zcr = tk.BooleanVar(value=True)
        self.show_silence = tk.BooleanVar(value=True)
        self.show_pitch = tk.BooleanVar(value=False)

        # Tworzenie interfejsu
        self._create_menu()
        self._create_toolbar()
        self._create_main_panel()
        self._create_statusbar()

    # ==================== INTERFEJS ====================

    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)

        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Plik", menu=file_menu)
        file_menu.add_command(label="Otwórz plik...", command=self.open_file, accelerator="Ctrl+O")
        file_menu.add_separator()
        file_menu.add_command(label="Zamknij", command=self.root.quit)

        analyze_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Analiza", menu=analyze_menu)
        analyze_menu.add_command(label="Uruchom analizę", command=self.run_analysis)

        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Pomoc", menu=help_menu)
        help_menu.add_command(label="O programie", command=self.show_about)

    def _create_toolbar(self):
        toolbar = ttk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        ttk.Button(toolbar, text="📂 Otwórz", command=self.open_file).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="▶ Analizuj", command=self.run_analysis).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="💾 Eksportuj raport", command=self.export_report).pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(toolbar, text="Długość ramki:").pack(side=tk.LEFT)
        ttk.Entry(toolbar, textvariable=self.frame_length_ms, width=5).pack(side=tk.LEFT)
        ttk.Label(toolbar, text="ms").pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Próg ciszy (Volume):").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.silence_volume_threshold, width=5).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Próg ciszy (ZCR):").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.silence_zcr_threshold, width=5).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Próg dzwiecznosci (Volume):").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.voiced_volume_ratio, width=5).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Próg dźwięczności (ZCR):").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.voiced_zcr_threshold, width=5).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Próg bezdźwięczności (ZCR):").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.unvoiced_zcr_threshold, width=5).pack(side=tk.LEFT)

    def _create_main_panel(self):
        main_panel = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_panel.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Lewa część: wykres + radio buttons
        left_frame = ttk.Frame(main_panel)
        main_panel.add(left_frame, weight=3)

        # Radio buttons nad wykresem
        radio_frame = ttk.LabelFrame(left_frame, text="Wyświetlane elementy")
        radio_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Checkbutton(radio_frame, text="Przebieg czasowy",
                        variable=self.show_waveform, command=self.redraw).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(radio_frame, text="Volume",
                        variable=self.show_volume, command=self.redraw).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(radio_frame, text="STE",
                        variable=self.show_ste, command=self.redraw).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(radio_frame, text="ZCR",
                        variable=self.show_zcr, command=self.redraw).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(radio_frame, text="Cisza (tło)",
                        variable=self.show_silence, command=self.redraw).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(radio_frame, text="Pitch",
                        variable=self.show_pitch, command=self.redraw).pack(side=tk.LEFT, padx=5)

        # Wykres
        plot_frame = ttk.Frame(left_frame)
        plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(figsize=(10, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()

        # Prawa część: parametry ramki + slider + podsumowanie
        right_frame = ttk.Frame(main_panel)
        main_panel.add(right_frame, weight=1)

        # Parametry wybranej ramki
        frame_info_frame = ttk.LabelFrame(right_frame, text="Parametry wybranej ramki")
        frame_info_frame.pack(fill=tk.X, pady=(0, 5))

        self.frame_info_text = tk.Text(frame_info_frame, height=6, width=30,
                                       font=("Consolas", 9), state=tk.DISABLED)
        self.frame_info_text.pack(fill=tk.BOTH, padx=5, pady=5)

        # Slider do wyboru ramki
        slider_frame = ttk.Frame(right_frame)
        slider_frame.pack(fill=tk.X, pady=5)

        ttk.Label(slider_frame, text="Wybór ramki:").pack(anchor=tk.W)
        self.frame_slider = tk.Scale(slider_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                     command=self.on_frame_select, state=tk.DISABLED)
        self.frame_slider.pack(fill=tk.X)

        # Podsumowanie (parametry klipu)
        summary_frame = ttk.LabelFrame(right_frame, text="Klip")
        summary_frame.pack(fill=tk.BOTH, expand=True, pady=(5, 0))

        self.summary_text = tk.Text(summary_frame, height=12, width=30,
                                    font=("Consolas", 9), state=tk.DISABLED)
        self.summary_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _create_statusbar(self):
        """Tworzy pasek stanu."""
        self.statusbar = ttk.Label(self.root, text="Gotowy", relief=tk.SUNKEN, anchor=tk.W)
        self.statusbar.pack(side=tk.BOTTOM, fill=tk.X)

    # ==================== AKCJE ====================

    def open_file(self):
        """Otwiera okno wyboru pliku WAV."""
        filepath = filedialog.askopenfilename(
            title="Wybierz plik audio",
            filetypes=[("Pliki WAV", "*.wav"), ("Wszystkie pliki", "*.*")]
        )

        if filepath:
            self.current_file = filepath
            self.statusbar.config(text=f"Wczytywanie: {os.path.basename(filepath)}...")
            self.root.update()

            try:
                self.sample_rate, self.samples, _, self.duration = load_audio(filepath, convert_to_mono=True)
                self.statusbar.config(text=f"Wczytano: {os.path.basename(filepath)} ({self.duration:.2f}s)")

                # Wyczyść dane analizy
                self.frame_data = None
                self.frame_slider.config(state=tk.DISABLED)

                # Narysuj tylko przebieg (bez parametrów)
                self.redraw()

            except Exception as e:
                messagebox.showerror("Błąd", f"Nie udało się wczytać pliku:\n{str(e)}")
                self.statusbar.config(text="Błąd wczytywania")

    def run_analysis(self):
        if self.samples is None:
            messagebox.showwarning("Brak pliku", "Najpierw otwórz plik audio.")
            return

        self.statusbar.config(text="Analiza w toku...")
        self.root.update()

        try:
            # Obliczenia
            self._compute()

            # Aktywacja slidera
            if self.frame_data and self.frame_data['num_frames'] > 0:
                self.frame_slider.config(to=self.frame_data['num_frames'] - 1,  state=tk.NORMAL)
                self.frame_slider.set(0)
                self._update_frame_info(0)

            # Wyświetlenie podsumowania
            self._update_summary()

            # Przerysowanie wykresu z nowymi danymi
            self.redraw()

            self.statusbar.config(text="Analiza zakończona")

        except Exception as e:
            messagebox.showerror("Błąd analizy", str(e))
            self.statusbar.config(text="Błąd analizy")
            import traceback
            traceback.print_exc()

    def on_frame_select(self, value):
        if self.frame_data:
            self._update_frame_info(int(float(value)))
            self.redraw()

    # ==================== OBLICZENIA ====================

    def _compute(self):
        """Wykonuje obliczenia analizy."""
        frame_length_ms = self.frame_length_ms.get()
        frame_length = int(frame_length_ms * self.sample_rate / 1000)

        # Segmentacja
        frames, frame_starts = segment_frames(self.samples, frame_length)

        # Parametry ramkowe
        volume = compute_volume(frames)
        ste = compute_ste(frames)
        zcr = compute_zcr(frames)

        # Detekcja ciszy
        volume_threshold = np.max(volume) * self.silence_volume_threshold.get()
        zcr_threshold = self.silence_zcr_threshold.get()
        silence_mask = detect_silence(volume, zcr, volume_threshold, zcr_threshold)

        # Klasyfikacja dźwięczne/bezdźwięczne
        voiced_mask, unvoiced_mask = classify_voiced_unvoiced_with_silence(volume, zcr, silence_mask,
            self.voiced_volume_ratio.get(), self.voiced_zcr_threshold.get(), self.unvoiced_zcr_threshold.get())

        # Detekcja pitch (tylko dla ramek dźwięcznych)
        pitch_auto = np.zeros(len(frames))
        pitch_amdf = np.zeros(len(frames))
        pitch = np.zeros(len(frames))
        pitch_auto_confidence = np.zeros(len(frames))
        pitch_amdf_confidence = np.zeros(len(frames))

        for i in range(len(frames)):
            if voiced_mask[i]:
                p1, conf1 = estimate_pitch_autocorr(frames[i], self.sample_rate)
                p2, conf2 = estimate_pitch_amdf(frames[i], self.sample_rate)
                pitch_auto[i] = p1
                pitch_amdf[i] = p2
                pitch_auto_confidence[i] = conf1
                pitch_amdf_confidence[i] = conf2
                pitch[i] = p1 if conf1 > conf2 else p2

        # Czasy środków ramek
        time_centers = (frame_starts + frame_length / 2) / self.sample_rate
        frame_duration = frame_length / self.sample_rate

        voicing_stats = compute_voicing_statistics(voiced_mask, unvoiced_mask, silence_mask, frame_duration)

        # Dodatkowe
        crest = compute_crest_factor(frames)
        harmonicity = np.array([compute_harmonicity_from_ac(frames[i]) for i in range(len(frames))])

        frame_features_for_clip = {
            'volume': volume,
            'ste': ste,
            'zcr': zcr,
            'pitch': pitch,
            'voiced_mask': voiced_mask,
            'silence_mask': silence_mask,
            'time_centers': time_centers,
            'crest_factor': crest,
            'harmonicity': harmonicity
        }

        # Obliczanie parametrow klipu
        clip_features = compute_clip_features(frame_features_for_clip, self.sample_rate, frame_duration)

        self.frame_data = {
            'time_centers': time_centers,
            'volume': volume,
            'ste': ste,
            'zcr': zcr,
            'pitch_autocorrelation': pitch_auto,
            'pitch_amdf': pitch_amdf,
            'pitch_autocorrelation_confidence': pitch_auto_confidence,
            'pitch_amdf_confidence': pitch_amdf_confidence,
            'pitch': pitch,
            'silence_mask': silence_mask,
            'voiced_mask': voiced_mask,
            'unvoiced_mask': unvoiced_mask,
            'voicing_stats': voicing_stats,
            'clip_features': clip_features,
            'frame_starts': frame_starts / self.sample_rate,
            'frame_duration': frame_duration,
            'crest_factor': crest,
            'harmonicity': harmonicity,
            'num_frames': len(frames)
        }

    # ==================== WIZUALIZACJA ====================

    def redraw(self):
        """Przerysowuje wykres w zależności od wybranych opcji."""
        self.ax.clear()

        # Przebieg czasowy
        if self.show_waveform.get() and self.samples is not None:
            time = np.arange(len(self.samples)) / self.sample_rate
            self.ax.plot(time, self.samples, 'b-', linewidth=0.5, alpha=0.7, label='Sygnał')

        # Tło ciszy
        if self.show_silence.get() and self.frame_data is not None:
            self._draw_silence_background()

        # Parametry ramkowe
        if self.frame_data is not None:
            time = self.frame_data['time_centers']

            if self.show_volume.get():
                self.ax.plot(time, self.frame_data['volume'], 'g-', linewidth=1, label='Volume')

            if self.show_ste.get():
                ste = self.frame_data['ste'] / np.max(self.frame_data['ste'])
                self.ax.plot(time, ste, 'b-', linewidth=1, label='STE')

            if self.show_zcr.get():
                self.ax.plot(time, self.frame_data['zcr'], 'r-', linewidth=1, label='ZCR')

            if self.show_pitch.get():
                pitch = self.frame_data['pitch']
                time = self.frame_data['time_centers']
                pitch = pitch
                mask = 0 < pitch
                mask &= pitch < 500
                if np.any(mask):
                    self.ax.plot(time[mask], pitch[mask], 'm-', linewidth=1, marker='.', label='Pitch')

        # Formatowanie wykresu
        self.ax.set_xlabel('Czas [s]')
        self.ax.set_ylabel('Amplituda / Wartość')
        self.ax.set_title('Analiza sygnału audio')
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc='upper right')

        if self.samples is not None:
            self.ax.set_xlim(0, self.duration)

        if self.frame_data and self.frame_slider.get() != 0:
            frame_idx = int(self.frame_slider.get())
            if frame_idx < len(self.frame_data['time_centers']):
                frame_time = self.frame_data['time_centers'][frame_idx]

                self.current_frame_marker = self.ax.axvline(
                    x=frame_time,
                    color='orange',
                    linewidth=2,
                    linestyle='--',
                    alpha=0.7,
                    label='Wybrana ramka'
                )

        self.canvas.draw()

    def _draw_silence_background(self):
        """Rysuje szare tło dla regionów ciszy."""
        if self.frame_data is None:
            return

        silence_mask = self.frame_data['silence_mask']
        frame_starts = self.frame_data['frame_starts']
        frame_duration = self.frame_data['frame_duration']

        in_silence = False
        start_time = 0

        for i, is_silence in enumerate(silence_mask):
            frame_time = frame_starts[i]
            if is_silence and not in_silence:
                start_time = frame_time
                in_silence = True
            elif not is_silence and in_silence:
                self.ax.axvspan(start_time, frame_time, alpha=0.2, color='gray')
                in_silence = False

        if in_silence:
            self.ax.axvspan(start_time, self.duration, alpha=0.2, color='gray')

    # ==================== WYŚWIETLANIE DANYCH ====================

    def _update_frame_info(self, idx):
        """Aktualizuje etykietę z parametrami wybranej ramki."""
        data = self.frame_data
        if idx >= data['num_frames']:
            return

        time = data['time_centers'][idx]
        volume = data['volume'][idx]
        ste = data['ste'][idx]
        zcr = data['zcr'][idx]
        pitch = data['pitch'][idx]
        pitch1 = data['pitch_autocorrelation'][idx]
        pitch2 = data['pitch_amdf'][idx]
        is_silence = data['silence_mask'][idx]
        is_voiced = data['voiced_mask'][idx]
        is_unvoiced = data['unvoiced_mask'][idx]

        # Określenie typu
        if is_silence:
            frame_type = "CISZA"
        elif is_voiced:
            frame_type = "DŹWIĘCZNA"
        elif is_unvoiced:
            frame_type = "BEZDŹWIĘCZNA"
        else:
            frame_type = "NIEZIDENTYFIKOWANA"

        text = f"Ramka: {idx}\n"
        text += f"Czas: {time:.3f} s\n"
        text += f"Typ: {frame_type}\n"
        text += f"Volume: {volume:.4f}\n"
        text += f"STE: {ste:.4f}\n"
        text += f"ZCR: {zcr:.4f}\n"

        if pitch1 > 0 and pitch2 > 0:
            text += f"Pitch Autocorrelation: {pitch1:.1f} Hz"
            text += f"Pitch AMDF: {pitch2:.1f} Hz"
            text += f"Pitch: {pitch:.1f} Hz"
        else:
            text += "Pitch: ---"

        self.frame_info_text.config(state=tk.NORMAL)
        self.frame_info_text.delete(1.0, tk.END)
        self.frame_info_text.insert(1.0, text)
        self.frame_info_text.config(state=tk.DISABLED)

    def _update_summary(self):
        """Aktualizuje panel podsumowania z parametrami klipu."""
        if self.frame_data is None:
            return

        cf = self.frame_data['clip_features']

        text = f"=== PODSTAWOWE ===\n"
        text += f"Liczba ramek: {cf['num_frames']}\n"
        text += f"Długość ramki: {cf['frame_duration_ms']:.0f} ms\n\n"

        text += f"=== GŁOŚNOŚĆ (VOLUME) ===\n"
        text += f"Średnia: {cf['volume_mean']:.4f}\n"
        text += f"Odchylenie: {cf['volume_std']:.4f}\n"
        text += f"VSTD: {cf['VSTD']:.4f}\n"
        text += f"VDR: {cf['VDR']:.4f}\n"
        text += f"VU: {cf['VU']:.4f}\n\n"

        text += f"=== ENERGIA (STE) ===\n"
        text += f"Średnia: {cf['ste_mean']:.4f}\n"
        text += f"LSTER: {cf['LSTER']:.4f}\n"

        text += f"=== ZCR ===\n"
        text += f"Średnia: {cf['zcr_mean']:.4f}\n"
        text += f"Odchylenie: {cf['zcr_std']:.4f}\n"
        text += f"HZCRR: {cf['HZCRR']:.4f}\n\n"

        text += f"=== PITCH ===\n"
        text += f"Średnia (dźwięczne): {cf['pitch_mean']:.1f} Hz\n"
        text += f"Odchylenie: {cf['pitch_std']:.1f} Hz\n"
        text += f"Zakres: {cf['pitch_min']:.0f} - {cf['pitch_max']:.0f} Hz\n\n"

        text += f"=== VOICING ===\n"
        text += f"Dźwięczne: {cf['voiced_percent']:.1f}%\n"
        text += f"Bezdźwięczne: {cf['unvoiced_percent']:.1f}%\n"
        text += f"Cisza: {cf['silence_percent']:.1f}%\n\n"

        text += f"=== KLASYFIKACJA ===\n"
        text += f"Zmienność energii: {cf['energy_variability']:.3f}\n"

        self.summary_text.config(state=tk.NORMAL)
        self.summary_text.delete(1.0, tk.END)
        self.summary_text.insert(1.0, text)
        self.summary_text.config(state=tk.DISABLED)

    # ==================== Export danych ====================

    def export_report(self):
        """Eksportuje pełny raport do pliku."""
        if self.frame_data is None:
            messagebox.showwarning("Brak danych", "Najpierw uruchom analizę.")
            return

        from tkinter import filedialog

        # Domyślna nazwa pliku
        default_name = os.path.splitext(os.path.basename(self.current_file))[0] + "_raport.md"

        filepath = filedialog.asksaveasfilename(
            title="Zapisz raport",
            defaultextension=".md",
            filetypes=[
                ("Markdown", "*.md"),
                ("Tekst", "*.txt"),
                ("CSV", "*.csv"),
                ("Wszystkie pliki", "*.*")
            ],
            initialfile=default_name
        )

        if filepath:
            try:
                export_full_report(
                    filepath=filepath,
                    audio_filename=os.path.basename(self.current_file),
                    frame_data=self.frame_data,
                    clip_features=self.frame_data['clip_features'],
                    sample_rate=self.sample_rate,
                    duration=self.duration
                )
                messagebox.showinfo("Eksport", f"Raport zapisany:\n{filepath}")
            except Exception as e:
                messagebox.showerror("Błąd", f"Nie udało się zapisać raportu:\n{str(e)}")

    # ==================== POMOC ====================

    def show_about(self):
        """Wyświetla okno 'O programie'."""
        messagebox.showinfo(
            "O programie",
            "SoundViewer v1.0\n"
            "Analiza cech sygnału audio w dziedzinie czasu\n\n"
            "Parametry:\n"
            "- Volume (głośność RMS)\n"
            "- STE (Short-Time Energy)\n"
            "- ZCR (Zero Crossing Rate)\n"
            "- Detekcja ciszy (SR - Silent Ratio)\n\n"
        )