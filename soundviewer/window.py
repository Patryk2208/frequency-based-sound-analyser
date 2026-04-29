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
from soundviewer.spectrum_analysis import compute_all_spectral_features
from soundviewer.spectrum import (
    compute_spectrum_for_signal,
    get_spectrum_segment
)


class AudioAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio Analyzer - Cechy sygnału w dziedzinie czasu i częstotliwości")
        self.root.geometry("1400x800")

        # Zmienne stanu
        self.current_file = None
        self.sample_rate = None
        self.samples = None
        self.duration = None
        self.frame_data = None
        self.current_frame_marker = None

        # Parametry analizy (dziedzina czasu)
        self.frame_length_ms = tk.IntVar(value=25)
        self.silence_volume_threshold = tk.DoubleVar(value=0.01)
        self.silence_zcr_threshold = tk.DoubleVar(value=0.1)
        self.voiced_volume_ratio = tk.DoubleVar(value=0.05)
        self.voiced_zcr_threshold = tk.DoubleVar(value=0.2)
        self.unvoiced_zcr_threshold = tk.DoubleVar(value=0.25)

        # Parametry wyświetlania (dziedzina czasu)
        self.show_waveform = tk.BooleanVar(value=True)
        self.show_volume = tk.BooleanVar(value=True)
        self.show_ste = tk.BooleanVar(value=True)
        self.show_zcr = tk.BooleanVar(value=True)
        self.show_silence = tk.BooleanVar(value=True)
        self.show_pitch = tk.BooleanVar(value=False)

        # Parametry funkcji okienkowej (wspólne dla czasu i częstotliwości)
        self.window_type_time = tk.StringVar(value='rect')      # typ okna dla czasu (na razie nieużywane)
        self.window_type_freq = tk.StringVar(value='hamming')   # typ okna dla częstotliwości

        # Parametry dla widma
        self.fft_frame_ms = tk.IntVar(value=50)                 # długość ramki FFT [ms]
        self.spectrum_mode = tk.StringVar(value='frame')        # 'full' lub 'frame'
        self.freq_scale = tk.StringVar(value='linear')          # 'linear' lub 'log'

        # Zmienne do przechowywania bieżącego widma i parametrów
        self.current_freqs = None
        self.current_spectrum = None
        self.current_spectral_features = None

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
        """Pasek narzędziowy z podstawowymi przyciskami i ustawieniami."""
        toolbar = ttk.Frame(self.root)
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)

        # Przyciski główne
        ttk.Button(toolbar, text="📂 Otwórz", command=self.open_file).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="▶ Analizuj", command=self.run_analysis).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="💾 Eksportuj raport", command=self.export_report).pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Ustawienia ramki (dziedzina czasu)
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

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Wybór funkcji okienkowej dla częstotliwości
        ttk.Label(toolbar, text="Okno (freq):").pack(side=tk.LEFT)
        window_freq_combo = ttk.Combobox(toolbar, textvariable=self.window_type_freq,
                                         values=['rect', 'triangular', 'hamming', 'hann', 'blackman'],
                                         width=8, state='readonly')
        window_freq_combo.pack(side=tk.LEFT, padx=2)

        ttk.Label(toolbar, text="FFT:").pack(side=tk.LEFT, padx=(10, 2))
        ttk.Entry(toolbar, textvariable=self.fft_frame_ms, width=4).pack(side=tk.LEFT)
        ttk.Label(toolbar, text="ms").pack(side=tk.LEFT)

    def _create_main_panel(self):
        """Tworzy główny panel z dwiema identycznymi sekcjami (czas i częstotliwość)."""
        # Główny kontener – podział pionowy na dwie części
        main_paned = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ==================== SEKCJA 1: DZIEDZINA CZASU ====================
        time_section = ttk.LabelFrame(main_paned, text="DZIEDZINA CZASU")
        main_paned.add(time_section, weight=1)

        # Wewnętrzny podział poziomy dla sekcji czasu
        time_paned = ttk.PanedWindow(time_section, orient=tk.HORIZONTAL)
        time_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Lewa część sekcji czasu: wykres + kontrolki
        time_left = ttk.Frame(time_paned)
        time_paned.add(time_left, weight=3)

        # Radio buttons dla parametrów czasowych
        time_radio_frame = ttk.LabelFrame(time_left, text="Wyświetlane elementy")
        time_radio_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Checkbutton(time_radio_frame, text="Przebieg czasowy",
                        variable=self.show_waveform, command=self.redraw_time).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(time_radio_frame, text="Volume",
                        variable=self.show_volume, command=self.redraw_time).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(time_radio_frame, text="STE",
                        variable=self.show_ste, command=self.redraw_time).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(time_radio_frame, text="ZCR",
                        variable=self.show_zcr, command=self.redraw_time).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(time_radio_frame, text="Cisza (tło)",
                        variable=self.show_silence, command=self.redraw_time).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(time_radio_frame, text="Pitch",
                        variable=self.show_pitch, command=self.redraw_time).pack(side=tk.LEFT, padx=5)

        # Wykres czasu
        time_plot_frame = ttk.Frame(time_left)
        time_plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig_time, self.ax_time = plt.subplots(figsize=(10, 3), dpi=100)
        self.canvas_time = FigureCanvasTkAgg(self.fig_time, master=time_plot_frame)
        self.canvas_time.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        time_toolbar = NavigationToolbar2Tk(self.canvas_time, time_plot_frame)
        time_toolbar.update()

        # Prawa część sekcji czasu: parametry ramki + slider
        time_right = ttk.Frame(time_paned)
        time_paned.add(time_right, weight=1)

        # Parametry wybranej ramki (czas)
        time_frame_info = ttk.LabelFrame(time_right, text="Parametry wybranej ramki (czas)")
        time_frame_info.pack(fill=tk.X, pady=(0, 5))

        self.time_frame_info_text = tk.Text(time_frame_info, height=8, width=35,
                                            font=("Consolas", 9), state=tk.DISABLED)
        self.time_frame_info_text.pack(fill=tk.BOTH, padx=5, pady=5)

        # Slider do wyboru ramki
        time_slider_frame = ttk.Frame(time_right)
        time_slider_frame.pack(fill=tk.X, pady=5)

        ttk.Label(time_slider_frame, text="Wybór ramki:").pack(anchor=tk.W)
        self.frame_slider = tk.Scale(time_slider_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                     command=self.on_frame_select, state=tk.DISABLED)
        self.frame_slider.pack(fill=tk.X)

        # ==================== SEKCJA 2: DZIEDZINA CZĘSTOTLIWOŚCI ====================
        freq_section = ttk.LabelFrame(main_paned, text="DZIEDZINA CZĘSTOTLIWOŚCI")
        main_paned.add(freq_section, weight=1)

        # Wewnętrzny podział poziomy dla sekcji częstotliwości
        freq_paned = ttk.PanedWindow(freq_section, orient=tk.HORIZONTAL)
        freq_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Lewa część sekcji częstotliwości: wykres + kontrolki
        freq_left = ttk.Frame(freq_paned)
        freq_paned.add(freq_left, weight=3)

        # Przyciski do rysowania różnych parametrów częstotliwościowych
        freq_controls_frame = ttk.LabelFrame(freq_left, text="Parametry częstotliwościowe")
        freq_controls_frame.pack(fill=tk.X, pady=(0, 5))

        ttk.Button(freq_controls_frame, text="📈 Widmo FFT",
                   command=self.refresh_spectrum).pack(side=tk.LEFT, padx=5, pady=2)
        ttk.Button(freq_controls_frame, text="📊 Spektrogram",
                   command=self.plot_spectrogram).pack(side=tk.LEFT, padx=5, pady=2)
        ttk.Button(freq_controls_frame, text="🎵 Cepstrum (pitch)",
                   command=self.plot_cepstrum).pack(side=tk.LEFT, padx=5, pady=2)
        ttk.Button(freq_controls_frame, text="🔍 Formanty",
                   command=self.plot_formants).pack(side=tk.LEFT, padx=5, pady=2)

        # Radio buttons dla trybu widma (cały sygnał / bieżąca ramka)
        spectrum_mode_frame = ttk.Frame(freq_controls_frame)
        spectrum_mode_frame.pack(side=tk.LEFT, padx=10)
        ttk.Radiobutton(spectrum_mode_frame, text="Cały sygnał", variable=self.spectrum_mode,
                        value='full', command=self.refresh_spectrum).pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(spectrum_mode_frame, text="Bieżąca ramka", variable=self.spectrum_mode,
                        value='frame', command=self.refresh_spectrum).pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(spectrum_mode_frame, text="Linear", variable=self.freq_scale,
                        value='linear', command=self.refresh_spectrum).pack(side=tk.LEFT, padx=2)
        ttk.Radiobutton(spectrum_mode_frame, text="Log", variable=self.freq_scale,
                        value='log', command=self.refresh_spectrum).pack(side=tk.LEFT, padx=2)

        # Wykres częstotliwości
        freq_plot_frame = ttk.Frame(freq_left)
        freq_plot_frame.pack(fill=tk.BOTH, expand=True)

        self.fig_freq, self.ax_freq = plt.subplots(figsize=(10, 3), dpi=100)
        self.canvas_freq = FigureCanvasTkAgg(self.fig_freq, master=freq_plot_frame)
        self.canvas_freq.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        freq_toolbar = NavigationToolbar2Tk(self.canvas_freq, freq_plot_frame)
        freq_toolbar.update()

        # Prawa część sekcji częstotliwości: parametry ramki w dziedzinie częstotliwości
        freq_right = ttk.Frame(freq_paned)
        freq_paned.add(freq_right, weight=1)

        # Parametry wybranej ramki (częstotliwość)
        freq_frame_info = ttk.LabelFrame(freq_right, text="Parametry wybranej ramki (częstotliwość)")
        freq_frame_info.pack(fill=tk.X, pady=(0, 5))

        self.freq_frame_info_text = tk.Text(freq_frame_info, height=12, width=35,
                                            font=("Consolas", 9), state=tk.DISABLED)
        self.freq_frame_info_text.pack(fill=tk.BOTH, padx=5, pady=5)

        # Slider do wyboru ramki (synchronizowany z tym z sekcji czasu)
        freq_slider_frame = ttk.Frame(freq_right)
        freq_slider_frame.pack(fill=tk.X, pady=5)

        ttk.Label(freq_slider_frame, text="Wybór ramki (synchronizacja):").pack(anchor=tk.W)
        self.freq_slider = tk.Scale(freq_slider_frame, from_=0, to=100, orient=tk.HORIZONTAL,
                                    command=self.on_freq_frame_select, state=tk.DISABLED)
        self.freq_slider.pack(fill=tk.X)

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
                self.freq_slider.config(state=tk.DISABLED)

                # Wyczyść widmo
                self.current_freqs = None
                self.current_spectrum = None
                self.current_spectral_features = None

                # Narysuj tylko przebieg (bez parametrów)
                self.redraw_time()
                self._clear_freq_plot()

            except Exception as e:
                messagebox.showerror("Błąd", f"Nie udało się wczytać pliku:\n{str(e)}")
                self.statusbar.config(text="Błąd wczytywania")

    def run_analysis(self):
        """Uruchamia analizę w dziedzinie czasu (istniejąca funkcjonalność)."""
        if self.samples is None:
            messagebox.showwarning("Brak pliku", "Najpierw otwórz plik audio.")
            return

        self.statusbar.config(text="Analiza w toku...")
        self.root.update()

        try:
            # Obliczenia (istniejące)
            self._compute()

            # Aktywacja sliderów
            if self.frame_data and self.frame_data['num_frames'] > 0:
                self.frame_slider.config(to=self.frame_data['num_frames'] - 1, state=tk.NORMAL)
                self.freq_slider.config(to=self.frame_data['num_frames'] - 1, state=tk.NORMAL)
                self.frame_slider.set(0)
                self.freq_slider.set(0)
                self._update_frame_info(0)

            # Przerysowanie wykresu czasu
            self.redraw_time()

            # Automatyczne odświeżenie widma dla pierwszej ramki
            self.refresh_spectrum()

            self.statusbar.config(text="Analiza zakończona")

        except Exception as e:
            messagebox.showerror("Błąd analizy", str(e))
            self.statusbar.config(text="Błąd analizy")
            import traceback
            traceback.print_exc()

    def on_frame_select(self, value):
        """Obsługa zmiany ramki w sliderze czasu."""
        if self.frame_data:
            idx = int(float(value))
            self._update_frame_info(idx)
            # Synchronizacja slidera częstotliwości
            self.freq_slider.set(idx)
            self.redraw_time()
            # Odświeżenie widma (jeśli tryb ramki)
            if self.spectrum_mode.get() == 'frame':
                self.refresh_spectrum()

    def on_freq_frame_select(self, value):
        """Obsługa zmiany ramki w sliderze częstotliwości (synchronizacja z czasem)."""
        if self.frame_data:
            idx = int(float(value))
            self._update_frame_info(idx)
            self.frame_slider.set(idx)
            self.redraw_time()
            if self.spectrum_mode.get() == 'frame':
                self.refresh_spectrum()

    # ==================== OBLICZENIA (istniejące) ====================

    def _compute(self):
        """Wykonuje obliczenia analizy w dziedzinie czasu."""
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

    # ==================== WIZUALIZACJA DZIEDZINY CZASU ====================

    def redraw_time(self):
        """Przerysowuje wykres w dziedzinie czasu."""
        self.ax_time.clear()

        # Przebieg czasowy
        if self.show_waveform.get() and self.samples is not None:
            time = np.arange(len(self.samples)) / self.sample_rate
            self.ax_time.plot(time, self.samples, 'b-', linewidth=0.5, alpha=0.7, label='Sygnał')

        # Tło ciszy
        if self.show_silence.get() and self.frame_data is not None:
            self._draw_silence_background()

        # Parametry ramkowe
        if self.frame_data is not None:
            time = self.frame_data['time_centers']

            if self.show_volume.get():
                self.ax_time.plot(time, self.frame_data['volume'], 'g-', linewidth=1, label='Volume')

            if self.show_ste.get():
                ste = self.frame_data['ste'] / np.max(self.frame_data['ste'])
                self.ax_time.plot(time, ste, 'b-', linewidth=1, label='STE')

            if self.show_zcr.get():
                self.ax_time.plot(time, self.frame_data['zcr'], 'r-', linewidth=1, label='ZCR')

            if self.show_pitch.get():
                pitch = self.frame_data['pitch']
                time = self.frame_data['time_centers']
                mask = (0 < pitch) & (pitch < 500)
                if np.any(mask):
                    self.ax_time.plot(time[mask], pitch[mask], 'm-', linewidth=1, marker='.', label='Pitch')

        # Formatowanie wykresu
        self.ax_time.set_xlabel('Czas [s]')
        self.ax_time.set_ylabel('Amplituda / Wartość')
        self.ax_time.set_title('Analiza sygnału w dziedzinie czasu')
        self.ax_time.grid(True, alpha=0.3)
        self.ax_time.legend(loc='upper right')

        if self.samples is not None:
            self.ax_time.set_xlim(0, self.duration)

        # Zaznaczenie wybranej ramki
        if self.frame_data and self.frame_slider.get() != 0:
            frame_idx = int(self.frame_slider.get())
            if frame_idx < len(self.frame_data['time_centers']):
                frame_time = self.frame_data['time_centers'][frame_idx]
                self.ax_time.axvline(x=frame_time, color='orange', linewidth=2, linestyle='--', alpha=0.7, label='Wybrana ramka')

        self.canvas_time.draw()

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
                self.ax_time.axvspan(start_time, frame_time, alpha=0.2, color='gray')
                in_silence = False

        if in_silence:
            self.ax_time.axvspan(start_time, self.duration, alpha=0.2, color='gray')

    # ==================== WYŚWIETLANIE DANYCH (czas) ====================

    def _update_frame_info(self, idx):
        """Aktualizuje panel parametrów wybranej ramki (dziedzina czasu)."""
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
            text += f"Pitch Autocorrelation: {pitch1:.1f} Hz\n"
            text += f"Pitch AMDF: {pitch2:.1f} Hz\n"
            text += f"Pitch: {pitch:.1f} Hz"
        else:
            text += "Pitch: ---"

        self.time_frame_info_text.config(state=tk.NORMAL)
        self.time_frame_info_text.delete(1.0, tk.END)
        self.time_frame_info_text.insert(1.0, text)
        self.time_frame_info_text.config(state=tk.DISABLED)

    # ==================== METODY DLA DZIEDZINY CZĘSTOTLIWOŚCI ====================

    def _clear_freq_plot(self):
        """Czyści wykres częstotliwościowy."""
        self.ax_freq.clear()
        self.ax_freq.set_xlabel('Częstotliwość [Hz]')
        self.ax_freq.set_ylabel('Amplituda [dB]')
        self.ax_freq.set_title('Widmo (brak danych)')
        self.ax_freq.grid(True, alpha=0.3)
        if self.sample_rate:
            self.ax_freq.set_xlim(0, self.sample_rate/2)
        self.canvas_freq.draw()

    def refresh_spectrum(self):
        """
        Odświeża widmo częstotliwościowe w dolnym wykresie.
        Oblicza FFT, rysuje wykres i aktualizuje parametry spektralne.
        """
        if self.samples is None:
            self._clear_freq_plot()
            return

        self.statusbar.config(text="Obliczanie widma...")
        self.root.update()

        try:
            # Pobranie sygnału (cały lub ramka)
            if self.spectrum_mode.get() == 'full':
                # Widmo całego sygnału
                freqs, spectrum = compute_spectrum_for_signal(
                    self.samples, self.sample_rate,
                    window_type=self.window_type_freq.get()
                )
                title = f"Widmo całego sygnału (okno: {self.window_type_freq.get()})"
            else:
                # Widmo bieżącej ramki
                if self.frame_data is None:
                    messagebox.showwarning("Brak danych", "Najpierw uruchom analizę.")
                    return
                idx = int(self.frame_slider.get())
                center_time = self.frame_data['time_centers'][idx]
                freqs, spectrum, _ = get_spectrum_segment(
                    self.samples, self.sample_rate, center_time,
                    frame_ms=self.fft_frame_ms.get(),
                    window_type=self.window_type_freq.get()
                )
                title = f"Widmo ramki (okno: {self.window_type_freq.get()}, dł: {self.fft_frame_ms.get()} ms)"

            # Zapamiętanie widma
            self.current_freqs = freqs
            self.current_spectrum = spectrum

            # Obliczenie parametrów spektralnych
            self.current_spectral_features = compute_all_spectral_features(spectrum, freqs)

            # Konwersja do dB dla wyświetlenia
            spectrum_db = 20 * np.log10(spectrum + 1e-10)
            spectrum_db = spectrum

            # Rysowanie wykresu
            self.ax_freq.clear()
            self.ax_freq.plot(freqs, spectrum_db, 'r-', linewidth=1)

            # Zaznaczenie centroidu pionową linią
            centroid = self.current_spectral_features['spectral_centroid']
            if centroid > 0 and centroid < self.sample_rate/2:
                self.ax_freq.axvline(x=centroid, color='g', linestyle='--', alpha=0.7,
                                     label=f'Centroid: {centroid:.0f} Hz')

            # Formatowanie
            self.ax_freq.set_xlabel('Częstotliwość [Hz]')
            self.ax_freq.set_ylabel('Amplituda [dB]')
            self.ax_freq.set_title(title)
            self.ax_freq.grid(True, alpha=0.3)
            self.ax_freq.set_xlim(0, self.sample_rate/2)
            self.ax_freq.legend(loc='upper right')
            self.ax_freq.set_xscale(self.freq_scale.get())
            self.ax_freq.set_xlim(20, 22050 / 2)

            self.canvas_freq.draw()

            # Aktualizacja panelu parametrów częstotliwościowych
            self._update_freq_frame_info()

            self.statusbar.config(text="Widmo odświeżone")

        except Exception as e:
            self.statusbar.config(text=f"Błąd widma: {str(e)}")
            import traceback
            traceback.print_exc()

    def _update_freq_frame_info(self):
        """
        Aktualizuje panel parametrów częstotliwościowych.
        Wyświetla wszystkie 6 parametrów dla bieżącego widma.
        """
        if self.current_spectral_features is None:
            text = "=== BRAK DANYCH ===\nKliknij 'Odśwież widmo'"
            self.freq_frame_info_text.config(state=tk.NORMAL)
            self.freq_frame_info_text.delete(1.0, tk.END)
            self.freq_frame_info_text.insert(1.0, text)
            self.freq_frame_info_text.config(state=tk.DISABLED)
            return

        f = self.current_spectral_features

        text = "=== PODSTAWOWE PARAMETRY ===\n"
        text += f"Volume (spektralne): {f['spectral_volume']:.6f}\n"
        text += f"Centroid: {f['spectral_centroid']:.1f} Hz\n"
        text += f"Szerokość pasma: {f['spectral_bandwidth']:.1f} Hz\n\n"

        text += "=== ERSB (energia w podpasmach) ===\n"
        text += f"ERSB1 (0-630 Hz):     {f['ersb1']:.4f}\n"
        text += f"ERSB2 (630-1720 Hz):  {f['ersb2']:.4f}\n"
        text += f"ERSB3 (1720-4400 Hz): {f['ersb3']:.4f}\n"
        if 'ersb4' in f:
            text += f"ERSB4 (4400-11025 Hz): {f['ersb4']:.4f}\n"
        text += "\n"

        text += "=== CHARAKTERYSTYKA WIDMA ===\n"
        text += f"Płaskość widma (SFM): {f['spectral_flatness']:.4f}\n"
        text += f"Grzebieniastość (SCF): {f['spectral_crest']:.2f}\n"

        self.freq_frame_info_text.config(state=tk.NORMAL)
        self.freq_frame_info_text.delete(1.0, tk.END)
        self.freq_frame_info_text.insert(1.0, text)
        self.freq_frame_info_text.config(state=tk.DISABLED)

    # ==================== METODY ZAAWANSOWANE ====================

    def plot_spectrogram(self):
        """
        Rysuje spektrogram w nowym oknie.
        """
        if self.samples is None:
            messagebox.showwarning("Brak pliku", "Najpierw otwórz plik audio.")
            return

        from soundviewer.advanced_analytics import compute_spectrogram, plot_spectrogram_on_axis

        # Zapytaj użytkownika o parametry
        dialog = tk.Toplevel(self.root)
        dialog.title("Parametry spektrogramu")
        dialog.geometry("300x200")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(dialog, text="Długość ramki [ms]:").pack(pady=5)
        frame_ms_var = tk.IntVar(value=30)
        ttk.Entry(dialog, textvariable=frame_ms_var, width=10).pack()

        ttk.Label(dialog, text="Nakładanie [%]:").pack(pady=5)
        overlap_var = tk.IntVar(value=50)
        ttk.Entry(dialog, textvariable=overlap_var, width=10).pack()

        ttk.Label(dialog, text="Okno:").pack(pady=5)
        window_var = tk.StringVar(value='hann')
        window_combo = ttk.Combobox(dialog, textvariable=window_var,
                                    values=['rect', 'triangular', 'hamming', 'hann', 'blackman'],
                                    state='readonly')
        window_combo.pack()

        def generate():
            frame_ms = frame_ms_var.get()
            overlap = overlap_var.get()
            window = window_var.get()
            dialog.destroy()

            self.statusbar.config(text="Generowanie spektrogramu...")
            self.root.update()

            try:
                T, F, S = compute_spectrogram(self.samples, self.sample_rate,
                                              frame_ms, overlap, window)

                # Nowe okno z wykresem
                win = tk.Toplevel(self.root)
                win.title(f"Spektrogram - {os.path.basename(self.current_file)}")
                win.geometry("800x600")

                fig, ax = plt.subplots(figsize=(10, 6))
                im = plot_spectrogram_on_axis(ax, T, F, S)
                fig.colorbar(im, ax=ax, label='Amplituda [dB]')
                ax.set_title(f"Spektrogram (okno: {window}, ramka: {frame_ms} ms, nakładanie: {overlap}%)")

                canvas = FigureCanvasTkAgg(fig, master=win)
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

                toolbar = NavigationToolbar2Tk(canvas, win)
                toolbar.update()

                self.statusbar.config(text="Spektrogram wygenerowany")

            except Exception as e:
                messagebox.showerror("Błąd", str(e))
                self.statusbar.config(text="Błąd spektrogramu")

        ttk.Button(dialog, text="Generuj", command=generate).pack(pady=10)

    def plot_cepstrum(self):
        """
        Rysuje cepstrum i oblicza pitch krtaniowy dla bieżącej ramki.
        """
        if self.samples is None:
            messagebox.showwarning("Brak pliku", "Najpierw otwórz plik audio.")
            return

        if self.frame_data is None:
            messagebox.showwarning("Brak danych", "Najpierw uruchom analizę.")
            return

        from soundviewer.advanced_analytics import compute_cepstrum, estimate_pitch_cepstrum, plot_cepstrum_on_axis
        from soundviewer.window_functions import apply_window

        # Pobranie bieżącej ramki
        idx = int(self.frame_slider.get())
        center_time = self.frame_data['time_centers'][idx]
        frame_len = int(self.fft_frame_ms.get() * self.sample_rate / 1000)
        start = int(center_time * self.sample_rate - frame_len / 2)
        start = max(0, start)
        end = min(len(self.samples), start + frame_len)
        frame = self.samples[start:end]

        # Okienkowanie
        window_type = self.window_type_freq.get()
        frame_windowed = apply_window(frame, window_type)

        # Obliczenia
        quefrency, cepstrum = compute_cepstrum(frame_windowed, self.sample_rate)
        pitch, confidence = estimate_pitch_cepstrum(frame_windowed, self.sample_rate)

        # Nowe okno
        win = tk.Toplevel(self.root)
        win.title(f"Cepstrum - ramka {idx}")
        win.geometry("700x500")

        fig, ax = plt.subplots(figsize=(8, 5))
        plot_cepstrum_on_axis(ax, quefrency, cepstrum, pitch if confidence > 0.2 else None)
        ax.set_title(f"Cepstrum ramki {idx} (t={center_time:.3f}s)\n"
                     f"Pitch = {pitch:.1f} Hz, ufność = {confidence:.2f}")

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, win)
        toolbar.update()

        self.statusbar.config(text=f"Pitch z cepstrum: {pitch:.1f} Hz")

    def plot_formants(self):
        """
        Rysuje widmo z zaznaczonymi formatami dla bieżącej ramki.
        Używa metody peak picking.
        """
        if self.samples is None:
            messagebox.showwarning("Brak pliku", "Najpierw otwórz plik audio.")
            return

        if self.frame_data is None:
            messagebox.showwarning("Brak danych", "Najpierw uruchom analizę.")
            return

        from soundviewer.advanced_analytics import (
            compute_formants_peak_picking,
            plot_spectrum_with_formants
        )
        from soundviewer.spectrum import compute_spectrum_for_signal
        from soundviewer.window_functions import apply_window

        # Pobranie bieżącej ramki
        idx = int(self.frame_slider.get())
        center_time = self.frame_data['time_centers'][idx]
        frame_len = int(self.fft_frame_ms.get() * self.sample_rate / 1000)
        start = int(center_time * self.sample_rate - frame_len / 2)
        start = max(0, start)
        end = min(len(self.samples), start + frame_len)
        frame = self.samples[start:end]

        # Sprawdzenie czy ramka jest dźwięczna
        is_voiced = self.frame_data['voiced_mask'][idx]
        if not is_voiced:
            result = messagebox.askyesno(
                "Uwaga",
                "Ta ramka nie jest oznaczona jako dźwięczna.\n"
                "Formanty mają sens tylko dla samogłosek.\n"
                "Czy mimo wszystko chcesz kontynuować?"
            )
            if not result:
                return

        # Okienkowanie
        window_type = self.window_type_freq.get()
        frame_windowed = apply_window(frame, window_type)

        self.statusbar.config(text="Obliczanie formatów...")
        self.root.update()

        try:
            # Obliczenie widma do wyświetlenia
            freqs, spectrum = compute_spectrum_for_signal(
                frame_windowed, self.sample_rate,
                window_type=None
            )
            spectrum_db = 20 * np.log10(spectrum + 1e-10)

            # Obliczenie formatów
            formants = compute_formants_peak_picking(frame, self.sample_rate, window_type, n_formants=3)

            # Nowe okno z wykresem
            win = tk.Toplevel(self.root)
            win.title(f"Formanty - ramka {idx} (metoda peak picking)")
            win.geometry("800x600")

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_spectrum_with_formants(
                ax, freqs, spectrum_db, formants,
                title=f"Widmo ramki {idx} (t={center_time:.3f}s) z zaznaczonymi formatami"
            )

            canvas = FigureCanvasTkAgg(fig, master=win)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            toolbar = NavigationToolbar2Tk(canvas, win)
            toolbar.update()

            # Aktualizacja panelu parametrów
            self._update_freq_frame_info_with_formants(formants)

            self.statusbar.config(
                text=f"Formanty: F1={formants[0]:.0f}, F2={formants[1]:.0f}, F3={formants[2]:.0f} Hz"
            )

        except Exception as e:
            messagebox.showerror("Błąd", f"Nie udało się obliczyć formatów:\n{str(e)}")
            self.statusbar.config(text="Błąd formatów")
            import traceback
            traceback.print_exc()

    def _update_freq_frame_info_with_formants(self, formants):
        """
        Aktualizuje panel parametrów częstotliwościowych z formatami.
        Wywoływana po obliczeniu formatów.
        """
        if self.current_spectral_features is None:
            self._update_freq_frame_info()  # fallback
            return

        f = self.current_spectral_features

        text = "=== PODSTAWOWE PARAMETRY ===\n"
        text += f"Volume (spektralne): {f['spectral_volume']:.6f}\n"
        text += f"Centroid: {f['spectral_centroid']:.1f} Hz\n"
        text += f"Szerokość pasma: {f['spectral_bandwidth']:.1f} Hz\n\n"

        text += "=== ERSB (energia w podpasmach) ===\n"
        text += f"ERSB1 (0-630 Hz):     {f['ersb1']:.4f}\n"
        text += f"ERSB2 (630-1720 Hz):  {f['ersb2']:.4f}\n"
        text += f"ERSB3 (1720-4400 Hz): {f['ersb3']:.4f}\n"
        if 'ersb4' in f:
            text += f"ERSB4 (4400-11025 Hz): {f['ersb4']:.4f}\n"
        text += "\n"

        text += "=== CHARAKTERYSTYKA WIDMA ===\n"
        text += f"Płaskość widma (SFM): {f['spectral_flatness']:.4f}\n"
        text += f"Grzebieniastość (SCF): {f['spectral_crest']:.2f}\n\n"

        text += "=== FORMATY (peak picking) ===\n"
        if formants and any(f > 0 for f in formants):
            text += f"F1: {formants[0]:.0f} Hz\n"
            text += f"F2: {formants[1]:.0f} Hz\n"
            text += f"F3: {formants[2]:.0f} Hz\n"
        else:
            text += "Brak wykrytych formatów\n"

        self.freq_frame_info_text.config(state=tk.NORMAL)
        self.freq_frame_info_text.delete(1.0, tk.END)
        self.freq_frame_info_text.insert(1.0, text)
        self.freq_frame_info_text.config(state=tk.DISABLED)

    # ==================== EXPORT ====================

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
            "SoundViewer v2.0\n"
            "Analiza cech sygnału audio w dziedzinie czasu i częstotliwości\n\n"
            "Projekt 2 – Analiza częstotliwościowa\n"
            "- Widmo FFT z okienkowaniem\n"
            "- Parametry spektralne: Volume, Centroid, Bandwidth, ERSB1-3, SFM, SCF\n"
            "- Spektrogram\n"
            "- Cepstrum i pitch krtaniowy\n"
            "- Formanty\n\n"
            "Parametry w dziedzinie czasu:\n"
            "- Volume (głośność RMS)\n"
            "- STE (Short-Time Energy)\n"
            "- ZCR (Zero Crossing Rate)\n"
            "- Detekcja ciszy (SR - Silent Ratio)\n"
        )