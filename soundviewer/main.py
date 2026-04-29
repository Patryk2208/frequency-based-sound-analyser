import signal

import numpy as np

from soundviewer.frame_analysis import compute_autocorrelation, compute_amdf
from window import AudioAnalyzerApp
import tkinter as tk


def main():
    root = tk.Tk()
    app = AudioAnalyzerApp(root)
    root.mainloop()
    signal.signal(signal.SIGINT, handler=lambda sig, frame: root.destroy())


if __name__ == "__main__":
    main()