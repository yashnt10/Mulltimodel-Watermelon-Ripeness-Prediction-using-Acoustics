import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import os

# --- CONFIGURATION ---
DATASET_FOLDER = "dataset"  # Make sure this matches your folder name

def get_peak_frequency(file_path):
    """Calculates the dominant frequency of a wav file."""
    try:
        y, sr = librosa.load(file_path, duration=0.5)
        # Compute FFT
        n = len(y)
        fft_magnitude = np.abs(np.fft.fft(y))[:n//2]
        freqs = np.fft.fftfreq(n, 1/sr)[:n//2]
        # Find peak
        peak_idx = np.argmax(fft_magnitude)
        return freqs[peak_idx], y, sr
    except:
        return None, None, None

def analyze_and_plot(ax_wave, ax_fft, file_path, y, sr, peak_freq, label, color):
    # 1. Plot Waveform (Time Domain)
    librosa.display.waveshow(y, sr=sr, ax=ax_wave, color=color, alpha=0.8)
    ax_wave.set_title(f"Waveform: {label}", fontsize=10, fontweight='bold')
    ax_wave.set_xlabel("Time (s)")
    ax_wave.set_ylabel("Amplitude")
    ax_wave.grid(False)

    # 2. Plot Spectrum (Frequency Domain)
    n = len(y)
    fft_magnitude = np.abs(np.fft.fft(y))[:n//2]
    freqs = np.fft.fftfreq(n, 1/sr)[:n//2]
    
    ax_fft.plot(freqs, fft_magnitude, color=color)
    ax_fft.set_xlim(0, 500)  # Focus on the 'Thump' range
    ax_fft.fill_between(freqs, fft_magnitude, color=color, alpha=0.3)
    
    ax_fft.set_title(f"FFT Spectrum (Peak: {peak_freq:.1f} Hz)", fontsize=10, fontweight='bold')
    ax_fft.set_xlabel("Frequency (Hz)")
    ax_fft.set_ylabel("Magnitude")
    ax_fft.grid(True, linestyle='--', alpha=0.5)
    
    # Threshold Line
    ax_fft.axvline(180, color='red', linestyle='--', linewidth=1, label="Threshold (180Hz)")
    ax_fft.legend(loc='upper right', fontsize=8)

def main():
    print(f"🔍 Scanning folder '{DATASET_FOLDER}' for best samples...")
    
    files = [os.path.join(DATASET_FOLDER, f) for f in os.listdir(DATASET_FOLDER) if f.endswith('.wav')]
    
    if not files:
        print("❌ Error: No .wav files found in 'dataset' folder.")
        return

    # Scan all files to find the Lowest and Highest frequency
    results = []
    for f in files:
        freq, y, sr = get_peak_frequency(f)
        if freq:
            results.append((freq, f, y, sr))

    if not results:
        print("❌ Error: Could not process audio files.")
        return

    # Sort by frequency
    results.sort(key=lambda x: x[0])
    
    # Pick Best Candidates
    ripe_candidate = results[0]   # Lowest Frequency
    unripe_candidate = results[-1] # Highest Frequency

    print(f"✅ Selected RIPE sample: {os.path.basename(ripe_candidate[1])} ({ripe_candidate[0]:.1f} Hz)")
    print(f"✅ Selected UNRIPE sample: {os.path.basename(unripe_candidate[1])} ({unripe_candidate[0]:.1f} Hz)")

    # Plotting
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Plot Ripe (Left Column)
    analyze_and_plot(axes[0,0], axes[1,0], ripe_candidate[1], ripe_candidate[2], ripe_candidate[3], 
                     ripe_candidate[0], "Ripe (Deep Sound)", "green")
    
    # Plot Unripe (Right Column)
    analyze_and_plot(axes[0,1], axes[1,1], unripe_candidate[1], unripe_candidate[2], unripe_candidate[3], 
                     unripe_candidate[0], "Unripe (High Sound)", "blue")
    
    plt.tight_layout()
    plt.savefig("Fig3_Audio_Analysis.png", dpi=300)
    print("🎉 Success! Saved 'Fig3_Audio_Analysis.png'")
    plt.show()

if __name__ == "__main__":
    main()