import os
import librosa
import cv2
import numpy as np
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
AUDIO_FOLDER = "dataset"
IMAGE_FOLDER = "image_dataset"

def plot_audio_analysis(y, sr, centroid, filename):
    """
    Generates a graph showing the Sound Wave and the Frequency Pitch.
    """
    plt.figure(figsize=(10, 6))

    # 1. Plot Waveform (The "Thump" shape)
    plt.subplot(2, 1, 1)
    librosa.display.waveshow(y, sr=sr, color='blue', alpha=0.6)
    plt.title(f"Audio Waveform: {filename}")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.grid(True)

    # 2. Plot Frequency Spectrum (The "Pitch")
    plt.subplot(2, 1, 2)
    # Calculate simple spectrum (FFT)
    D = np.abs(librosa.stft(y))
    frequencies = librosa.fft_frequencies(sr=sr)
    mean_spectrum = np.mean(D, axis=1)
    
    # Plot the spectrum line
    plt.plot(frequencies, mean_spectrum, color='purple')
    
    # Draw a red line at the Centroid (The calculated pitch)
    plt.axvline(x=centroid, color='red', linestyle='--', label=f'Centroid: {centroid:.0f} Hz')
    
    plt.xlim(0, 1000) # Zoom in on 0-1000 Hz (where the thump happens)
    plt.title("Frequency Spectrum (Pitch Analysis)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("Fig3_Audio_Signal_Analysis.png")
    print("📊 Graph saved: Fig3_Audio_Signal_Analysis.png")
    plt.close()

def test_watermelon(audio_path, image_path):
    print("\n==========================================")
    print("   MINI P: FINAL SYSTEM TEST")
    print("==========================================")
    
    # --- 1. AUDIO TEST ---
    filename = os.path.basename(audio_path)
    print(f"🎧 Listening to: {filename}")
    
    try:
        y, sr = librosa.load(audio_path, duration=0.5)
        # Calculate Pitch (Spectral Centroid)
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        print(f"   -> Frequency: {centroid:.2f} Hz")
        
        # GENERATE THE GRAPH YOU ASKED FOR
        plot_audio_analysis(y, sr, centroid, filename)
        
        # LOGIC: Lower than 180Hz is usually Ripe
        if centroid < 180:
            audio_result = "RIPE"
        else:
            audio_result = "UNRIPE"
            
    except Exception as e:
        print(f"   Audio Error: {e}")
        audio_result = "UNKNOWN"

    # --- 2. VISUAL TEST ---
    print(f"👁️ Looking at: {os.path.basename(image_path)}")
    img = cv2.imread(image_path)
    
    if img is None:
        visual_result = "UNKNOWN"
    else:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([15, 40, 40])
        upper_yellow = np.array([35, 255, 255])
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        yellow_pixels = cv2.countNonZero(mask)
        total_pixels = img.shape[0] * img.shape[1]
        yellow_ratio = (yellow_pixels / total_pixels) * 100
        print(f"   -> Yellow Spot: {yellow_ratio:.2f}%")
        
        if yellow_ratio > 5.0:
            visual_result = "RIPE"
        else:
            visual_result = "UNRIPE"

    # --- 3. FINAL DECISION ---
    print("------------------------------------------")
    print(f"Audio Diagnosis:  {audio_result}")
    print(f"Visual Diagnosis: {visual_result}")
    
    if audio_result == "RIPE" and visual_result == "RIPE":
        final_decision = "✅ RIPE (High Confidence)"
    elif audio_result == "UNRIPE" and visual_result == "UNRIPE":
        final_decision = "❌ UNRIPE (High Confidence)"
    elif audio_result == "RIPE":
        final_decision = "⚠️ LEANING RIPE (Good Sound, Green Skin)"
    else:
        final_decision = "❌ LEANING UNRIPE (Bad Sound)"

    print(f"🏆 FINAL PREDICTION: {final_decision}")
    print("==========================================\n")

def main():
    # Auto-find files
    audio_files = [f for f in os.listdir(AUDIO_FOLDER) if f.lower().endswith('.wav')]
    if not audio_files: return

    selected_image = None
    for root, dirs, files in os.walk(IMAGE_FOLDER):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                selected_image = os.path.join(root, f)
                break
        if selected_image: break
    
    if selected_image and audio_files:
        test_watermelon(os.path.join(AUDIO_FOLDER, audio_files[0]), selected_image)

if __name__ == "__main__":
    main()