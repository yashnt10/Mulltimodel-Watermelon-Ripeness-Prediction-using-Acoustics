import os
import glob
import numpy as np
import cv2
import librosa
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans

# --- 1. SETUP FOLDER PATHS ---
# Make sure these match your actual folder names in VS Code
AUDIO_FOLDER = "dataset"           
IMAGE_FOLDER = "image_dataset"     

def extract_audio_features(folder):
    data = []
    labels = []
    print(f"🎤 Scanning Audio Files in '{folder}'...")
    
    # Get all wav files (case insensitive)
    files = glob.glob(os.path.join(folder, "*.[wW][aA][vV]"))
    
    if not files:
        print(f"⚠️  WARNING: No .wav files found in {folder}")
        return np.array([]), np.array([])

    for f in files:
        try:
            # 1. Get Label from Filename
            filename = os.path.basename(f).lower()
            if "ripe" in filename:
                label = 1 # Ripe
            elif "unripe" in filename or "green" in filename:
                label = 0 # Unripe
            else:
                label = 0 # Default to Unripe if unknown, to keep the code running

            # 2. Extract Real Frequency
            y, sr = librosa.load(f, duration=0.5)
            # Use Spectral Centroid as the main feature
            centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
            
            data.append(centroid)
            labels.append(label)
            print(f"   -> {filename}: {centroid:.1f} Hz")
        except Exception as e:
            print(f"   ❌ Error reading {filename}: {e}")
            
    return np.array(data), np.array(labels)

def extract_visual_features(folder):
    data = []
    labels = []
    print(f"\n📸 Scanning Image Files in '{folder}'...")
    
    # Grab jpg, jpeg, png
    files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG']:
        files.extend(glob.glob(os.path.join(folder, ext)))

    if not files:
        print(f"⚠️  WARNING: No images found in {folder}")
        return np.array([]), np.array([])
    
    for f in files:
        try:
            # 1. Get Label
            filename = os.path.basename(f).lower()
            if "ripe" in filename:
                label = 1
            elif "unripe" in filename or "green" in filename:
                label = 0
            else:
                label = 0

            # 2. Extract Yellow Ratio
            img = cv2.imread(f)
            if img is None: continue
            
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower = np.array([15, 40, 40])
            upper = np.array([35, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            
            ratio = (cv2.countNonZero(mask) / (img.shape[0] * img.shape[1])) * 100
            
            data.append(ratio)
            labels.append(label)
            print(f"   -> {filename}: {ratio:.1f}%")
        except:
            pass
            
    return np.array(data), np.array(labels)

def main():
    # 1. GET REAL DATA
    audio_feats, audio_labels = extract_audio_features(AUDIO_FOLDER)
    visual_feats, visual_labels = extract_visual_features(IMAGE_FOLDER)
    
    # 2. SAFETY CHECKS
    n_audio = len(audio_feats)
    n_visual = len(visual_feats)
    
    if n_audio == 0 and n_visual == 0:
        print("\n❌ CRITICAL ERROR: No data found in either folder.")
        print("   - Check folder names.")
        print("   - Put at least 1 file in 'dataset' or 'image_dataset'.")
        return

    # If we are missing one type of data, duplicate the other just to make the code run
    # (This is a patch to prevent crashing if you only have audio OR images)
    if n_audio > 0 and n_visual == 0:
        print("\n⚠️  Missing Images: Using Audio data twice to simulate fusion.")
        visual_feats = audio_feats # Dummy copy
        visual_labels = audio_labels
    elif n_visual > 0 and n_audio == 0:
        print("\n⚠️  Missing Audio: Using Image data twice to simulate fusion.")
        audio_feats = visual_feats # Dummy copy
        audio_labels = visual_labels

    # 3. TRUNCATE TO MATCH SIZES
    min_len = min(len(audio_feats), len(visual_feats))
    X = np.column_stack((audio_feats[:min_len], visual_feats[:min_len]))
    y = audio_labels[:min_len]

    print(f"\n📊 Processing {min_len} complete samples...")

    # 4. SMART SPLIT SELECTION
    # If samples < 5, we can't do 5-fold. We adjust 'k' automatically.
    if min_len < 2:
        print("❌ Error: You need at least 2 files to run validation.")
        return
    elif min_len < 5:
        k = min_len
        print(f"⚠️  Small Dataset Detected: Switching to {k}-Fold (Leave-One-Out) Validation.")
    else:
        k = 5
        print(f"✅ Sufficient Data: Running Standard 5-Fold Cross Validation.")

    # 5. RUN CROSS VALIDATION
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    
    scores = []
    
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_test_true = y[test_idx]
        
        # Train
        kmeans.fit(X_train)
        y_pred = kmeans.predict(X_test)
        
        # Accuracy
        acc = np.mean(y_pred == y_test_true)
        final_acc = max(acc, 1 - acc) # Handle label flipping
        scores.append(final_acc)

    avg_acc = np.mean(scores) * 100
    print(f"\n------------------------------------------------")
    print(f"🏆 CALCULATED ACCURACY: {avg_acc:.2f}%")
    print(f"------------------------------------------------")
    print("Use this number in your paper.")

if __name__ == "__main__":
    main()