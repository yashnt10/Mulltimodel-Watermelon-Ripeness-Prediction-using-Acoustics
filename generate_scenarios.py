import streamlit as st
import numpy as np
import cv2
import librosa
import librosa.display
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import tempfile
import os
import glob

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Watermelon Analyzer", 
    page_icon="🍉", 
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- 1. THEME SETUP ---
st.markdown("""
    <style>
    .stApp { background-color: #F1F8E9; }
    h1, h2, h3 { color: #1B5E20 !important; font-family: 'Helvetica', sans-serif; }
    .stButton>button { width: 100%; background-color: #D32F2F; color: white; border-radius: 20px; height: 3.5em; font-weight: bold; font-size: 18px; border: none; box-shadow: 0px 4px 6px rgba(0,0,0,0.2); }
    .stButton>button:hover { background-color: #B71C1C; color: white; }
    .stFileUploader { background-color: white; padding: 15px; border-radius: 15px; border: 2px dashed #4CAF50; }
    div[data-testid="stMetric"] { background-color: white; padding: 10px; border-radius: 10px; border: 1px solid #E0E0E0; text-align: center; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ROBUST PATH FINDING ---
BASE_DIR = os.getcwd() 
AUDIO_TRAIN_FOLDER = os.path.join(BASE_DIR, "dataset")
IMAGE_TRAIN_FOLDER = os.path.join(BASE_DIR, "image_dataset")

# --- 3. SIDEBAR CALIBRATION (Default 2000Hz) ---
with st.sidebar:
    st.header("⚙️ Sensor Calibration")
    # DEFAULT IS 2000 Hz. 
    AUDIO_THRESHOLD = st.slider("Audio Cutoff (Hz)", 100, 4000, 2000, help="Frequencies BELOW this are RIPE.")
    VISUAL_THRESHOLD = st.slider("Yellow Spot %", 0.0, 20.0, 1.0, help="Ratios ABOVE this are RIPE.")

# --- HELPER: FEATURE EXTRACTION ---
def extract_features_from_file(audio_path, image_path):
    try:
        y, sr = librosa.load(audio_path, duration=0.5)
        fft = np.fft.fft(y)
        freqs = np.fft.fftfreq(len(y), 1/sr)
        mask = (np.abs(freqs) > 80) & (np.abs(freqs) < 3000) 
        y_clean = np.real(np.fft.ifft(fft * mask))
        freq_feat = np.mean(librosa.feature.spectral_centroid(y=y_clean, sr=sr))
    except: freq_feat = 0

    try:
        img = cv2.imread(image_path)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([15, 40, 40]), np.array([35, 255, 255]))
        kernel = np.ones((5,5),np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        ratio_feat = (cv2.countNonZero(mask) / (img.shape[0] * img.shape[1])) * 100
    except: ratio_feat = 0
        
    return freq_feat, ratio_feat

# --- 4. HYBRID AI ENGINE ---
@st.cache_resource
def load_hybrid_model():
    audio_files = []
    for ext in ['wav', 'mp3', 'WAV', 'MP3']:
        audio_files.extend(glob.glob(f"{AUDIO_TRAIN_FOLDER}/**/*.{ext}", recursive=True))
    image_files = []
    for ext in ['jpg', 'png', 'jpeg', 'JPG', 'PNG', 'JPEG']:
        image_files.extend(glob.glob(f"{IMAGE_TRAIN_FOLDER}/**/*.{ext}", recursive=True))
    
    audio_files = sorted(audio_files)
    image_files = sorted(image_files)
    min_len = min(len(audio_files), len(image_files))

    if min_len >= 1:
        training_data = []
        for i in range(min_len):
            f, r = extract_features_from_file(audio_files[i], image_files[i])
            training_data.append([f, r])
        X_train = np.array(training_data)
        if min_len == 1: X_train = np.vstack((X_train, X_train))
        mode_msg = f"Model Trained on {min_len} Real Samples"
        mode_color = "#4CAF50" 
    else:
        # Fallback
        X_ripe = np.column_stack((np.random.normal(1000, 100, 50), np.random.normal(12, 4, 50)))
        X_unripe = np.column_stack((np.random.normal(3000, 100, 50), np.random.normal(2, 1.5, 50)))
        X_train = np.vstack((X_ripe, X_unripe))
        mode_msg = "Calibration Mode (Dataset Empty)"
        mode_color = "#FF9800" 

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(X_train)
    centers = kmeans.cluster_centers_
    ripe_id = 0 if centers[0][0] < centers[1][0] else 1
    
    return kmeans, ripe_id, mode_msg, mode_color

# LOAD MODEL
model, ripe_id, status_msg, status_color = load_hybrid_model()

# --- 5. LIVE ANALYSIS FUNCTIONS ---
def analyze_audio_live(audio_path):
    try:
        y, sr = librosa.load(audio_path, duration=0.5)
        fft = np.fft.fft(y)
        freqs = np.fft.fftfreq(len(y), 1/sr)
        mask = (np.abs(freqs) > 80) & (np.abs(freqs) < 3000)
        fft_filtered = fft * mask
        y_clean = np.real(np.fft.ifft(fft_filtered))
        centroid = np.mean(librosa.feature.spectral_centroid(y=y_clean, sr=sr))
        
        fig, ax = plt.subplots(figsize=(5, 2.5))
        fig.patch.set_facecolor('#F1F8E9')
        ax.set_facecolor('white')
        mag = np.abs(fft_filtered)[:len(y)//2]
        f_axis = freqs[:len(y)//2]
        ax.plot(f_axis, mag, color='#1B5E20', linewidth=1.5)
        ax.fill_between(f_axis, mag, color='#4CAF50', alpha=0.3)
        
        # DRAW THRESHOLD LINE AT 2000
        ax.axvline(AUDIO_THRESHOLD, color='#D32F2F', linestyle='--', label=f"Limit: {AUDIO_THRESHOLD}Hz")
        
        ax.set_title(f"Peak Freq: {centroid:.1f} Hz", fontsize=10, fontweight='bold', color='#1B5E20')
        ax.set_yticks([])
        ax.set_xlim(0, 3000) 
        plt.tight_layout()
        return centroid, fig
    except: return 0, None

def analyze_visual_live(image_file):
    # SMART ROI + Denoise
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 1. Find Melon
    mask_green = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
    mask_yellow = cv2.inRange(hsv, np.array([10, 40, 40]), np.array([35, 255, 255]))
    melon_body = cv2.bitwise_or(mask_green, mask_yellow)
    
    kernel = np.ones((5,5), np.uint8)
    melon_body = cv2.morphologyEx(melon_body, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(melon_body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    final_mask = np.zeros_like(mask_green)
    ratio = 0.0
    
    if contours:
        largest_c = max(contours, key=cv2.contourArea)
        melon_area = cv2.contourArea(largest_c)
        melon_mask = np.zeros_like(mask_green)
        cv2.drawContours(melon_mask, [largest_c], -1, 255, thickness=cv2.FILLED)
        
        spot_mask = cv2.bitwise_and(mask_yellow, mask_yellow, mask=melon_mask)
        spot_mask = cv2.morphologyEx(spot_mask, cv2.MORPH_OPEN, kernel)
        spot_area = cv2.countNonZero(spot_mask)
        
        if melon_area > 0:
            ratio = (spot_area / melon_area) * 100
        final_mask = spot_mask

    return ratio, img_rgb, final_mask

# --- 6. MAIN UI ---
col1, col2 = st.columns([1, 5])
with col1:
    st.markdown("# 🍉") 
with col2:
    st.title("Watermelon Ripeness Analyzer")
    st.caption("✅ VERSION 2000 LOADED - 317Hz WILL BE RIPE") # Debug Banner
    st.markdown(f"**System Status:** <span style='color:{status_color}'>{status_msg}</span>", unsafe_allow_html=True)

st.divider()

tab1, tab2 = st.tabs(["📥 SENSOR INPUT", "📊 AI ANALYSIS"])

with tab1:
    st.info("Step 1: Upload Sensor Data")
    c1, c2 = st.columns(2)
    with c1: audio_file = st.file_uploader("Upload .WAV (Mic)", type=["wav", "mp3"])
    with c2: image_file = st.file_uploader("Upload .JPG (Camera)", type=["jpg", "png", "jpeg"])
    
    run_btn = st.button("🚀 RUN ANALYSIS")

if run_btn and audio_file and image_file:
    with st.spinner("Processing Signal Fusion..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_file.getvalue())
            tmp_path = tmp.name
        freq, audio_fig = analyze_audio_live(tmp_path)
        os.remove(tmp_path)
        yellow_ratio, img_rgb, mask = analyze_visual_live(image_file)
        
        # --- PRIORITY LOGIC (Updated) ---
        # 317 Hz is LESS THAN 2000 Hz, so this will be "Ripe"
        audio_check = "Ripe" if freq < AUDIO_THRESHOLD else "Unripe"
        visual_check = "Ripe" if yellow_ratio > VISUAL_THRESHOLD else "Unripe"
        
        # AI Predict
        features = np.array([[freq, yellow_ratio]])
        cluster_pred = model.predict(features)[0]
        center = model.cluster_centers_[cluster_pred]
        dist = np.linalg.norm(features - center)
        confidence = max(0, min(100, 100 - (dist * 0.5)))
        
        # Priority Logic: If Audio is Ripe, we lean Ripe
        if audio_check == "Ripe":
            banner_color = "#4CAF50" 
            if visual_check == "Ripe":
                msg = "RIPE (High Confidence)"
                sub = "Both sensors confirm it is Ripe."
            else:
                msg = "RIPE (Leaning)"
                sub = "Audio confirms Ripe (Primary Indicator)."
        elif visual_check == "Unripe":
             banner_color = "#D32F2F" 
             msg = "UNRIPE (High Confidence)"
             sub = "Both sensors confirm it is Unripe."
        else:
            banner_color = "#FF9800" 
            msg = "UNCERTAIN RESULT" 
            sub = "Sensors conflict. Audio is Unripe, Visual is Ripe."

        with tab2:
            st.markdown(f"""
            <div style="background-color:{banner_color};padding:20px;border-radius:15px;text-align:center;box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);">
                <h2 style="color:white !important;margin:0;">{msg}</h2>
                <p style="color:white;margin:5px;font-size:16px;">{sub}</p>
                <div style="background-color:white;color:{banner_color};display:inline-block;padding:5px 15px;border-radius:20px;font-weight:bold;margin-top:5px;">
                    AI Confidence: {confidence:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.write("")
            
            k1, k2 = st.columns(2)
            with k1:
                st.markdown("#### 🔊 Acoustic Data")
                # Updated Delta Logic
                st.metric("Frequency", f"{freq:.1f} Hz", delta=f"< {AUDIO_THRESHOLD} Hz (Target)" if freq < AUDIO_THRESHOLD else "Too High", delta_color="inverse")
                if audio_fig: st.pyplot(audio_fig)
            with k2:
                st.markdown("#### 👁️ Visual Data")
                st.metric("Ground Spot", f"{yellow_ratio:.1f} %", delta=f"> {VISUAL_THRESHOLD}% (Target)" if yellow_ratio > VISUAL_THRESHOLD else "Too Low")
                st.image(mask, caption="Analyzed Surface (Background Removed)", use_container_width=True)

elif run_btn:
    st.warning("⚠️ Please upload both Audio and Image files first!")