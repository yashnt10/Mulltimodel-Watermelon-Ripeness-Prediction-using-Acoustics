# 🍉 Multimodal Watermelon Ripeness Prediction System

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/streamlit-dashboard-FF4B4B.svg)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/opencv-vision-4caf50.svg)](https://opencv.org/)
[![Librosa](https://img.shields.io/badge/librosa-audio-orange.svg)](https://librosa.org/)

An advanced, low-cost, portable system that predicts watermelon ripeness by combining **Acoustic Signal Processing** and **Machine Vision**. This project digitizes the traditional human "thumping" method and merges it with visual maturity assessment to achieve high-accuracy, edge-friendly predictions.

---

## 📌 Project Overview
Judgement of watermelon ripeness is notoriously difficult because its thick rind conceals the interior. Traditional methods depend heavily on subjective hand-thumping or costly industrial infrastructure (MRI, Ultrasonic scanners). 

This project implements a **multimodal decision-fusion engine** that evaluates:
1. **Acoustic Density**: Computes the *Spectral Centroid* (pitch) of a recorded thumping sound using Fast Fourier Transform (FFT). Ripe watermelons, being less dense, exhibit a lower pitch (< 180 Hz).
2. **Visual Maturity**: Measures the *Yellow Ground Spot* ratio using HSV thresholding. Ripe watermelons develop a prominent yellow patch where they rest on the ground (> 5.0% surface ratio).

---

## 🏗️ Architecture Design
The system merges these two sensory modalities using a Decision Tree Fusion ruleset to yield the final classification.

```mermaid
graph TD
    %% Input Layer
    A1[🎤 Microphone Input] --> B1[🧹 Noise Reduction & Bandpass Filter 80-500Hz]
    A2[📸 Camera Input] --> B2[✂️ Center ROI Crop & HSV Conversion]

    %% Feature Extraction Layer
    B1 --> C1[📊 FFT & Spectral Centroid Extraction]
    B2 --> C2[🟡 Yellow Color Masking]

    %% Thresholding Layer
    C1 --> D1[🔍 Acoustic Classification: Ripe < 180Hz]
    C2 --> D2[🔍 Visual Classification: Spot > 5%]

    %% Fusion Layer
    D1 --> E[🧠 Multimodal Fusion Logic]
    D2 --> E

    %% Output Layer
    E --> F1[✅ Final Prediction: RIPE]
    E --> F2[❌ Final Prediction: UNRIPE]
    E --> F3[⚠️ Leaning / Ambiguous Case]

    style A1 fill:#ffebee,stroke:#b71c1c,stroke-width:2px
    style A2 fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style E fill:#fffde7,stroke:#fbc02d,stroke-width:2px
    style F1 fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style F2 fill:#ffebee,stroke:#b71c1c,stroke-width:2px
```

---

## 📂 Codebase Directory & Modules

Below is the list of key python implementation scripts in the project:

### Core Applications
*   [mini_p_app.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/mini_p_app.py): The main Streamlit web application. Features a premium responsive dashboard, live audio/image uploaders, spectral centroid frequency plotting, and real-time inference displays.
*   [final_system.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/final_system.py): The core terminal-based analysis pipeline. Performs calculations and saves detailed visual signal representations to file.

### Verification & Simulations
*   [run_project.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/run_project.py): Simulates diverse testing scenarios (Perfect Ripe, Perfect Unripe, and Ambiguous conflicts) to test decision-fusion rules.
*   [real_cross_validation.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/real_cross_validation.py): Performs K-Fold cross-validation directly on files in the workspace folders to validate system accuracy.
*   [calculate_accuracy.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/calculate_accuracy.py) & [plot_accuracy.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/plot_accuracy.py): Mathematical scripts verifying cluster validation, scoring algorithm purity, and graphing accuracy boundaries.

### Helper Utilities
*   [convert_files.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/convert_files.py): Automatically batches and converts raw WhatsApp audio files (`.aac`) in the dataset to `.wav` files using `moviepy`.
*   [diagram.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/diagram.py): Standardizes and renders the static project architecture flow diagram.
*   [make_ppt.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/make_ppt.py): Script generating the Microsoft PowerPoint review slides presentation ([WatermelonPPT.pptx](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/WatermelonPPT.pptx)).

### Data Synthesis & Variations
*   [generate_scenarios.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/generate_scenarios.py)
*   [generate_visual_variations.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/generate_visual_variations.py)
*   [generate_auto_audio_fig3.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/generate_auto_audio_fig3.py)
*   [generate_fig6_chart.py](file:///c:/Users/ntyas/OneDrive/Documents/Desktop/MINI_P_PROJECT/generate_fig6_chart.py)

---

## 🛠️ Prerequisites & Installation

To run this application locally, ensure you have **Python 3.8+** installed. You will need standard signal processing, machine vision, and UI development frameworks:

```bash
pip install streamlit numpy opencv-python librosa matplotlib scikit-learn python-pptx moviepy
```

> [!NOTE]
> Since the audio conversion utility leverages `moviepy`, it may download the lightweight `ffmpeg` binary automatically during its first execution.

---

## 🚀 Running the Project

### 1. Launch the Streamlit Dashboard (GUI)
Start the interactive application in your browser:
```bash
streamlit run mini_p_app.py
```
*   **Sensor Inputs Tab**: Upload `.wav` sound recordings and `.jpg` surface pictures.
*   **AI Analysis Tab**: View calculated outputs, live spectral charts, yellow color masking masks, and predictions.

### 2. Verify Scenarios via Terminal
Run simulated test scenarios representing clear-cut classifications and boundary edge cases:
```bash
python run_project.py
```

### 3. Generate Presentation Review Slides
Compile the project slides automatically to a `.pptx` file:
```bash
python make_ppt.py
```

### 4. Build Architecture and Signal Plots
Run the following scripts to re-generate the system flowchart and signal diagrams:
```bash
python diagram.py
python final_system.py
```

---

## 📊 Core Algorithms Explained

### Acoustic Frequency Domain Mapping
The acoustic spectrum limits noise by ignoring frequencies below $80\text{ Hz}$ (air currents/handling noises) and above $500\text{ Hz}$ (ambient clicks). Fast Fourier Transform outputs a frequency spectrum. The **Spectral Centroid** is computed as:

$$\text{Spectral Centroid} = \frac{\sum_{i=1}^{N} f_i \cdot X(f_i)}{\sum_{i=1}^{N} X(f_i)}$$

Where $f_i$ is the frequency bin, and $X(f_i)$ represents its magnitude.

### Visual HSV Color Thresholding
To account for varying lighting conditions and white glare reflections, images are cropped to the center $60\%$ (focusing strictly on the fruit) and converted to the HSV (Hue, Saturation, Value) color space. Mask bounds are defined as:
*   **Hue**: $15 \rightarrow 35$ (covers the orange-yellow spectrum)
*   **Saturation**: $80 \rightarrow 255$ (omits pale glare)
*   **Value**: $80 \rightarrow 255$ (filters shadow noise)

---

## 🎓 Academic Presentation Info
*   **Domain**: Artificial Intelligence, Machine Vision, & Digital Signal Processing
*   **Course**: Mini Project (MP2911)
*   **Presenter**: Yash N T (URK23CS7132)
*   **Academic Year**: CSE (AI & AIML) - 2023–2027
*   **Project Guide**: Dr. Pramod Mathew Jacob
