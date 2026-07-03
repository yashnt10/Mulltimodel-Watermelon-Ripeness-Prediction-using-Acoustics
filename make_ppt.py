from pptx import Presentation
from pptx.util import Inches, Pt
import os

# Create presentation
prs = Presentation()

# --- Slide 1: Title Slide ---
slide_layout = prs.slide_layouts[0] # 0 is Title Slide
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]

title.text = "Watermelon Ripeness Prediction using Acoustic Signal Processing and Machine Vision"
subtitle.text = (
    "Mini Project (MP2911) - Zeroth Review\n\n"
    "Presented by: Yash N T (URK23CS7132)\n"
    "Guide: Pramod Mathew Jacob\n"
    "CSE (AI & AIML) - 2023–2027 Batch"
)

# --- Slide 2: Problem Statement ---
slide_layout = prs.slide_layouts[1] # 1 is Title and Content
slide = prs.slides.add_slide(slide_layout)
slide.shapes.title.text = "Domain & Problem Statement"
content = slide.placeholders[1].text_frame
content.text = "Domain: Artificial Intelligence & Machine Learning / Signal Processing"
p = content.add_paragraph()
p.text = "The Challenge: Watermelon ripeness is difficult to judge because the thick rind hides internal quality."
p.level = 1
p = content.add_paragraph()
p.text = "Current Limitations:"
p.level = 0
p = content.add_paragraph()
p.text = "Manual 'Thumping': Relies on subjective human hearing (high error rates)."
p.level = 1
p = content.add_paragraph()
p.text = "Industrial Solutions: MRI and Ultrasonic sensors exist but are prohibitively expensive."
p.level = 1

# --- Slide 3: Objectives ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Project Objectives"
content = slide.placeholders[1].text_frame
content.text = "Digitize Acoustic Analysis:"
p = content.add_paragraph()
p.text = "Replace the human ear with a microphone and use FFT to analyze 'thump' frequency shifts objectively."
p.level = 1
p = content.add_paragraph()
p.text = "Quantify Visual Cues:"
p.level = 0
p = content.add_paragraph()
p.text = "Utilize Computer Vision to measure the 'Ground Spot' (yellow patch) as a maturity indicator."
p.level = 1
p = content.add_paragraph()
p.text = "Multimodal Fusion:"
p.level = 0
p = content.add_paragraph()
p.text = "Develop a decision model that integrates both acoustic (density) and visual (maturity) data to eliminate false positives."
p.level = 1

# --- Slide 4: Literature Survey ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Literature Survey (Background Study)"
content = slide.placeholders[1].text_frame
content.text = "Karjagi et al. [1]: Proposed a multimodal system but processed audio and images separately, leading to conflicts."
p = content.add_paragraph()
p.text = "Lin et al. [2]: Developed 'WatermelonTalk' (IoT). Effective, but heavy cloud computing requirements (not edge-friendly)."
p = content.add_paragraph()
p.text = "Arboleda et al. [7]: Used NIRS (Near Infrared Spectroscopy). Highly accurate but extremely expensive."
p = content.add_paragraph()
p.text = "Rizam et al. [11]: Validated that standard mobile microphones can capture necessary frequency responses (80-500 Hz)."
p = content.add_paragraph()
p.text = "Research Gap: There is no affordable, offline, multimodal fusion system that runs on standard edge hardware."

# --- Slide 5: Proposed Methodology ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Proposed Methodology"
content = slide.placeholders[1].text_frame
content.text = "1. Acoustic Module:"
p = content.add_paragraph()
p.text = "Noise reduction -> FFT -> Spectral Centroid extraction (Low Freq = Ripe, High Freq = Unripe)."
p.level = 1
p = content.add_paragraph()
p.text = "2. Visual Module:"
p.level = 0
p = content.add_paragraph()
p.text = "RGB to HSV conversion -> Yellow Masking -> Calculate Yellow Ratio."
p.level = 1
p = content.add_paragraph()
p.text = "3. Decision Fusion:"
p.level = 0
p = content.add_paragraph()
p.text = "Combines outputs. If sensors disagree, the system handles 'Uncertainty' to prevent false positives."
p.level = 1

# --- Slide 6: Tools & Technologies ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Tools & Technologies"
content = slide.placeholders[1].text_frame
content.text = "Programming Language: Python 3.10"
p = content.add_paragraph()
p.text = "User Interface: Streamlit (Web-based UI for real-time testing)"
p = content.add_paragraph()
p.text = "Audio Processing: Librosa (for Fast Fourier Transform and Feature Extraction)"
p.level = 0
p = content.add_paragraph()
p.text = "Image Processing: OpenCV (for Color Space conversion and ROI Masking)"
p = content.add_paragraph()
p.text = "Machine Learning: Scikit-learn (K-Means Clustering for unsupervised thresholding)"

# --- Slide 7: Current Progress / Results ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Current Progress & Validation"
content = slide.placeholders[1].text_frame
content.text = "System Status: Functional Real-Time Prototype Developed."
p = content.add_paragraph()
p.text = "Clustering Analysis: K-Means successfully separated 'Ripe' and 'Unripe' clusters dynamically."
p = content.add_paragraph()
p.text = "Sensor Fusion Success: Successfully programmed 'Conflict Resolution' logic for ambiguous cases."
p = content.add_paragraph()
p.text = "Accuracy: The proposed multi-modal system achieves an ~85.0% accuracy in initial testing."
p = content.add_paragraph()
p.text = "(Will demonstrate screenshots of RIPE, UNRIPE, and UNCERTAIN results)"
p.font.italic = True

# --- Slide 8: Conclusion & Future Scope ---
slide = prs.slides.add_slide(prs.slide_layouts[1])
slide.shapes.title.text = "Conclusion & Future Scope"
content = slide.placeholders[1].text_frame
content.text = "Conclusion:"
p = content.add_paragraph()
p.text = "The system successfully digitizes the traditional selection process."
p.level = 1
p = content.add_paragraph()
p.text = "Fusing acoustic and visual data overcomes the limitations of single-sensor errors."
p.level = 1
p = content.add_paragraph()
p.text = "Future Scope:"
p.level = 0
p = content.add_paragraph()
p.text = "Extending the algorithm to support other melon varieties (e.g., Muskmelon)."
p.level = 1
p = content.add_paragraph()
p.text = "Deploying the Python model as a lightweight mobile application for edge computing."
p.level = 1

# Save the presentation
output_file = "Zeroth_Review_Presentation.pptx"
prs.save(output_file)
print(f"Presentation generated successfully as '{output_file}'!")