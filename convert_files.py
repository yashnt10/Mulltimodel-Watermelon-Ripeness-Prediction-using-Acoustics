import os
from moviepy.editor import AudioFileClip

# --- CONFIGURATION ---
SOURCE_FOLDER = "dataset"  # Where your .aac files are

def convert_aac_to_wav():
    print("--- STARTING FREE CONVERTER ---")
    
    # 1. Check folder
    if not os.path.exists(SOURCE_FOLDER):
        print(f"❌ Error: Folder '{SOURCE_FOLDER}' not found.")
        return

    # 2. Find all AAC files
    files = [f for f in os.listdir(SOURCE_FOLDER) if f.lower().endswith('.aac')]
    print(f"✅ Found {len(files)} .aac files to convert.")

    if len(files) == 0:
        print("No .aac files found! Are they in the 'dataset' folder?")
        return

    # 3. Loop and Convert
    count = 0
    for file in files:
        aac_path = os.path.join(SOURCE_FOLDER, file)
        wav_name = os.path.splitext(file)[0] + ".wav"
        wav_path = os.path.join(SOURCE_FOLDER, wav_name)
        
        # Skip if .wav already exists
        if os.path.exists(wav_path):
            print(f"Skipping {file} (WAV already exists)")
            continue

        try:
            print(f"Converting {count+1}/{len(files)}: {file}...")
            # The magic line that converts audio
            clip = AudioFileClip(aac_path)
            clip.write_audiofile(wav_path, logger=None) # logger=None hides the spammy progress bar
            clip.close() # Close the file to free memory
            count += 1
        except Exception as e:
            print(f"⚠️ Failed to convert {file}: {e}")

    print(f"\n🎉 DONE! Converted {count} files.")
    print("You can now run the main analysis script.")

if __name__ == "__main__":
    convert_aac_to_wav()