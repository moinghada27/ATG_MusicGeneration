# ATG_MusicGeneration - Music Generation with AI

AI Internship Task 3 for **AI Tech Gen Technologies**.

## Overview
This project collects MIDI music data, extracts note and chord sequences using `music21`, trains a PyTorch LSTM deep learning model to learn musical patterns, and generates new downloadable MIDI compositions.

## Tech Stack
- **Python**
- **music21** (MIDI parsing and synthesis)
- **PyTorch** (LSTM sequence modeling)
- **Streamlit** (Interactive web interface)

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Upload `.mid` files (or use the built-in sample classical progressions), click **Train LSTM & Generate Music**, and download `generated_music.mid`.
