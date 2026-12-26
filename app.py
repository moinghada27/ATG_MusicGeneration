import os
import glob
import random
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from music21 import converter, instrument, note, chord, stream

st.set_page_config(page_title="AI Music Generator", page_icon="🎵")
st.title("🎵 AI Music Generation with LSTM")
st.write("Train an LSTM neural network on MIDI sequences and generate new music.")

DATA_DIR = "midi_songs"
OUTPUT_MIDI = "generated_music.mid"
os.makedirs(DATA_DIR, exist_ok=True)


# --- STEP 1: Create Sample MIDI Dataset (if folder is empty) ---
def create_sample_midis():
    if len(glob.glob(f"{DATA_DIR}/*.mid")) > 0:
        return
    progressions = [
        ["C4", "E4", "G4", "B4", "C5", "B4", "G4", "E4", "F4", "A4", "C5", "E5", "G4", "B4", "D5", "C5"],
        ["A3", "C4", "E4", "G4", "F3", "A3", "C4", "E4", "D3", "F3", "A3", "C4", "E3", "G#3", "B3", "E4"],
        ["D4", "F#4", "A4", "C#5", "G4", "B4", "D5", "F#5", "A4", "C#5", "E5", "G5", "D4", "F#4", "A4", "D5"],
    ]
    for idx, notes_list in enumerate(progressions):
        s = stream.Stream()
        s.append(instrument.Piano())
        for n in notes_list * 4:
            new_note = note.Note(n)
            new_note.quarterLength = 0.5
            s.append(new_note)
        s.write("midi", fp=os.path.join(DATA_DIR, f"sample_{idx + 1}.mid"))


# --- STEP 2: Preprocess MIDI Data using music21 ---
def extract_notes():
    create_sample_midis()
    notes = []
    for file in glob.glob(f"{DATA_DIR}/*.mid"):
        midi = converter.parse(file)
        parts = instrument.partitionByInstrument(midi)
        elements = parts.parts[0].recurse() if parts else midi.flat.notes
        for element in elements:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append(".".join(str(n) for n in element.normalOrder))
    return notes


# --- STEP 3: Build PyTorch LSTM Model ---
class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# --- STEP 4 & 5: Train Model and Generate MIDI ---
def train_and_generate(notes, seq_length=8, epochs=40, gen_length=50, temperature=0.8):
    vocab = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(vocab)}
    int_to_note = {i: n for i, n in enumerate(vocab)}

    X, y = [], []
    for i in range(len(notes) - seq_length):
        X.append([note_to_int[n] for n in notes[i : i + seq_length]])
        y.append(note_to_int[notes[i + seq_length]])

    X_tensor = torch.tensor(X, dtype=torch.long)
    y_tensor = torch.tensor(y, dtype=torch.long)

    model = MusicLSTM(len(vocab))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    progress_bar = st.progress(0)
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()
        progress_bar.progress((epoch + 1) / epochs)

    # Generate new note sequence
    model.eval()
    start_idx = random.randint(0, len(X) - 1)
    pattern = list(X[start_idx])
    generated_notes = []

    with torch.no_grad():
        for _ in range(gen_length):
            inp = torch.tensor([pattern], dtype=torch.long)
            logits = model(inp)[0] / temperature
            probs = torch.softmax(logits, dim=0).numpy()
            next_idx = np.random.choice(len(vocab), p=probs)
            generated_notes.append(int_to_note[next_idx])
            pattern.append(next_idx)
            pattern = pattern[1:]

    # Convert generated sequence back to MIDI
    offset = 0
    output_notes = []
    for item in generated_notes:
        if "." in item or item.isdigit():
            notes_in_chord = [note.Note(int(n)) for n in item.split(".")]
            for n in notes_in_chord:
                n.storedInstrument = instrument.Piano()
            new_chord = chord.Chord(notes_in_chord)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(item)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=OUTPUT_MIDI)
    return generated_notes, loss.item()


# --- UI Controls ---
uploaded_files = st.file_uploader(
    "Upload training MIDI files (.mid) or leave empty to use built-in classical samples",
    type=["mid", "midi"],
    accept_multiple_files=True,
)
if uploaded_files:
    for f in uploaded_files:
        with open(os.path.join(DATA_DIR, f.name), "wb") as out_file:
            out_file.write(f.getbuffer())
    st.success(f"Saved {len(uploaded_files)} MIDI file(s) to `{DATA_DIR}/`.")

col1, col2, col3 = st.columns(3)
epochs = col1.slider("Training Epochs", 10, 100, 40)
gen_length = col2.slider("Notes to Generate", 20, 150, 60)
temperature = col3.slider("Creativity (Temperature)", 0.3, 1.5, 0.8)

if st.button("🎶 Train LSTM & Generate Music", type="primary"):
    with st.spinner("Preprocessing MIDI data and training LSTM..."):
        notes = extract_notes()
        generated_notes, final_loss = train_and_generate(
            notes, epochs=epochs, gen_length=gen_length, temperature=temperature
        )

    st.success(f"Training complete! Final Loss: `{final_loss:.4f}`")
    st.subheader("Generated Note Sequence")
    st.code(" → ".join(generated_notes[:30]) + " ...")

    with open(OUTPUT_MIDI, "rb") as midi_file:
        st.download_button(
            label="⬇️ Download Generated MIDI (.mid)",
            data=midi_file,
            file_name=OUTPUT_MIDI,
            mime="audio/midi",
        )
