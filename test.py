import kagglehub
import numpy as np
import mir_eval
from pathlib import Path
from beat_this.inference import File2Beats

# Load audio
dataset_path = Path(kagglehub.dataset_download(
    "andradaolteanu/gtzan-dataset-music-genre-classification"
))

audio_path = dataset_path / "Data/genres_original/blues/blues.00000.wav"

# Initialize model
file2beats = File2Beats(
    checkpoint_path="final0",
    device="cpu",
    dbn=False
)

# Predicted beats and downbeats
beats, downbeats = file2beats(str(audio_path))

# Find annotation file
annotation_dir = Path("beat_this_annotations/gtzan")

matches = list(annotation_dir.rglob("*blues*00000*"))

print("Matching files:", matches)

if not matches:
    raise FileNotFoundError("No matching annotation file found")

annotation_path = matches[0]
print("Using annotation:", annotation_path)

# Load ground truth
annotations = np.loadtxt(annotation_path)

true_beats = annotations[:, 0]
true_downbeats = annotations[annotations[:, 1] == 1, 0]

# Compare timestamps
print("Predicted beats:", beats[:10])
print("Actual beats:", true_beats[:10])

print("Predicted downbeats:", downbeats[:10])
print("Actual downbeats:", true_downbeats[:10])

# Calculate F1 scores
beat_f1 = mir_eval.beat.f_measure(true_beats, beats)

downbeat_f1 = mir_eval.beat.f_measure(
    true_downbeats, downbeats
)

print(f"Beat F1: {beat_f1:.4f}")
print(f"Downbeat F1: {downbeat_f1:.4f}")

from collections import Counter

def derive_tempo(beats):
    if len(beats) < 2:
        return None

    beat_intervals = np.diff(beats)
    tempo = 60 / np.median(beat_intervals)

    return tempo


def derive_meter(beats, downbeats):
    if len(downbeats) < 2:
        return None

    beats_per_bar = []

    for start, end in zip(downbeats[:-1], downbeats[1:]):
        count = np.sum(
            (beats >= start - 0.001) &
            (beats < end - 0.001)
        )
        beats_per_bar.append(int(count))

    meter = Counter(beats_per_bar).most_common(1)[0][0]

    return meter


# Predicted tempo and meter
predicted_tempo = derive_tempo(beats)
predicted_meter = derive_meter(beats, downbeats)

# Ground-truth tempo and meter
true_tempo = derive_tempo(true_beats)
true_meter = derive_meter(true_beats, true_downbeats)

# Compare results
print("\n--- Tempo ---")
print("Predicted tempo:", predicted_tempo, "BPM")
print("Actual tempo:", true_tempo, "BPM")

print("\n--- Meter ---")
print("Predicted meter:", predicted_meter)
print("Actual meter:", true_meter)

if predicted_tempo is not None and true_tempo is not None:
    print("\nTempo absolute error:",
          abs(predicted_tempo - true_tempo), "BPM")

if predicted_meter is not None and true_meter is not None:
    print("Meter prediction correct:",
          predicted_meter == true_meter)