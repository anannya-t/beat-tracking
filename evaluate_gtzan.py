
import kagglehub
import numpy as np
import pandas as pd
import mir_eval

from pathlib import Path
from collections import Counter
from tqdm import tqdm
from beat_this.inference import File2Beats

# Configuration
USE_DBN = False

# Load dataset
dataset_path = Path(kagglehub.dataset_download(
    "andradaolteanu/gtzan-dataset-music-genre-classification"
))

audio_dir = dataset_path / "Data/genres_original"

annotation_dir = Path(
    "beat_this_annotations/gtzan/annotations/beats"
)

# Initialize model ONCE
file2beats = File2Beats(
    checkpoint_path="final0",
    device="cpu",
    dbn=USE_DBN
)


def derive_tempo(beats):
    if len(beats) < 2:
        return None

    intervals = np.diff(beats)
    intervals = intervals[intervals > 0]

    if len(intervals) == 0:
        return None

    return 60 / np.median(intervals)


def derive_meter(beats, downbeats):
    if len(downbeats) < 2:
        return None

    beats_per_bar = []

    for start, end in zip(downbeats[:-1], downbeats[1:]):
        count = np.sum(
            (beats >= start - 0.001) &
            (beats < end - 0.001)
        )

        if count > 0:
            beats_per_bar.append(int(count))

    if not beats_per_bar:
        return None

    return Counter(beats_per_bar).most_common(1)[0][0]


def meter_family(meter):
    if meter in [2, 4]:
        return "duple"
    elif meter == 3:
        return "triple"
    elif meter is None:
        return None
    else:
        return "other"


# Find all annotation files
annotation_files = sorted(annotation_dir.glob("*.beats"))

print("Number of annotated songs:", len(annotation_files))

if not annotation_files:
    raise FileNotFoundError("No annotation files found")

results = []
failed = []

for annotation_path in tqdm(annotation_files):

    # Example: gtzan_blues_00000.beats
    name = annotation_path.stem
    _, genre, number = name.split("_")

    # Convert annotation filename to audio filename
    audio_path = audio_dir / genre / f"{genre}.{number}.wav"

    if not audio_path.exists():
        failed.append({
            "song": name,
            "error": "Audio file not found"
        })
        continue

    try:
        # Load ground-truth annotations
        annotations = np.loadtxt(annotation_path, ndmin=2)

        true_beats = annotations[:, 0]
        true_downbeats = annotations[
            annotations[:, 1] == 1, 0
        ]

        # Run model inference
        beats, downbeats = file2beats(str(audio_path))

        # Beat and downbeat F1
        beat_f1 = mir_eval.beat.f_measure(
            true_beats, beats
        )

        downbeat_f1 = (
            mir_eval.beat.f_measure(
                true_downbeats, downbeats
            )
            if len(true_downbeats) > 0
            else np.nan
        )

        # Derive tempo
        predicted_tempo = derive_tempo(beats)
        true_tempo = derive_tempo(true_beats)

        # Derive meter
        predicted_meter = derive_meter(beats, downbeats)
        true_meter = derive_meter(true_beats, true_downbeats)

        # Tempo evaluation
        tempo_error = np.nan
        tempo_correct = np.nan

        if true_tempo is not None:
            tempo_correct = False

            if predicted_tempo is not None:
                tempo_error = abs(
                    predicted_tempo - true_tempo
                )

                tempo_correct = (
                    tempo_error / true_tempo <= 0.04
                )

        # Meter evaluation
        meter_correct = (
            predicted_meter == true_meter
            if true_meter is not None
            else np.nan
        )

        family_correct = (
            meter_family(predicted_meter) ==
            meter_family(true_meter)
            if true_meter in [2, 3, 4]
            else np.nan
        )

        # Store results
        results.append({
            "song": name,
            "genre": genre,
            "beat_f1": beat_f1,
            "downbeat_f1": downbeat_f1,
            "predicted_tempo": predicted_tempo,
            "true_tempo": true_tempo,
            "tempo_error": tempo_error,
            "tempo_correct": tempo_correct,
            "predicted_meter": predicted_meter,
            "true_meter": true_meter,
            "meter_correct": meter_correct,
            "family_correct": family_correct
        })

    except Exception as e:
        failed.append({
            "song": name,
            "error": str(e)
        })

# Convert results to DataFrame
df = pd.DataFrame(results)

if df.empty:
    raise RuntimeError("No songs successfully evaluated")

# Save results
suffix = "dbn" if USE_DBN else "no_dbn"

df.to_csv(f"gtzan_results_{suffix}.csv", index=False)

pd.DataFrame(
    failed, columns=["song", "error"]
).to_csv(f"gtzan_failed_{suffix}.csv", index=False)

# Overall evaluation
print("\n========== OVERALL RESULTS ==========")

print("Songs evaluated:", len(df))
print("Songs failed:", len(failed))

print(f"Mean beat F1: {df['beat_f1'].mean():.4f}")
print(f"Mean downbeat F1: {df['downbeat_f1'].mean():.4f}")

print(f"Mean tempo error: {df['tempo_error'].mean():.4f} BPM")
print(f"Tempo accuracy: {df['tempo_correct'].mean():.2%}")

print(f"Exact meter accuracy: {df['meter_correct'].mean():.2%}")
print(f"Meter family accuracy: {df['family_correct'].mean():.2%}")

print("Songs with ground-truth meter:", df["true_meter"].count())
print("Songs with calculable tempo error:", df["tempo_error"].count())

# Performance by genre
print("\n========== RESULTS BY GENRE ==========")

genre_results = df.groupby("genre")[
    [
        "beat_f1",
        "downbeat_f1",
        "tempo_error",
        "tempo_correct",
        "meter_correct",
        "family_correct"
    ]
].mean()

print(genre_results)

genre_results.to_csv(f"gtzan_genre_results_{suffix}.csv")

# Meter confusion matrix
print("\n========== METER CONFUSION MATRIX ==========")

valid_meter = df[df["true_meter"].notna()].copy()

confusion = pd.crosstab(
    valid_meter["true_meter"],
    valid_meter["predicted_meter"].fillna("Missing"),
    rownames=["Actual meter"],
    colnames=["Predicted meter"]
)

print(confusion)

confusion.to_csv(f"gtzan_confusion_{suffix}.csv")
