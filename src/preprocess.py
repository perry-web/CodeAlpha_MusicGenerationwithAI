# src/preprocess.py
import argparse
from pathlib import Path
from music21 import converter, instrument, note, chord
from tqdm import tqdm
import numpy as np
from src.tokenizer import build_token_mappings, save_mappings

def parse_midi_file(path):
    """Return sequence of tokens for a single midi file."""
    midi = converter.parse(str(path))
    parts = instrument.partitionByInstrument(midi)
    if parts:
        # choose the part with most notes (heuristic)
        best = max(parts.parts, key=lambda p: len(list(p.recurse().notes)))
        notes_to_parse = best.recurse().notes
    else:
        notes_to_parse = midi.flat.notes
    seq = []
    for el in notes_to_parse:
        if isinstance(el, note.Note):
            seq.append(str(el.pitch.midi))      # store as midi number string
        elif isinstance(el, chord.Chord):
            chord_tok = '.'.join(str(n.midi) for n in el.pitches)
            seq.append(chord_tok)
    return seq

def gather_sequences(midi_folder):
    midi_folder = Path(midi_folder)
    files = sorted([p for p in midi_folder.glob("**/*") if p.suffix.lower() in (".mid", ".midi")])
    sequences = []
    for f in tqdm(files, desc="Parsing MIDI files"):
        try:
            seq = parse_midi_file(f)
            if len(seq) > 8:
                sequences.append(seq)
        except Exception as e:
            print("Failed parsing", f, e)
    return sequences

def sequences_to_dataset(sequences, token_to_int, seq_length=32, step=1):
    # flatten or do per-file windows; we'll flatten but keep boundaries simple
    flat = []
    for seq in sequences:
        flat.extend(seq)
    encoded = [token_to_int[t] for t in flat if t in token_to_int]
    X = []
    y = []
    for i in range(0, len(encoded) - seq_length, step):
        X.append(encoded[i:i+seq_length])
        y.append(encoded[i+seq_length])
    return np.array(X, dtype=np.int32), np.array(y, dtype=np.int32)

def main(args):
    seqs = gather_sequences(args.midi_folder)
    print("Parsed", len(seqs), "sequences")
    token_to_int, int_to_token = build_token_mappings(seqs, min_freq=args.min_freq)
    print("Vocab size:", len(token_to_int))
    save_mappings(token_to_int, int_to_token, args.out_dir)
    X, y = sequences_to_dataset(seqs, token_to_int, seq_length=args.seq_length, step=args.step)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(args.out_dir) / "X.npy", X)
    np.save(Path(args.out_dir) / "y.npy", y)
    print("Saved X, y to", args.out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--midi_folder", default="data/midi")
    parser.add_argument("--out_dir", default="models")
    parser.add_argument("--seq_length", type=int, default=32)
    parser.add_argument("--min_freq", type=int, default=1)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    main(args)
