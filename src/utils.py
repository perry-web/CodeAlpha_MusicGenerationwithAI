# src/utils.py
from pathlib import Path
import pickle
from music21 import note, chord, stream, tempo

def save_pickle(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)

def sequence_to_midi(token_sequence, int_to_token, out_path="outputs/generated.mid", quarter_length=0.5, bpm=120):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s = stream.Stream()
    s.append(tempo.MetronomeMark(number=bpm))
    for tok in token_sequence:
        token = int_to_token[tok]
        if '.' in token or '-' in token:  # chord tokens use '.' or '-'
            sep = '.' if '.' in token else '-'
            notes = []
            for p in token.split(sep):
                try:
                    n = note.Note(int(p))
                except Exception:
                    n = note.Note(p)
                notes.append(n)
            ch = chord.Chord(notes)
            ch.duration.quarterLength = quarter_length
            s.append(ch)
        else:
            try:
                n = note.Note(int(token))
            except Exception:
                n = note.Note(token)
            n.duration.quarterLength = quarter_length
            s.append(n)
    s.write('midi', fp=str(out_path))
    return str(out_path)
