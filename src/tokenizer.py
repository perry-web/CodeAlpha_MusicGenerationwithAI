# src/tokenizer.py
from collections import Counter
import pickle
from pathlib import Path

def build_token_mappings(sequences, min_freq=1):
    # sequences: list of token lists (each song)
    cnt = Counter()
    for seq in sequences:
        cnt.update(seq)
    tokens = [t for t, c in cnt.items() if c >= min_freq]
    tokens = sorted(tokens)
    token_to_int = {t: i for i, t in enumerate(tokens)}
    int_to_token = {i: t for t, i in token_to_int.items()}
    return token_to_int, int_to_token

def save_mappings(token_to_int, int_to_token, out_dir):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    with open(p / "token_to_int.pkl", "wb") as f:
        pickle.dump(token_to_int, f)
    with open(p / "int_to_token.pkl", "wb") as f:
        pickle.dump(int_to_token, f)

def load_mappings(path):
    import pickle
    from pathlib import Path
    p = Path(path)
    token_to_int = pickle.load(open(p / "token_to_int.pkl", "rb"))
    int_to_token = pickle.load(open(p / "int_to_token.pkl", "rb"))
    return token_to_int, int_to_token
