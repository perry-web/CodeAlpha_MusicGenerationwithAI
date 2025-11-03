# src/train.py
import argparse
from pathlib import Path
import numpy as np
from src.tokenizer import load_mappings
from src.model_lstm import build_lstm
from src.model_transformer import build_transformer

def main(args):
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    X = np.load(Path(args.model_dir) / "X.npy")
    y = np.load(Path(args.model_dir) / "y.npy")
    token_to_int, int_to_token = load_mappings(args.model_dir)
    vocab_size = len(token_to_int)
    print(f"Vocab size: {vocab_size}, sequences: {len(X)}")

    if args.model == "lstm":
        model = build_lstm(vocab_size, args.seq_length, embedding_dim=args.embedding_dim,
                           lstm_units=args.lstm_units, dropout=args.dropout)
    else:
        model = build_transformer(vocab_size, args.seq_length, d_model=args.d_model, num_heads=args.num_heads,
                                  ff_dim=args.ff_dim, num_layers=args.num_layers, dropout=args.dropout)

    model.fit(X, y, epochs=args.epochs, batch_size=args.batch_size)
    # Save model and mappings already in model_dir
    model.save(Path(args.model_dir) / "music_model.keras")
    print("Saved model to", args.model_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--seq_length", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    # lstm params
    parser.add_argument("--embedding_dim", type=int, default=256)
    parser.add_argument("--lstm_units", type=int, default=512)
    # transformer params
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()
    main(args)
