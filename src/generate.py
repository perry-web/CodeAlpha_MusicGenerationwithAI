import os
import pickle
import numpy as np
import argparse
from music21 import stream, note, chord, instrument
from tensorflow.keras.models import load_model

def generate_music(model_path, mapping_dir, output_file, length=300, temperature=1.0):
    # Load model
    model = load_model(model_path)

    # Load mappings
    mapping_path = os.path.join(mapping_dir, "mapping.pkl")
    with open(mapping_path, "rb") as f:
        mapping = pickle.load(f)

    int_to_note = {i: n for n, i in mapping.items()}

    # Determine expected sequence length from model if possible
    # model.input_shape is typically (None, seq_length) for Keras models
    try:
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        if input_shape is None:
            seq_length = 100
        else:
            # handle shapes like (None, seq_length) or (batch, seq_length)
            seq_length = int(input_shape[1]) if len(input_shape) > 1 else 100
    except Exception:
        seq_length = 100

    # Start seed sequence (random tokens) with length equal to model's expected input
    pattern = list(np.random.randint(0, len(mapping), size=seq_length))

    output_notes = []

    for _ in range(length):
        # Keep the last seq_length tokens as input
        input_seq = pattern[-seq_length:]
        prediction_input = np.expand_dims(input_seq, axis=0)

        # Predict next token probabilities
        prediction = model.predict(prediction_input, verbose=0)[0]
        prediction = np.log(prediction + 1e-9) / temperature
        exp_preds = np.exp(prediction)
        prediction = exp_preds / np.sum(exp_preds)

        index = np.random.choice(len(mapping), p=prediction)
        result = int_to_note[index]

        # Append generated note/chord
        if ('.' in result) or result.isdigit():
            notes_in_chord = result.split('.')
            notes_ = [note.Note(int(n)) for n in notes_in_chord]
            for n in notes_:
                n.storedInstrument = instrument.Piano()
            new_chord = chord.Chord(notes_)
            output_notes.append(new_chord)
        else:
            new_note = note.Note(result)
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)

        pattern.append(index)
        # keep sequence length manageable consistent with seq_length
        pattern = pattern[-seq_length:]

    # Ensure outputs directory exists and output is stored there
    outputs_dir = os.path.join(os.getcwd(), "outputs")
    if not os.path.isdir(outputs_dir):
        os.makedirs(outputs_dir, exist_ok=True)

    # If the provided output_file is just a filename or not under outputs/, place it in outputs/
    output_path = output_file
    # If user supplied a directory, respect it if it's already under outputs
    try:
        # normalize paths
        abs_out = os.path.abspath(output_file)
        abs_outputs = os.path.abspath(outputs_dir)
        if not abs_out.startswith(abs_outputs + os.sep):
            # use basename inside outputs
            output_path = os.path.join(outputs_dir, os.path.basename(output_file))
    except Exception:
        output_path = os.path.join(outputs_dir, os.path.basename(output_file))

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=output_path)
    print(f"✅ Music generated and saved as '{output_path}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate music using a trained AI model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained .keras model")
    parser.add_argument("--mapping_dir", type=str, required=True, help="Directory containing mapping.pkl")
    parser.add_argument("--output_file", type=str, default="generated_song.mid", help="Output MIDI filename")
    parser.add_argument("--length", type=int, default=300, help="Number of notes/tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Creativity control (higher = more random)")
    args = parser.parse_args()

    generate_music(
        model_path=args.model_path,
        mapping_dir=args.mapping_dir,
        output_file=args.output_file,
        length=args.length,
        temperature=args.temperature
    )
