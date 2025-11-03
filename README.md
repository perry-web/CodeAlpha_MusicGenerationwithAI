# AI Music Generation Project

## Overview
This project demonstrates how to generate music using deep learning. It uses a trained neural network model to compose new MIDI music sequences based on learned patterns from existing musical data. The application supports both command-line generation and an interactive graphical user interface (GUI) built with Tkinter.

## Features
- Generate new MIDI music using a trained neural network model  
- Mapping system to convert between musical notes and integer tokens  
- Save generated music as `.mid` files  
- Real-time GUI for interactive generation and playback  
- Adjustable song length and output name  
- Easy-to-extend architecture for retraining custom models  

## Project Structure
```

CodeAlpha_MusicGenerationwithAI_2/
│
├── models/
│   ├── music_model.keras          # Trained model weights
│   ├── mapping.json               # Mapping between notes and integer tokens
│
├── outputs/
│   ├── generated_song.mid         # Example generated music
│
├── src/
│   ├── **init**.py
│   ├── train.py                   # Script to train the model
│   ├── generate.py                # Script to generate music
│   ├── tokenizer.py               # Handles note-token mapping
│   ├── gui.py                     # Tkinter-based GUI app
│
├── requirements.txt
└── README.md

````

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/perry-web/CodeAlpha_MusicGenerationwithAI
cd CodeAlpha_MusicGenerationwithAI
````

### 2. Create and Activate a Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Model and Mapping Files

The trained model and mapping files are stored in the `models/` directory.

* **music_model.keras:** The trained Keras model used to generate new music.
* **mapping.json:** A JSON file containing the mapping between musical notes (e.g., "C4", "D4", "rest") and their corresponding integer tokens.

Example `mapping.json`:

```json
{
  "C4": 0,
  "D4": 1,
  "E4": 2,
  "F4": 3,
  "G4": 4,
  "A4": 5,
  "B4": 6,
  "rest": 7
}
```

This mapping file must match the one used during model training, as it ensures the generated sequences correctly represent musical notes.

## Usage

### 1. Generate Music from the Command Line

You can generate new music directly using the terminal.

```bash
python -m src.generate --model_path models/music_model.keras --mapping_dir models --output_file outputs/generated_song.mid --length 300
```

**Arguments:**

* `--model_path`: Path to the trained model file (`.keras`)
* `--mapping_dir`: Directory containing the mapping file (`mapping.json`)
* `--output_file`: Output path for the generated MIDI file
* `--length`: Number of notes or tokens to generate

**Example:**

```bash
python -m src.generate --model_path models/music_model.keras --mapping_dir models --output_file outputs/song1.mid --length 400
```

After completion, the generated song is saved as a `.mid` file in the `outputs/` directory.

## Graphical User Interface (GUI)

You can also run a real-time GUI app built with Tkinter to interactively generate and preview songs.

### Launch the GUI

```bash
python -m src.gui
```

### GUI Features

* Button to load the trained model
* Input field for song name and generation length
* Button to generate music in real time
* Live status updates (e.g., “Generating... Done!”)
* Playback of the generated MIDI directly from the app

## Usage Example and GUI Screenshots

### 1. Launch the App

When you run:

```bash
python -m src.gui
```

You’ll see the GUI window open like below:

![GUI Launch Screenshot](assets/gui_launch.png)

### 2. Configure and Generate

Enter the output file name and length (e.g., `generated_song2.mid`, `length = 300`)
Then click **Generate Music**.

![GUI Generate Screenshot](assets/gui_generate.png)

### 3. Listen to the Generated Song

Once the generation completes, the file will automatically be saved in the `outputs/` folder, and you can click **Play Song** to preview it.

![GUI Play Screenshot](assets/gui_play.png)


## Training a New Model

If you want to train your own model with a custom MIDI dataset, use the training script:

```bash
python -m src.train
```

The script will:

1. Load and tokenize MIDI files
2. Create a note-to-integer mapping file (`mapping.json`)
3. Train the neural network
4. Save the model to `models/music_model.keras`

Ensure your dataset is properly preprocessed before training.

## Dependencies

* Python 3.10+
* TensorFlow 2.14+
* Keras
* music21
* numpy
* pretty_midi
* mido
* Tkinter

To install all dependencies:

```bash
pip install -r requirements.txt
```

## Output

Generated music is saved as `.mid` files in the `outputs/` directory.
You can open and play them using any standard MIDI player such as:

* FL Studio
* MuseScore
* LMMS
* Ableton Live

## Example Workflow

1. Ensure you have the trained model and mapping file in `models/`
2. Run:

   ```bash
   python -m src.generate --model_path models/music_model.keras --mapping_dir models --output_file outputs/song.mid --length 300
   ```
3. Or use the GUI:

   ```bash
   python -m src.gui
   ```
4. Preview and enjoy your AI-generated song.

## Notes

* The `mapping.json` file must match the model used for training.
* The longer the sequence length, the more time generation will take.
* Ensure TensorFlow detects your CPU or GPU correctly for best performance.

## License

This project is for educational and research use. You may modify and redistribute it under the terms of your chosen open-source license.

