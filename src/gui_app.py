import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import threading
import pygame
from src.generate import generate_music

class MusicGeneratorApp:
    def __init__(self, master):
        self.master = master
        self.master.title("AI Music Generator")
        self.master.geometry("600x400")
        self.master.config(bg="#20232A")

        self.model_path = tk.StringVar()
        self.mapping_dir = tk.StringVar()
        self.output_file = tk.StringVar(value="outputs/generated_gui.mid")
        self.length = tk.IntVar(value=300)

        self.build_ui()

        pygame.mixer.init()

    def build_ui(self):
        tk.Label(self.master, text="🎶 AI Music Generator", fg="#61DAFB", bg="#20232A", font=("Segoe UI", 20, "bold")).pack(pady=10)

        # Model path selector
        self.add_entry("Model Path (.keras):", self.model_path, self.browse_model)
        self.add_entry("Mapping Directory:", self.mapping_dir, self.browse_dir)
        self.add_entry("Output MIDI File:", self.output_file, self.browse_output)

        tk.Label(self.master, text="Length (notes):", bg="#20232A", fg="white").pack(pady=(10, 0))
        tk.Entry(self.master, textvariable=self.length, width=10).pack()

        tk.Button(self.master, text="🎼 Generate Music", bg="#61DAFB", fg="black", font=("Segoe UI", 12, "bold"),
                  command=self.start_generation).pack(pady=15)

        tk.Button(self.master, text="▶ Play Music", bg="#98FB98", fg="black", font=("Segoe UI", 12, "bold"),
                  command=self.play_music).pack()

    def add_entry(self, label_text, var, browse_cmd):
        frame = tk.Frame(self.master, bg="#20232A")
        frame.pack(pady=5)
        tk.Label(frame, text=label_text, bg="#20232A", fg="white").pack(side=tk.LEFT, padx=5)
        tk.Entry(frame, textvariable=var, width=45).pack(side=tk.LEFT)
        tk.Button(frame, text="Browse", command=browse_cmd, bg="#444", fg="white").pack(side=tk.LEFT, padx=5)

    def browse_model(self):
        path = filedialog.askopenfilename(title="Select Model File", filetypes=[("Keras Model", "*.keras")])
        if path:
            self.model_path.set(path)

    def browse_dir(self):
        path = filedialog.askdirectory(title="Select Mapping Directory")
        if path:
            self.mapping_dir.set(path)

    def browse_output(self):
        path = filedialog.asksaveasfilename(title="Save Output MIDI", defaultextension=".mid", filetypes=[("MIDI", "*.mid")])
        if path:
            self.output_file.set(path)

    def start_generation(self):
        if not self.model_path.get() or not self.mapping_dir.get():
            messagebox.showerror("Error", "Please select model and mapping directory.")
            return

        threading.Thread(target=self.generate_music_thread).start()

    def generate_music_thread(self):
        try:
            generate_music(
                model_path=self.model_path.get(),
                mapping_dir=self.mapping_dir.get(),
                output_file=self.output_file.get(),
                length=self.length.get()
            )
            messagebox.showinfo("Success", f"✅ Music generated and saved to:\n{self.output_file.get()}")
        except Exception as e:
            messagebox.showerror("Error", f"❌ Failed to generate music:\n{e}")

    def play_music(self):
        if not Path(self.output_file.get()).exists():
            messagebox.showerror("Error", "Generated MIDI file not found.")
            return
        pygame.mixer.music.load(self.output_file.get())
        pygame.mixer.music.play()
        messagebox.showinfo("Playing", "🎵 Playing generated song...")

if __name__ == "__main__":
    root = tk.Tk()
    app = MusicGeneratorApp(root)
    root.mainloop()
