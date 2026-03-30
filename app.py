import sys
import os
import threading
from pathlib import Path

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

sys.path.insert(0, str(Path(__file__).parent))
from src.markov import MarkovChain
from src.preprocessing import TextPipeline

model = None
pipeline = TextPipeline()


selected_files = []

def browse_files():
    global selected_files
    paths = filedialog.askopenfilenames(
        title="Select text files",
        filetypes=[("Text files", "*.txt *.html *.htm"), ("All files", "*.*")]
    )
    if paths:
        selected_files = list(paths)
        names = ", ".join(Path(p).name for p in selected_files)
        files_label_var.set(f"{len(selected_files)} file(s): {names}")
        status_var.set("files selected — press Train")

def do_train():
    global model
    order = int(order_var.get())

    if not selected_files:
        status_var.set("select files first")
        return

    status_var.set("training...")
    train_btn.config(state='disabled')

    def run():
        global model
        all_tokens, all_text = [], []
        for f in selected_files:
            text = pipeline.load_and_clean(str(f))
            all_text.append(text)
            all_tokens.extend(pipeline.tokenize(text))

        model = MarkovChain(order=order, smoothing="laplace")
        model.train(all_tokens, show_progress=False)
        model._corpus_text   = " ".join(all_text)
        model._corpus_tokens = all_tokens

        # build 5-gram set for novel ratio — trigrams are too common in large corpora
        model._training_5grams = set()
        for i in range(len(all_tokens) - 4):
            model._training_5grams.add(tuple(all_tokens[i:i+5]))

        s = model.get_stats()
        root.after(0, lambda: status_var.set(
            f"ready — {len(selected_files)} files, "
            f"{s['total_transitions']:,} tokens, "
            f"{s['unique_states']:,} states"
        ))
        root.after(0, lambda: train_btn.config(state='normal'))

    threading.Thread(target=run, daemon=True).start()


def novel_5gram_ratio(text, training_5grams):
    tokens = text.split()
    if len(tokens) < 5:
        return 0.0
    grams = [tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)]
    novel = sum(1 for g in grams if g not in training_5grams)
    return novel / len(grams)


def do_generate():
    if model is None:
        messagebox.showinfo("Not ready", "Train a model first")
        return

    seed_input = seed_var.get().strip() or None
    if seed_input and len(seed_input.split()) != model.order:
        messagebox.showinfo("Bad seed", f"Seed needs exactly {model.order} word(s)")
        return

    text = model.generate(
        length=int(length_var.get()),
        start_seed=seed_input,
        temperature=float(round(temp_var.get(), 1))
    )

    output_box.config(state='normal')
    output_box.delete('1.0', tk.END)
    output_box.insert(tk.END, text)
    output_box.config(state='disabled')

    try:
        ppl   = model.perplexity(text.split())
        grade = pipeline.flesch_kincaid_grade(text)
        novel = novel_5gram_ratio(text, model._training_5grams)
        metrics_var.set(
            f"perplexity: {ppl:.2f}   "
            f"novel 5-grams: {novel:.0%}   "
            f"FK grade: {grade:.1f}"
        )
    except Exception as e:
        metrics_var.set(f"metrics unavailable: {e}")


# ── UI ────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Markov Text Generator")
root.minsize(700, 400)

pad = dict(padx=10, pady=8)

# ── Train frame ───────────────────────────────────────────────
train_frame = ttk.LabelFrame(root, text="1 — Train", padding=10)
train_frame.grid(row=0, column=0, sticky='nsew', **pad)
train_frame.columnconfigure(1, weight=1)

ttk.Button(train_frame, text="Select Files...", command=browse_files).grid(
    row=0, column=0, columnspan=2, sticky='ew', pady=(0,4))

files_label_var = tk.StringVar(value="no files selected")
ttk.Label(train_frame, textvariable=files_label_var, foreground='gray',
          wraplength=300).grid(row=1, column=0, columnspan=2, sticky='w', pady=(0,4))

ttk.Label(train_frame, text="Order:").grid(row=2, column=0, sticky='w', pady=(8,0))
order_var = tk.StringVar(value="2")
order_frame = ttk.Frame(train_frame)
order_frame.grid(row=2, column=1, sticky='w', pady=(8,0))
for val, lbl in [("1","1 (bigram)"),("2","2 (trigram)"),("3","3")]:
    ttk.Radiobutton(order_frame, text=lbl, variable=order_var, value=val).pack(side='left', padx=4)

train_btn = ttk.Button(train_frame, text="Train", command=do_train)
train_btn.grid(row=3, column=0, columnspan=2, pady=(10,4), sticky='ew')

status_var = tk.StringVar(value="not trained")
ttk.Label(train_frame, textvariable=status_var, foreground='gray',
          wraplength=300).grid(row=4, column=0, columnspan=2, sticky='w')

# ── Generate frame ────────────────────────────────────────────
gen_frame = ttk.LabelFrame(root, text="2 — Generate", padding=10)
gen_frame.grid(row=0, column=1, sticky='nsew', **pad)
gen_frame.columnconfigure(1, weight=1)
gen_frame.rowconfigure(4, weight=1)

ttk.Label(gen_frame, text="Seed (blank = random):").grid(row=0, column=0, sticky='w')
seed_var = tk.StringVar()
ttk.Entry(gen_frame, textvariable=seed_var).grid(row=0, column=1, sticky='ew', padx=(6,0))

ttk.Label(gen_frame, text="Length:").grid(row=1, column=0, sticky='w', pady=(8,0))
length_var = tk.IntVar(value=50)
tk.Scale(gen_frame, from_=10, to=200, resolution=10, orient='horizontal',
         variable=length_var).grid(row=1, column=1, sticky='ew', pady=(8,0))

ttk.Label(gen_frame, text="Temperature:").grid(row=2, column=0, sticky='w')
temp_var = tk.DoubleVar(value=1.0)
tk.Scale(gen_frame, from_=0.1, to=2.0, resolution=0.1, orient='horizontal',
         variable=temp_var).grid(row=2, column=1, sticky='ew')

ttk.Button(gen_frame, text="Generate", command=do_generate).grid(
    row=3, column=0, columnspan=2, pady=(10,4), sticky='ew')

output_box = scrolledtext.ScrolledText(gen_frame, width=40, height=8,
                                        state='disabled', wrap='word')
output_box.grid(row=4, column=0, columnspan=2, sticky='nsew')

metrics_var = tk.StringVar(value="")
ttk.Label(gen_frame, textvariable=metrics_var, foreground='gray').grid(
    row=5, column=0, columnspan=2, sticky='w', pady=(4,0))

# make everything stretch on resize
root.columnconfigure(0, weight=1)
root.columnconfigure(1, weight=2)
root.rowconfigure(0, weight=1)

root.mainloop()