import sys
import os
import csv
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
session_log = []  # records every generation made in this session for CSV export


def novel_5gram_ratio(tokens, training_5grams):
    # accepts a token list (use pipeline.tokenize, not text.split())
    if len(tokens) < 5:
        return 0.0
    grams = [tuple(tokens[i:i+5]) for i in range(len(tokens) - 4)]
    novel = sum(1 for g in grams if g not in training_5grams)
    return novel / len(grams)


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
    smoothing = smoothing_var.get()

    if not selected_files:
        status_var.set("select files first")
        return

    status_var.set("training...")
    train_btn.config(state='disabled')
    stats_text.config(state='normal')
    stats_text.delete('1.0', tk.END)
    stats_text.config(state='disabled')

    def run():
        global model
        from concurrent.futures import ThreadPoolExecutor

        def process_file(f):
            text = pipeline.load_and_clean(str(f))
            return text, pipeline.tokenize(text)

        with ThreadPoolExecutor() as executor:
            results = list(executor.map(process_file, selected_files))

        all_text = [text for text, _ in results]
        all_tokens = [tok for _, tokens in results for tok in tokens]

        model = MarkovChain(order=order, smoothing=smoothing)

        if len(selected_files) == 1:
            train_tokens, test_tokens = pipeline.split_train_test(all_tokens, test_ratio=0.1)
            model.train(train_tokens, show_progress=False)
            model._perplexity = model.perplexity(test_tokens)
        else:
            model.train(all_tokens, show_progress=False)
            model._perplexity = None

        model._corpus_text   = " ".join(all_text)
        model._corpus_tokens = all_tokens

        model._training_5grams = {
            tuple(all_tokens[i:i+5]) for i in range(len(all_tokens) - 4)
        }

        s = model.get_stats()
        stats_lines = [
            f"order:                {s['order']}",
            f"smoothing:            {s['smoothing']}",
            f"unique states:        {s['unique_states']:,}",
            f"vocab size:           {s['vocab_size']:,}",
            f"avg successors/state: {s['avg_successors_per_state']}",
            f"total transitions:    {s['total_transitions']:,}",
        ]
        if model._perplexity is not None:
            stats_lines.append(f"perplexity:  {model._perplexity:.2f}")

        def update_ui():
            status_var.set(
                f"ready — {len(selected_files)} file(s), "
                f"{s['total_transitions']:,} tokens, "
                f"{s['unique_states']:,} states"
            )
            train_btn.config(state='normal')
            stats_text.config(state='normal')
            stats_text.delete('1.0', tk.END)
            stats_text.insert(tk.END, "\n".join(stats_lines))
            stats_text.config(state='disabled')

        root.after(0, update_ui)

    threading.Thread(target=run, daemon=True).start()


def do_load_model():
    global model
    path = filedialog.askopenfilename(
        title="Load model",
        filetypes=[("JSON model", "*.json"), ("All files", "*.*")]
    )
    if not path:
        return
    try:
        model = MarkovChain.load_model(path)
        s = model.get_stats()
        status_var.set(f"loaded: {Path(path).name} — {s['unique_states']:,} states")
        stats_text.config(state='normal')
        stats_text.delete('1.0', tk.END)
        stats_text.insert(tk.END, "\n".join(f"{k}: {v}" for k, v in s.items()))
        stats_text.config(state='disabled')
    except Exception as e:
        messagebox.showerror("Load error", str(e))


def do_save_model():
    if model is None:
        messagebox.showinfo("Not ready", "Train or load a model first")
        return
    path = filedialog.asksaveasfilename(
        title="Save model",
        defaultextension=".json",
        filetypes=[("JSON model", "*.json")]
    )
    if path:
        try:
            model.save_model(path)
            messagebox.showinfo("Saved", f"Model saved to {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))


def do_generate():
    if model is None:
        messagebox.showinfo("Not ready", "Train a model first")
        return

    seed_input = seed_var.get().strip() or None
    if seed_input and len(seed_input.split()) != model.order:
        messagebox.showinfo("Bad seed", f"Seed needs exactly {model.order} word(s)")
        return

    text, gen_tokens = model.generate(
        length=int(length_var.get()),
        start_seed=seed_input,
        temperature=float(round(temp_var.get(), 1))
    )

    output_box.config(state='normal')
    output_box.delete('1.0', tk.END)
    output_box.insert(tk.END, text)
    output_box.config(state='disabled')

    try:
        grade = pipeline.flesch_kincaid_grade(text)
        novel = novel_5gram_ratio(gen_tokens, model._training_5grams) if hasattr(model, '_training_5grams') else 0.0
        gc    = model.grammar_check(text)

        if getattr(model, '_perplexity', None) is not None:
            gen_ppl = model.perplexity(gen_tokens)
            ppl_str = f"model ppl: {model._perplexity:.2f}   gen ppl: {gen_ppl:.2f}   "
        else:
            gen_ppl = model.perplexity(gen_tokens) if len(gen_tokens) > model.order else None
            ppl_str = ""

        metrics_var.set(
            f"{ppl_str}"
            f"novel 5-grams: {novel:.0%}   "
            f"FK grade: {grade:.1f}   "
            f"capitalised: {gc['starts_capitalised']}   "
            f"ends punct: {gc['ends_with_punctuation']}"
        )

        # record this generation in the session log for CSV export
        session_log.append({
            "generation_index": len(session_log) + 1,
            "model_order": model.order,
            "smoothing": model.smoothing,
            "temperature": float(round(temp_var.get(), 1)),
            "length_requested": int(length_var.get()),
            "seed": seed_input or "(random)",
            "held_out_perplexity": round(model._perplexity, 2) if getattr(model, '_perplexity', None) is not None else "n/a",
            "generated_perplexity": round(gen_ppl, 2) if gen_ppl is not None else "n/a",
            "novel_5gram_ratio": round(novel, 4),
            "fk_grade": round(grade, 2),
            "corpus_fk_grade": round(pipeline.flesch_kincaid_grade(model._corpus_text), 2) if hasattr(model, '_corpus_text') else "n/a",
            "starts_capitalised": gc["starts_capitalised"],
            "ends_with_punctuation": gc["ends_with_punctuation"],
            "has_repeated_tokens": gc["has_repeated_tokens"],
            "token_count": gc["token_count"],
            "generated_text": text,
        })
        log_count_var.set(f"session log: {len(session_log)} generation(s)")
    except Exception as e:
        metrics_var.set(f"metrics unavailable: {e}")


def do_save_output():
    text = output_box.get('1.0', tk.END).strip()
    if not text:
        messagebox.showinfo("Nothing to save", "Generate some text first")
        return
    path = filedialog.asksaveasfilename(
        title="Save output",
        defaultextension=".txt",
        filetypes=[("Text file", "*.txt")]
    )
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        messagebox.showinfo("Saved", f"Output saved to {Path(path).name}")


def do_export_eval():
    if not session_log:
        messagebox.showinfo("Nothing to export",
            "Generate some text first — the session log is empty.")
        return

    path = filedialog.asksaveasfilename(
        title="Export session log",
        defaultextension=".csv",
        filetypes=[("CSV", "*.csv")]
    )
    if not path:
        return

    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=session_log[0].keys())
            writer.writeheader()
            writer.writerows(session_log)
        status_var.set(f"exported {len(session_log)} generation(s) to {Path(path).name}")
    except Exception as e:
        messagebox.showerror("Export error", str(e))


def do_clear_log():
    if not session_log:
        return
    if messagebox.askyesno("Clear log",
            f"Clear all {len(session_log)} logged generation(s)?"):
        session_log.clear()
        log_count_var.set("session log: 0 generation(s)")
        status_var.set("session log cleared")


# UI
root = tk.Tk()
root.title("Markov Text Generator")
root.minsize(820, 560)
pad = dict(padx=10, pady=8)

train_frame = ttk.LabelFrame(root, text="1 — Train", padding=10)
train_frame.grid(row=0, column=0, sticky='nsew', **pad)
train_frame.columnconfigure(1, weight=1)

ttk.Button(train_frame, text="Select Files...", command=browse_files).grid(
    row=0, column=0, columnspan=2, sticky='ew', pady=(0, 4))

files_label_var = tk.StringVar(value="no files selected")
ttk.Label(train_frame, textvariable=files_label_var, foreground='gray',
          wraplength=300).grid(row=1, column=0, columnspan=2, sticky='w', pady=(0, 4))

ttk.Label(train_frame, text="Order:").grid(row=2, column=0, sticky='w', pady=(8, 0))
order_var = tk.StringVar(value="2")
order_frame = ttk.Frame(train_frame)
order_frame.grid(row=2, column=1, sticky='w', pady=(8, 0))
for val, lbl in [("1", "1 (bigram)"), ("2", "2 (trigram)"), ("3", "3")]:
    ttk.Radiobutton(order_frame, text=lbl, variable=order_var, value=val).pack(side='left', padx=4)

ttk.Label(train_frame, text="Smoothing:").grid(row=3, column=0, sticky='w', pady=(6, 0))
smoothing_var = tk.StringVar(value="laplace")
smoothing_frame = ttk.Frame(train_frame)
smoothing_frame.grid(row=3, column=1, sticky='w', pady=(6, 0))
for val, lbl in [("laplace", "Laplace"), ("none", "None (raw counts)")]:
    ttk.Radiobutton(smoothing_frame, text=lbl, variable=smoothing_var, value=val).pack(side='left', padx=4)

train_btn = ttk.Button(train_frame, text="Train", command=do_train)
train_btn.grid(row=4, column=0, columnspan=2, pady=(10, 4), sticky='ew')

model_btns = ttk.Frame(train_frame)
model_btns.grid(row=5, column=0, columnspan=2, sticky='ew', pady=(2, 4))
model_btns.columnconfigure(0, weight=1)
model_btns.columnconfigure(1, weight=1)
ttk.Button(model_btns, text="Save Model...", command=do_save_model).grid(
    row=0, column=0, sticky='ew', padx=(0, 3))
ttk.Button(model_btns, text="Load Model...", command=do_load_model).grid(
    row=0, column=1, sticky='ew')

status_var = tk.StringVar(value="not trained")
ttk.Label(train_frame, textvariable=status_var, foreground='gray',
          wraplength=300).grid(row=6, column=0, columnspan=2, sticky='w')

stats_frame = ttk.LabelFrame(train_frame, text="Model Stats", padding=6)
stats_frame.grid(row=7, column=0, columnspan=2, sticky='ew', pady=(8, 0))
stats_text = tk.Text(stats_frame, height=6, state='disabled',
                     font=('Courier', 9), wrap='none', background='#f5f5f5')
stats_text.pack(fill='x')

gen_frame = ttk.LabelFrame(root, text="2 — Generate", padding=10)
gen_frame.grid(row=0, column=1, sticky='nsew', **pad)
gen_frame.columnconfigure(1, weight=1)
gen_frame.rowconfigure(5, weight=1)

ttk.Label(gen_frame, text="Seed (blank = random):").grid(row=0, column=0, sticky='w')
seed_var = tk.StringVar()
ttk.Entry(gen_frame, textvariable=seed_var).grid(row=0, column=1, sticky='ew', padx=(6, 0))

ttk.Label(gen_frame, text="Length:").grid(row=1, column=0, sticky='w', pady=(8, 0))
length_var = tk.IntVar(value=50)
tk.Scale(gen_frame, from_=10, to=200, resolution=10, orient='horizontal',
         variable=length_var).grid(row=1, column=1, sticky='ew', pady=(8, 0))

ttk.Label(gen_frame, text="Temperature:").grid(row=2, column=0, sticky='w')
temp_var = tk.DoubleVar(value=1.0)
tk.Scale(gen_frame, from_=0.1, to=2.0, resolution=0.1, orient='horizontal',
         variable=temp_var).grid(row=2, column=1, sticky='ew')

ttk.Button(gen_frame, text="Generate", command=do_generate).grid(
    row=3, column=0, columnspan=2, pady=(10, 4), sticky='ew')

output_box = scrolledtext.ScrolledText(gen_frame, width=40, height=8,
                                        state='disabled', wrap='word')
output_box.grid(row=5, column=0, columnspan=2, sticky='nsew')

metrics_var = tk.StringVar(value="")
ttk.Label(gen_frame, textvariable=metrics_var, foreground='gray',
          wraplength=420).grid(row=6, column=0, columnspan=2, sticky='w', pady=(4, 0))

log_count_var = tk.StringVar(value="session log: 0 generation(s)")
ttk.Label(gen_frame, textvariable=log_count_var, foreground='gray').grid(
    row=7, column=0, columnspan=2, sticky='w', pady=(2, 0))

act_frame = ttk.Frame(gen_frame)
act_frame.grid(row=8, column=0, columnspan=2, sticky='ew', pady=(6, 0))
act_frame.columnconfigure(0, weight=1)
act_frame.columnconfigure(1, weight=1)
act_frame.columnconfigure(2, weight=1)
ttk.Button(act_frame, text="Save Output...", command=do_save_output).grid(
    row=0, column=0, sticky='ew', padx=(0, 3))
ttk.Button(act_frame, text="Export Session Log...", command=do_export_eval).grid(
    row=0, column=1, sticky='ew', padx=(0, 3))
ttk.Button(act_frame, text="Clear Log", command=do_clear_log).grid(
    row=0, column=2, sticky='ew')

root.columnconfigure(0, weight=1)
root.columnconfigure(1, weight=2)
root.rowconfigure(0, weight=1)

root.mainloop()