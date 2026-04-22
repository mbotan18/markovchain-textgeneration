import sys
import os
import csv
import json
import math
import threading
from collections import defaultdict
from pathlib import Path

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

# only import numpy/scipy when needed so the GUI still works without them
try:
    import numpy as np
    from scipy import stats as sp
    STATS_AVAILABLE = True
    STATS_ERR = None
except ImportError as e:
    STATS_AVAILABLE = False
    STATS_ERR = str(e)

sys.path.insert(0, str(Path(__file__).parent))
from src.markov import MarkovChain
from src.preprocessing import TextPipeline


# globals for the GUI
model = None
pipeline = TextPipeline()
selected_files = []
session_log = []  # keeps every generation made so we can export to CSV

# folder to cache tokenized files (so we don't re-tokenize every time)
CACHE_DIR = Path(__file__).parent / "data" / "processed"


def novel_5gram_ratio(tokens, training_5grams):
    # fraction of 5-grams in output that weren't in training
    if len(tokens) < 5:
        return 0.0
    grams = []
    for i in range(len(tokens) - 4):
        grams.append(tuple(tokens[i:i + 5]))
    novel = 0
    for g in grams:
        if g not in training_5grams:
            novel += 1
    return novel / len(grams)


def cache_path_for(src_path):
    # build a filename for the cache of a given source file
    src = Path(src_path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / (src.stem + "__" + str(src.stat().st_size) + ".json")


def load_or_tokenize(src_path):
    # check cache first; if stale or missing, tokenize and save to cache
    cache = cache_path_for(src_path)
    src = Path(src_path)

    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        try:
            with open(cache, "r", encoding="utf-8") as f:
                tokens = json.load(f)
            text = pipeline.load_and_clean(str(src))
            return text, tokens
        except Exception:
            pass  # cache broken, just re-tokenize

    text = pipeline.load_and_clean(str(src))
    tokens = pipeline.tokenize(text)

    # save to cache (ignore errors, it's not critical)
    try:
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(tokens, f)
    except Exception:
        pass

    return text, tokens


def browse_files():
    global selected_files
    paths = filedialog.askopenfilenames(
        title="Select text files",
        filetypes=[("Text files", "*.txt *.html *.htm"), ("All files", "*.*")]
    )
    if paths:
        selected_files = list(paths)
        names = ", ".join(Path(p).name for p in selected_files)
        files_label_var.set(str(len(selected_files)) + " file(s): " + names)
        status_var.set("files selected - press Train")


def do_train():
    global model
    order = int(order_var.get())
    smoothing = smoothing_var.get()

    if not selected_files:
        status_var.set("select files first")
        return

    status_var.set("training...")
    train_btn.config(state="disabled")
    stats_text.config(state="normal")
    stats_text.delete("1.0", tk.END)
    stats_text.config(state="disabled")

    # run training in a thread so the UI doesn't freeze
    def run():
        global model
        from concurrent.futures import ThreadPoolExecutor

        # tokenize all files in parallel
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(load_or_tokenize, [str(f) for f in selected_files]))

        all_text = [t for t, _ in results]
        all_tokens = []
        for _, tokens in results:
            all_tokens.extend(tokens)

        model = MarkovChain(order=order, smoothing=smoothing)

        # if only one file, do a train/test split for held-out perplexity
        if len(selected_files) == 1:
            train_tokens, test_tokens = pipeline.split_train_test(all_tokens, test_ratio=0.1)
            model.train(train_tokens, show_progress=False)
            model._perplexity = model.perplexity(test_tokens)
        else:
            model.train(all_tokens, show_progress=False)
            model._perplexity = None

        # save some stuff on the model for later use
        model._corpus_text = " ".join(all_text)
        model._corpus_tokens = all_tokens
        model._training_5grams = set()
        for i in range(len(all_tokens) - 4):
            model._training_5grams.add(tuple(all_tokens[i:i + 5]))

        s = model.get_stats()
        stats_lines = [
            "order:                " + str(s["order"]),
            "smoothing:            " + str(s["smoothing"]),
            "unique states:        " + str(s["unique_states"]),
            "vocab size:           " + str(s["vocab_size"]),
            "avg successors/state: " + str(s["avg_successors_per_state"]),
            "total transitions:    " + str(s["total_transitions"]),
        ]
        if model._perplexity is not None:
            stats_lines.append("perplexity (held-out): {:.2f}".format(model._perplexity))

        # back on the main thread, update the UI
        def update_ui():
            status_var.set(
                "ready - " + str(len(selected_files)) + " file(s), " +
                str(s["total_transitions"]) + " tokens, " +
                str(s["unique_states"]) + " states"
            )
            train_btn.config(state="normal")
            stats_text.config(state="normal")
            stats_text.delete("1.0", tk.END)
            stats_text.insert(tk.END, "\n".join(stats_lines))
            stats_text.config(state="disabled")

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
        status_var.set("loaded: " + Path(path).name + " - " + str(s["unique_states"]) + " states")
        stats_text.config(state="normal")
        stats_text.delete("1.0", tk.END)
        for k, v in s.items():
            stats_text.insert(tk.END, str(k) + ": " + str(v) + "\n")
        stats_text.config(state="disabled")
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
            messagebox.showinfo("Saved", "Model saved to " + Path(path).name)
        except Exception as e:
            messagebox.showerror("Save error", str(e))


def do_generate():
    if model is None:
        messagebox.showinfo("Not ready", "Train a model first")
        return

    seed_input = seed_var.get().strip() or None
    if seed_input and len(seed_input.split()) != model.order:
        messagebox.showinfo("Bad seed", "Seed needs exactly " + str(model.order) + " word(s)")
        return

    text, gen_tokens = model.generate(
        length=int(length_var.get()),
        start_seed=seed_input,
        temperature=float(round(temp_var.get(), 1))
    )

    output_box.config(state="normal")
    output_box.delete("1.0", tk.END)
    output_box.insert(tk.END, text)
    output_box.config(state="disabled")

    # compute and show metrics for this generation
    try:
        grade = pipeline.flesch_kincaid_grade(text)

        if hasattr(model, "_training_5grams"):
            novel = novel_5gram_ratio(gen_tokens, model._training_5grams)
        else:
            novel = 0.0

        gc = model.grammar_check(text)

        # show perplexity if we have a held-out one
        if getattr(model, "_perplexity", None) is not None:
            gen_ppl = model.perplexity(gen_tokens)
            ppl_str = "model ppl: {:.2f}   gen ppl: {:.2f}   ".format(model._perplexity, gen_ppl)
        else:
            if len(gen_tokens) > model.order:
                gen_ppl = model.perplexity(gen_tokens)
            else:
                gen_ppl = None
            ppl_str = ""

        metrics_var.set(
            ppl_str +
            "novel 5-grams: {:.0%}   ".format(novel) +
            "FK grade: {:.1f}   ".format(grade) +
            "capitalised: " + str(gc["starts_capitalised"]) + "   " +
            "ends punct: " + str(gc["ends_with_punctuation"])
        )

        # add to session log
        corpus_grade = "n/a"
        if hasattr(model, "_corpus_text"):
            corpus_grade = round(pipeline.flesch_kincaid_grade(model._corpus_text), 2)

        held_out = "n/a"
        if getattr(model, "_perplexity", None) is not None:
            held_out = round(model._perplexity, 2)

        gen_ppl_val = "n/a"
        if gen_ppl is not None:
            gen_ppl_val = round(gen_ppl, 2)

        session_log.append({
            "generation_index": len(session_log) + 1,
            "model_order": model.order,
            "smoothing": model.smoothing,
            "temperature": float(round(temp_var.get(), 1)),
            "length_requested": int(length_var.get()),
            "seed": seed_input or "(random)",
            "held_out_perplexity": held_out,
            "generated_perplexity": gen_ppl_val,
            "novel_5gram_ratio": round(novel, 4),
            "fk_grade": round(grade, 2),
            "corpus_fk_grade": corpus_grade,
            "starts_capitalised": gc["starts_capitalised"],
            "ends_with_punctuation": gc["ends_with_punctuation"],
            "has_repeated_tokens": gc["has_repeated_tokens"],
            "token_count": gc["token_count"],
            "generated_text": text,
        })
        log_count_var.set("session log: " + str(len(session_log)) + " generation(s)")
    except Exception as e:
        metrics_var.set("metrics unavailable: " + str(e))


def do_save_output():
    text = output_box.get("1.0", tk.END).strip()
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
        messagebox.showinfo("Saved", "Output saved to " + Path(path).name)


def do_export_eval():
    if not session_log:
        messagebox.showinfo("Nothing to export", "Generate some text first - the log is empty.")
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
        status_var.set("exported " + str(len(session_log)) + " generation(s) to " + Path(path).name)
    except Exception as e:
        messagebox.showerror("Export error", str(e))


def do_clear_log():
    if not session_log:
        return
    ok = messagebox.askyesno("Clear log", "Clear all " + str(len(session_log)) + " generation(s)?")
    if ok:
        session_log.clear()
        log_count_var.set("session log: 0 generation(s)")
        status_var.set("session log cleared")


def do_inspect():
    # opens a dialog to inspect the successors of a state
    if model is None:
        messagebox.showinfo("Not ready", "Train or load a model first")
        return

    dlg = tk.Toplevel(root)
    dlg.title("Inspect state")
    dlg.geometry("520x420")

    if model.order != 1:
        tok_label = "tokens"
    else:
        tok_label = "token"
    prompt = ttk.Label(dlg, text="Enter a state (exactly " + str(model.order) + " " + tok_label + "):")
    prompt.pack(anchor="w", padx=10, pady=(10, 4))

    state_var = tk.StringVar()
    entry = ttk.Entry(dlg, textvariable=state_var)
    entry.pack(fill="x", padx=10)
    entry.focus_set()

    result_box = scrolledtext.ScrolledText(dlg, height=16, state="disabled",
                                           font=("Courier", 10), wrap="none")
    result_box.pack(fill="both", expand=True, padx=10, pady=10)

    def populate():
        raw = state_var.get().strip()
        if not raw:
            return
        words = raw.split()
        if len(words) != model.order:
            messagebox.showinfo("Wrong length",
                                "State needs " + str(model.order) + " word(s), got " + str(len(words)))
            return
        state = tuple(words)
        counts = model.frequencies.get(state, {})
        if not counts:
            text = "state " + str(state) + " not found\n"
        else:
            probs = model._get_probs(state)
            total = sum(counts.values())
            lines = ["state: " + str(state) + "  (seen " + str(total) + " times)", "",
                     "word".ljust(20) + " count".rjust(6) + "   probability",
                     "-" * 48]
            top = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:20]
            for word, p in top:
                c = counts.get(word, 0)
                lines.append(word.ljust(20) + " " + str(c).rjust(6) +
                             "  " + "{:>8.4f}".format(p) + " ({:>5.2f}%)".format(p * 100))
            text = "\n".join(lines) + "\n"
        result_box.config(state="normal")
        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, text)
        result_box.config(state="disabled")

    ttk.Button(dlg, text="Inspect", command=populate).pack(pady=(0, 8))
    entry.bind("<Return>", lambda e: populate())


# ----- Statistical analysis (Analyse Stats button) -----

def ci95(values):
    # 95% confidence interval half-width using t distribution
    if len(values) < 2:
        return 0.0
    return sp.sem(values) * sp.t.ppf(0.975, len(values) - 1)


def cliffs_delta(x, y):
    # effect size from Mann-Whitney U
    U, _ = sp.mannwhitneyu(x, y, alternative="greater")
    return 2 * U / (len(x) * len(y)) - 1


def interpret_delta(d):
    a = abs(d)
    if a < 0.147:
        return "negligible"
    if a < 0.33:
        return "small"
    if a < 0.474:
        return "medium"
    return "large"


def load_stats_csv(path, metric):
    # group values in the metric column by condition
    data = defaultdict(list)
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
    except Exception as e:
        return None, "Could not read " + Path(path).name + ": " + str(e)

    if metric not in fieldnames:
        # help the user by listing numeric-looking columns
        numeric_cols = []
        for n in fieldnames:
            if any(k in n.lower() for k in ("perplexity", "ratio", "grade", "count")):
                numeric_cols.append(n)
        msg = ("Column '" + metric + "' not found in " + Path(path).name + ".\n\n" +
               "Available numeric columns: " + (", ".join(numeric_cols) if numeric_cols else "(none)"))
        return None, msg

    # figure out the condition label
    if "condition" in fieldnames:
        def label(r):
            return r["condition"]
    elif "temperature" in fieldnames and "model_order" in fieldnames:
        temps = {r.get("temperature", "") for r in rows}
        orders = {r.get("model_order", "") for r in rows}
        if len(temps) > 1 and len(orders) > 1:
            def label(r):
                return "order=" + r["model_order"] + ",T=" + r["temperature"]
        elif len(temps) > 1:
            def label(r):
                return "T=" + r["temperature"]
        elif len(orders) > 1:
            def label(r):
                return "order=" + r["model_order"]
        else:
            t = next(iter(temps))
            o = next(iter(orders))
            def label(r):
                return "order=" + o + ",T=" + t
    else:
        def label(r):
            return "all"

    for row in rows:
        raw = row.get(metric, "")
        if raw in ("", "n/a", None):
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if not (math.isnan(v) or math.isinf(v)):
            data[label(row)].append(v)

    return dict(data), None


def combine_csvs_to_dict(paths, metric):
    # merge multiple CSVs into one dict, using filename as condition label
    combined = defaultdict(list)
    errors = []
    for path in paths:
        data, err = load_stats_csv(path, metric)
        if err:
            errors.append(err)
            continue
        for cond, vals in data.items():
            if len(data) == 1:
                # single-condition file, label with filename
                combined[Path(path).stem].extend(vals)
            else:
                combined[cond].extend(vals)
    return dict(combined), errors


def format_results(data, metric, target=None):
    # build a string report of the stats analysis
    lines = []
    lines.append("Metric: " + metric)
    if target is not None:
        lines.append("Target (corpus value): " + str(target))
    lines.append("=" * 78)

    if not data:
        lines.append("\nNo numeric values found.")
        return "\n".join(lines)

    # per-condition summary (mean, SD, 95% CI)
    lines.append("")
    lines.append("condition".ljust(30) + " " + "n".rjust(4) + " " +
                 "mean".rjust(10) + " " + "SD".rjust(8) + " " + "95% CI".rjust(22))
    lines.append("-" * 78)
    for cond, vals in data.items():
        arr = np.asarray(vals)
        m = arr.mean()
        sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
        h = ci95(arr)
        lines.append(cond.ljust(30) + " " + str(len(arr)).rjust(4) + " " +
                     "{:>10.3f}".format(m) + " " + "{:>8.3f}".format(sd) +
                     "  [{:>8.3f}, {:>8.3f}]".format(m - h, m + h))

    # one-sample t-test (only if target supplied)
    if target is not None:
        lines.append("")
        lines.append("One-sample t-tests against target = " + str(target) + ":")
        lines.append("condition".ljust(30) + "  " + "t".rjust(8) + "  " +
                     "df".rjust(4) + "  " + "p".rjust(10) + "  " + "result".ljust(20))
        lines.append("-" * 78)
        for cond, vals in data.items():
            arr = np.asarray(vals)
            if len(arr) < 2:
                continue
            t_stat, p = sp.ttest_1samp(arr, target)
            if p >= 1e-4:
                p_str = "{:.4f}".format(p)
            else:
                p_str = "< 0.0001"
            if p < 0.05:
                verdict = "significantly different"
            else:
                verdict = "not significantly different"
            lines.append(cond.ljust(30) + "  " + "{:>+8.3f}".format(t_stat) + "  " +
                         str(len(arr) - 1).rjust(4) + "  " + p_str.rjust(10) + "  " +
                         verdict.ljust(20))
        lines.append("(H0: generated mean equals target. p < 0.05 = significant difference.)")

    # Kruskal-Wallis + pairwise Mann-Whitney (when there's 2+ conditions)
    if len(data) >= 2:
        conditions = list(data.keys())
        groups = [data[c] for c in conditions]
        H, p = sp.kruskal(*groups)
        p_str = "{:.4f}".format(p) if p >= 1e-4 else "< 0.0001"
        lines.append("")
        lines.append("Kruskal-Wallis:  H(" + str(len(groups) - 1) + ") = {:.2f}".format(H) +
                     ",  p = " + p_str)

        n_pairs = len(conditions) * (len(conditions) - 1) // 2
        lines.append("")
        lines.append("Pairwise Mann-Whitney U (Bonferroni-corrected, " + str(n_pairs) + " comparisons):")
        lines.append("A".ljust(20) + " vs " + "B".ljust(20) + "  " +
                     "p_adj".rjust(10) + "  " + "sig".ljust(4) + "  " +
                     "delta".rjust(7) + "  " + "effect".ljust(12))
        lines.append("-" * 78)
        for i in range(len(conditions)):
            for j in range(i + 1, len(conditions)):
                c1 = conditions[i]
                c2 = conditions[j]
                _, p_raw = sp.mannwhitneyu(data[c1], data[c2], alternative="two-sided")
                p_adj = min(p_raw * n_pairs, 1.0)
                d = cliffs_delta(data[c1], data[c2])
                if p_adj < 0.001:
                    sig = "***"
                elif p_adj < 0.01:
                    sig = "**"
                elif p_adj < 0.05:
                    sig = "*"
                else:
                    sig = "ns"
                if p_adj >= 1e-4:
                    p_str = "{:.4f}".format(p_adj)
                else:
                    p_str = "< 0.0001"
                lines.append(c1.ljust(20) + " vs " + c2.ljust(20) + "  " +
                             p_str.rjust(10) + "  " + sig.ljust(4) + "  " +
                             "{:>+7.3f}".format(d) + "  " + interpret_delta(d).ljust(12))

    return "\n".join(lines)


def do_stats():
    # open the "Analyse Stats" dialog
    if not STATS_AVAILABLE:
        messagebox.showerror(
            "Statistics unavailable",
            "numpy and scipy are required.\n\n" +
            "Install them with:\n    pip install numpy scipy\n\n" +
            "Error: " + str(STATS_ERR)
        )
        return

    dlg = tk.Toplevel(root)
    dlg.title("Analyse Stats")
    dlg.geometry("900x650")
    dlg.columnconfigure(0, weight=1)
    dlg.rowconfigure(3, weight=1)

    # file selection area
    files_frame = ttk.LabelFrame(dlg, text="CSV files", padding=8)
    files_frame.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
    files_frame.columnconfigure(0, weight=1)

    files_list = tk.Listbox(files_frame, height=4, selectmode="extended")
    files_list.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
    files_btns = ttk.Frame(files_frame)
    files_btns.grid(row=0, column=1, sticky="ns")

    def add_files():
        paths = filedialog.askopenfilenames(
            title="Select CSV(s) to analyse",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
        )
        for p in paths:
            if p not in files_list.get(0, tk.END):
                files_list.insert(tk.END, p)

    def remove_selected():
        for idx in reversed(files_list.curselection()):
            files_list.delete(idx)

    def clear_all():
        files_list.delete(0, tk.END)

    ttk.Button(files_btns, text="Add...", command=add_files).pack(fill="x", pady=(0, 2))
    ttk.Button(files_btns, text="Remove", command=remove_selected).pack(fill="x", pady=(0, 2))
    ttk.Button(files_btns, text="Clear", command=clear_all).pack(fill="x")

    # metric + target selection
    cfg_frame = ttk.LabelFrame(dlg, text="What to analyse", padding=8)
    cfg_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
    cfg_frame.columnconfigure(1, weight=1)
    cfg_frame.columnconfigure(3, weight=1)

    ttk.Label(cfg_frame, text="Metric:").grid(row=0, column=0, sticky="w")
    metric_var = tk.StringVar(value="generated_perplexity")
    metric_menu = ttk.Combobox(
        cfg_frame, textvariable=metric_var,
        values=["generated_perplexity", "held_out_perplexity", "novel_5gram_ratio",
                "fk_grade", "token_count"],
        state="readonly"
    )
    metric_menu.grid(row=0, column=1, sticky="ew", padx=(4, 12))

    ttk.Label(cfg_frame, text="Target (optional):").grid(row=0, column=2, sticky="w")
    target_var = tk.StringVar(value="")
    target_entry = ttk.Entry(cfg_frame, textvariable=target_var, width=10)
    target_entry.grid(row=0, column=3, sticky="w", padx=(4, 0))

    hint = ttk.Label(
        cfg_frame,
        text="Leave target blank for a standard comparison. Enter the corpus FK grade "
             "(e.g. 5.10 for Dorian Gray) to test whether generated output matches it.",
        foreground="gray", wraplength=820
    )
    hint.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))

    # buttons
    run_btn_frame = ttk.Frame(dlg)
    run_btn_frame.grid(row=2, column=0, sticky="ew", padx=8)
    run_btn_frame.columnconfigure(0, weight=1)
    run_btn_frame.columnconfigure(1, weight=1)

    # results display
    result_box = scrolledtext.ScrolledText(dlg, state="disabled", font=("Courier", 9), wrap="none")
    result_box.grid(row=3, column=0, sticky="nsew", padx=8, pady=(4, 4))

    def set_result(text):
        result_box.config(state="normal")
        result_box.delete("1.0", tk.END)
        result_box.insert(tk.END, text)
        result_box.config(state="disabled")

    def run_analysis():
        paths = list(files_list.get(0, tk.END))
        if not paths:
            messagebox.showinfo("No files", "Add one or more CSV files first.")
            return

        metric = metric_var.get()
        target_str = target_var.get().strip()
        target = None
        if target_str:
            try:
                target = float(target_str)
            except ValueError:
                messagebox.showerror("Bad target", "'" + target_str + "' is not a number.")
                return

        if len(paths) == 1:
            data, err = load_stats_csv(paths[0], metric)
            if err:
                messagebox.showerror("Load error", err)
                return
            header = "File: " + Path(paths[0]).name + "\n"
        else:
            data, errors = combine_csvs_to_dict(paths, metric)
            if errors and not data:
                messagebox.showerror("Load errors", "\n\n".join(errors))
                return
            header = "Combined " + str(len(paths)) + " files:\n"
            header += "\n".join("  - " + Path(p).name for p in paths) + "\n"
            if errors:
                header += "\nWarnings: " + str(len(errors)) + " file(s) had issues\n"

        body = format_results(data, metric, target=target)
        set_result(header + "\n" + body)

    def save_results():
        content = result_box.get("1.0", tk.END).strip()
        if not content:
            messagebox.showinfo("Nothing to save", "Run an analysis first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save stats report",
            defaultextension=".txt",
            filetypes=[("Text file", "*.txt")]
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            messagebox.showinfo("Saved", "Saved to " + Path(path).name)

    ttk.Button(run_btn_frame, text="Run Analysis", command=run_analysis).grid(
        row=0, column=0, sticky="ew", padx=(0, 4))
    ttk.Button(run_btn_frame, text="Save Results...", command=save_results).grid(
        row=0, column=1, sticky="ew")

    set_result(
        "Instructions:\n"
        "  1. Add one or more CSV files exported from the session log\n"
        "     (or produced by evaluate.py).\n"
        "  2. Choose a column (metric) to analyse.\n"
        "  3. Optionally enter a target value - the metric will be tested\n"
        "     against it with a one-sample t-test. Use this for Test 4,\n"
        "     where the target is the corpus FK grade.\n"
        "  4. Click Run Analysis.\n\n"
        "When multiple files are added, they're combined and compared pairwise.\n"
        "Each file's name becomes the condition label, so name your exports\n"
        "accordingly (e.g. Order1.csv, Order2.csv, Order3.csv for Test 1).\n"
    )


# ----- UI setup -----

root = tk.Tk()
root.title("Markov Text Generator")
root.minsize(820, 560)
pad = dict(padx=10, pady=8)

# left side: train panel
train_frame = ttk.LabelFrame(root, text="1 - Train", padding=10)
train_frame.grid(row=0, column=0, sticky="nsew", **pad)
train_frame.columnconfigure(1, weight=1)

ttk.Button(train_frame, text="Select Files...", command=browse_files).grid(
    row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))

files_label_var = tk.StringVar(value="no files selected")
ttk.Label(train_frame, textvariable=files_label_var, foreground="gray",
          wraplength=300).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 4))

ttk.Label(train_frame, text="Order:").grid(row=2, column=0, sticky="w", pady=(8, 0))
order_var = tk.StringVar(value="2")
order_frame = ttk.Frame(train_frame)
order_frame.grid(row=2, column=1, sticky="w", pady=(8, 0))
for val, lbl in [("1", "1 (bigram)"), ("2", "2 (trigram)"), ("3", "3")]:
    ttk.Radiobutton(order_frame, text=lbl, variable=order_var, value=val).pack(side="left", padx=4)

ttk.Label(train_frame, text="Smoothing:").grid(row=3, column=0, sticky="w", pady=(6, 0))
smoothing_var = tk.StringVar(value="laplace")
smoothing_frame = ttk.Frame(train_frame)
smoothing_frame.grid(row=3, column=1, sticky="w", pady=(6, 0))
for val, lbl in [("laplace", "Laplace"), ("none", "None (raw counts)")]:
    ttk.Radiobutton(smoothing_frame, text=lbl, variable=smoothing_var, value=val).pack(side="left", padx=4)

train_btn = ttk.Button(train_frame, text="Train", command=do_train)
train_btn.grid(row=4, column=0, columnspan=2, pady=(10, 4), sticky="ew")

model_btns = ttk.Frame(train_frame)
model_btns.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(2, 4))
model_btns.columnconfigure(0, weight=1)
model_btns.columnconfigure(1, weight=1)
model_btns.columnconfigure(2, weight=1)
ttk.Button(model_btns, text="Save Model...", command=do_save_model).grid(row=0, column=0, sticky="ew", padx=(0, 3))
ttk.Button(model_btns, text="Load Model...", command=do_load_model).grid(row=0, column=1, sticky="ew", padx=(0, 3))
ttk.Button(model_btns, text="Inspect State...", command=do_inspect).grid(row=0, column=2, sticky="ew")

status_var = tk.StringVar(value="not trained")
ttk.Label(train_frame, textvariable=status_var, foreground="gray",
          wraplength=300).grid(row=6, column=0, columnspan=2, sticky="w")

stats_frame = ttk.LabelFrame(train_frame, text="Model Stats", padding=6)
stats_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(8, 0))
stats_text = tk.Text(stats_frame, height=6, state="disabled",
                     font=("Courier", 9), wrap="none", background="#f5f5f5")
stats_text.pack(fill="x")

# right side: generate panel
gen_frame = ttk.LabelFrame(root, text="2 - Generate", padding=10)
gen_frame.grid(row=0, column=1, sticky="nsew", **pad)
gen_frame.columnconfigure(1, weight=1)
gen_frame.rowconfigure(5, weight=1)

ttk.Label(gen_frame, text="Seed (blank = random):").grid(row=0, column=0, sticky="w")
seed_var = tk.StringVar()
ttk.Entry(gen_frame, textvariable=seed_var).grid(row=0, column=1, sticky="ew", padx=(6, 0))

ttk.Label(gen_frame, text="Length:").grid(row=1, column=0, sticky="w", pady=(8, 0))
length_var = tk.IntVar(value=50)
tk.Scale(gen_frame, from_=10, to=200, resolution=10, orient="horizontal",
         variable=length_var).grid(row=1, column=1, sticky="ew", pady=(8, 0))

ttk.Label(gen_frame, text="Temperature:").grid(row=2, column=0, sticky="w")
temp_var = tk.DoubleVar(value=1.0)
tk.Scale(gen_frame, from_=0.1, to=2.0, resolution=0.1, orient="horizontal",
         variable=temp_var).grid(row=2, column=1, sticky="ew")

ttk.Button(gen_frame, text="Generate", command=do_generate).grid(
    row=3, column=0, columnspan=2, pady=(10, 4), sticky="ew")

output_box = scrolledtext.ScrolledText(gen_frame, width=40, height=8,
                                       state="disabled", wrap="word")
output_box.grid(row=5, column=0, columnspan=2, sticky="nsew")

metrics_var = tk.StringVar(value="")
ttk.Label(gen_frame, textvariable=metrics_var, foreground="gray",
          wraplength=420).grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))

log_count_var = tk.StringVar(value="session log: 0 generation(s)")
ttk.Label(gen_frame, textvariable=log_count_var, foreground="gray").grid(
    row=7, column=0, columnspan=2, sticky="w", pady=(2, 0))

act_frame = ttk.Frame(gen_frame)
act_frame.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(6, 0))
act_frame.columnconfigure(0, weight=1)
act_frame.columnconfigure(1, weight=1)
act_frame.columnconfigure(2, weight=1)
act_frame.columnconfigure(3, weight=1)
ttk.Button(act_frame, text="Save Output...", command=do_save_output).grid(row=0, column=0, sticky="ew", padx=(0, 3))
ttk.Button(act_frame, text="Export Session Log...", command=do_export_eval).grid(row=0, column=1, sticky="ew", padx=(0, 3))
ttk.Button(act_frame, text="Clear Log", command=do_clear_log).grid(row=0, column=2, sticky="ew", padx=(0, 3))
ttk.Button(act_frame, text="Analyse Stats...", command=do_stats).grid(row=0, column=3, sticky="ew")

root.columnconfigure(0, weight=1)
root.columnconfigure(1, weight=2)
root.rowconfigure(0, weight=1)

root.mainloop()