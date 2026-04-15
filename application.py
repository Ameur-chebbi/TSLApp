import os
import json
import threading
import tkinter as tk
from tkinter import font as tkfont
from collections import deque, Counter

import cv2
import numpy as np
from PIL import Image, ImageTk

# Force CPU-only TensorFlow to avoid GPU driver/CUDA import hangs on some Windows setups
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
MODEL_PATH         = "model_tsl.h5"
CLASS_MAPPING_PATH = "outputs/class_mapping.json"
DATA_PATH          = (
    r"C:\Users\Ameur\Downloads\First-ever-Tunisian-Sign-Language-Dataset-master (1)"
    r"\First-ever-Tunisian-Sign-Language-Dataset-master\Data"
)

INPUT_SIZE           = (128, 128)
CONFIDENCE_THRESHOLD = 0.40
HISTORY_SIZE         = 12
CAMERA_WIDTH         = 960
CAMERA_HEIGHT        = 540
SIDE_PANEL_WIDTH     = 320
ROI_SIZE             = 280
PHRASE_IMG_SIZE      = 90

# ── Palette ──
BG       = "#080810"
BG2      = "#0f0f1a"
BG3      = "#16162a"
BG4      = "#1c1c30"
ACCENT_G = "#00ffaa"
ACCENT_B = "#4488ff"
ACCENT_V = "#aa66ff"
ACCENT_Y = "#ffcc44"
ACCENT_O = "#ff8844"
TEXT_DIM = "#404060"
TEXT_MID = "#8888aa"
WHITE    = "#eeeeff"


# ══════════════════════════════════════════════════════════════
#  CUSTOM DENSE
# ══════════════════════════════════════════════════════════════
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, quantization_config=None, **kwargs):
        kwargs.pop('quantization_config', None)
        super().__init__(**kwargs)


# ══════════════════════════════════════════════════════════════
#  LOAD MODEL
# ══════════════════════════════════════════════════════════════
print("⏳  Chargement du modèle TSL…")
model = tf.keras.models.load_model(
    MODEL_PATH, compile=False, custom_objects={'Dense': CustomDense}
)
print("✓  Modèle chargé")

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as f:
    class_mapping = {int(k): v for k, v in json.load(f).items()}

prediction_history = deque(maxlen=HISTORY_SIZE)


# ══════════════════════════════════════════════════════════════
#  DATASET
# ══════════════════════════════════════════════════════════════
def load_words(data_path):
    words = {}
    if not os.path.exists(data_path):
        print(f"⚠  Dataset introuvable : {data_path}")
        return words
    for cat in os.listdir(data_path):
        cat_path = os.path.join(data_path, cat)
        if not os.path.isdir(cat_path):
            continue
        for word in os.listdir(cat_path):
            wp = os.path.join(cat_path, word)
            if os.path.isdir(wp):
                words[word.lower()] = wp
    return words


WORDS = load_words(DATA_PATH)
print(f"✓  {len(WORDS)} mots chargés depuis le dataset")


def get_suggestions(query, n=6):
    q = query.lower().strip()
    if not q:
        return []
    starts_with = [w for w in sorted(WORDS.keys()) if w.startswith(q)]
    contains    = [w for w in sorted(WORDS.keys()) if q in w and not w.startswith(q)]
    return (starts_with + contains)[:n]


# ══════════════════════════════════════════════════════════════
#  VOICE MAP — construit automatiquement depuis le dataset
# ══════════════════════════════════════════════════════════════
# Principe : chaque entrée mappe un mot tel que l'utilisateur
# pourrait le dicter (arabe, français, translittération) vers
# le NOM EXACT du dossier dans le dataset.
#
# Seules les clés arabes/alternatives sont définies manuellement ;
# la valeur DOIT exister dans WORDS pour être valide.
#
# Les mots du dataset sont également auto-ajoutés (clé == valeur)
# pour que dicter "mar7ba" trouve directement "mar7ba".

_ARABIC_ALIASES = {
    # arabe → clé dataset exacte (doit exister dans WORDS)
    "مرحبا":       "mar7ba",
    "مرحبة":       "mar7ba",
    "أسلمة":       "3aslema",
    "عسلمة":       "3aslema",
    "شكرا":        "chokran",
    "شكراً":       "chokran",
    "نعم":         "oui",       # si le dossier s'appelle "oui"
    "لا":          "non",       # si le dossier s'appelle "non"
    "من فضلك":     "men fadlek",
    "عفوا":        "3afwan",
    "صباح الخير":  "sba7 el5ir",
    "مساء الخير":  "msa2 el5ir",
    "تصبح على خير":"tsbah 3la 5ir",
    "بسلامة":      "b slema",
}

def build_voice_map(words_dict, arabic_aliases):
    """
    Construit VOICE_MAP en deux passes :

    1. Auto-map : chaque mot du dataset est son propre alias
       (dicter "mar7ba" → "mar7ba")

    2. Alias arabes : conserve uniquement les entrées dont la
       valeur existe RÉELLEMENT dans le dataset.

    Résultat : aucune clé ne pointe vers un mot absent du dataset.
    """
    vmap = {}

    # Passe 1 — auto-map depuis le dataset
    for word in words_dict:
        vmap[word] = word                 # "mar7ba" → "mar7ba"

    # Passe 2 — alias arabes filtrés
    for arabic_key, dataset_word in arabic_aliases.items():
        if dataset_word.lower() in words_dict:
            vmap[arabic_key] = dataset_word.lower()
        else:
            print(f"  ⚠  VOICE_MAP : '{dataset_word}' absent du dataset, alias '{arabic_key}' ignoré")

    return vmap


VOICE_MAP = build_voice_map(WORDS, _ARABIC_ALIASES)
print(f"✓  VOICE_MAP construit : {len(VOICE_MAP)} entrées "
      f"({len(WORDS)} auto + {sum(1 for k in VOICE_MAP if k not in WORDS)} aliases arabes)")


def voice_to_dataset_query(transcript):
    """
    Convertit une transcription en (query, suggestions).

    Ordre de priorité strict :
    1. Correspondance exacte dans VOICE_MAP
    2. La transcription contient un mot du VOICE_MAP
    3. Recherche dans le dataset (startswith puis contains)
    4. Tokenisation + recherche par token
    """
    t = transcript.lower().strip()

    # 1. Correspondance exacte dans VOICE_MAP
    if t in VOICE_MAP:
        matched = VOICE_MAP[t]
        return matched, get_suggestions(matched, n=6) or [matched]

    # 2. La transcription contient un alias connu
    for key in sorted(VOICE_MAP.keys(), key=len, reverse=True):   # plus long en premier
        if key in t:
            matched = VOICE_MAP[key]
            return matched, get_suggestions(matched, n=6) or [matched]

    # 3. Recherche par préfixe / sous-chaîne dans le dataset
    sugs = get_suggestions(t, n=6)
    if sugs:
        return t, sugs

    # 4. Par token
    for token in t.split():
        if len(token) >= 2:
            sugs = get_suggestions(token, n=6)
            if sugs:
                return token, sugs

    return t, []


# ══════════════════════════════════════════════════════════════
#  IMAGE QUALITY SCORING
# ══════════════════════════════════════════════════════════════
def compute_quality_score(path):
    try:
        img = cv2.imread(path)
        if img is None:
            return 0.0, {}
        gray     = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp    = min(cv2.Laplacian(gray, cv2.CV_64F).var() / 500.0, 1.0) * 100
        contrast = min(float(np.std(gray)) / 80.0, 1.0) * 100
        bright   = np.exp(-((float(np.mean(gray)) - 128) ** 2) / (2 * 60 ** 2)) * 100
        h, w     = img.shape[:2]
        resol    = min(np.sqrt(w * h), 400 * 400 ** 0.5) / (400 * 400 ** 0.5) * 100
        total    = sharp * 0.35 + contrast * 0.30 + bright * 0.20 + resol * 0.15
        return total, {"total": round(total, 1), "sharpness": round(sharp, 1),
                       "contrast": round(contrast, 1), "brightness": round(bright, 1),
                       "resolution": round(resol, 1)}
    except Exception:
        return 0.0, {}


def get_best_image(word_key):
    folder = WORDS.get(word_key)
    if not folder or not os.path.exists(folder):
        return None, {}
    imgs = [os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not imgs:
        return None, {}
    best_path, best_score, best_det = None, -1, {}
    for p in imgs:
        s, d = compute_quality_score(p)
        if s > best_score:
            best_score, best_path, best_det = s, p, d
    return best_path, best_det


# ══════════════════════════════════════════════════════════════
#  CAMERA HELPERS
# ══════════════════════════════════════════════════════════════
def preprocess_frame(frame):
    img = cv2.resize(frame, INPUT_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    adj = max(np.std(img), 1.0 / np.sqrt(img.size))
    img = (img - np.mean(img)) / adj
    return np.expand_dims(img, 0)


def get_stable_prediction(pred_class, confidence):
    prediction_history.append((pred_class, confidence))
    most_common = Counter(p[0] for p in prediction_history).most_common(1)[0][0]
    confs = [c for cls, c in prediction_history if cls == most_common]
    return most_common, float(np.mean(confs)) if confs else 0.0


def extract_word(label):
    return label.split("/", 1)[1] if "/" in label else label


# ══════════════════════════════════════════════════════════════
#  UI HELPERS
# ══════════════════════════════════════════════════════════════
def F(size, weight="normal"):
    return tkfont.Font(family="Courier New", size=size, weight=weight)


def sep(parent, color=BG3, pady=10, padx=24):
    tk.Frame(parent, bg=color, height=1).pack(fill="x", padx=padx, pady=pady)


def build_image_panel(parent, win):
    tk.Label(parent, text="Meilleure image du signe", bg=BG2,
             fg=TEXT_DIM, font=F(9)).pack(pady=(14, 6))
    img_lbl = tk.Label(parent, bg=BG2, text="─", fg=TEXT_DIM, font=F(28))
    img_lbl.pack(expand=True)
    img_name_lbl = tk.Label(parent, text="", bg=BG2, fg=TEXT_DIM, font=F(8))
    img_name_lbl.pack()

    sf = tk.Frame(parent, bg=BG, highlightthickness=1, highlightbackground=BG3)
    sf.pack(fill="x", padx=12, pady=8)
    score_vars = {k: tk.StringVar(value="") for k in
                  ("total", "sharpness", "contrast", "brightness", "resolution")}
    for ltext, key, col in [
        ("⭐ Score",     "total",      ACCENT_G),
        ("◈ Netteté",   "sharpness",  ACCENT_B),
        ("◈ Contraste", "contrast",   ACCENT_B),
        ("◈ Lumière",   "brightness", ACCENT_B),
        ("◈ Résol.",    "resolution", ACCENT_B),
    ]:
        row = tk.Frame(sf, bg=BG)
        row.pack(fill="x", padx=10, pady=1)
        tk.Label(row, text=ltext, bg=BG, fg=TEXT_DIM, font=F(8),
                 width=14, anchor="w").pack(side="left")
        tk.Label(row, textvariable=score_vars[key], bg=BG, fg=col, font=F(8)).pack(side="left")

    loading_var = tk.StringVar(value="")
    tk.Label(parent, textvariable=loading_var, bg=BG2, fg=TEXT_DIM, font=F(8)).pack(pady=(0, 10))
    img_ref = {"img": None}
    return img_lbl, img_name_lbl, score_vars, loading_var, img_ref


def show_best_async(word_key, win, img_lbl, img_name_lbl, score_vars, loading_var, img_ref):
    loading_var.set("⏳ Analyse…")
    for v in score_vars.values():
        v.set("")
    img_lbl.config(image="", text="─", fg=TEXT_DIM)

    def run():
        path, det = get_best_image(word_key)
        def upd():
            loading_var.set("")
            if not path:
                img_lbl.config(image="", text="Aucune image"); return
            try:
                ph = ImageTk.PhotoImage(Image.open(path).resize((300, 300), Image.LANCZOS))
                img_ref["img"] = ph
                img_lbl.config(image=ph, text="")
                img_name_lbl.config(text=os.path.basename(path))
                if det:
                    score_vars["total"].set(f"{det['total']} / 100")
                    for k in ("sharpness", "contrast", "brightness", "resolution"):
                        score_vars[k].set(str(det[k]))
            except Exception as e:
                img_lbl.config(text="Erreur image", fg="#ff4444"); print(e)
        win.after(0, upd)
    threading.Thread(target=run, daemon=True).start()


# ══════════════════════════════════════════════════════════════
#  PHRASE IMAGE STRIP
# ══════════════════════════════════════════════════════════════
def build_phrase_image_strip(parent):
    container = tk.Frame(parent, bg=BG3,
                         highlightthickness=1, highlightbackground="#2a2a3a")
    container.pack(fill="x", pady=(4, 0))

    empty_lbl = tk.Label(container, text="Les images de la phrase s'afficheront ici",
                         bg=BG3, fg=TEXT_DIM, font=F(8), pady=10)
    empty_lbl.pack()

    canvas = tk.Canvas(container, bg=BG3, height=PHRASE_IMG_SIZE + 36,
                       highlightthickness=0)
    scroll_x = tk.Scrollbar(container, orient="horizontal", command=canvas.xview)
    canvas.configure(xscrollcommand=scroll_x.set)
    inner = tk.Frame(canvas, bg=BG3)
    canvas.create_window((0, 0), window=inner, anchor="nw")
    inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

    img_cache = []

    def refresh_strip(phrase_words):
        for widget in inner.winfo_children():
            widget.destroy()
        img_cache.clear()

        if not phrase_words:
            canvas.pack_forget()
            scroll_x.pack_forget()
            empty_lbl.pack()
            return

        empty_lbl.pack_forget()
        canvas.pack(fill="x")

        def load_images():
            results = [(w, get_best_image(w)[0]) for w in phrase_words]
            def render():
                for word, path in results:
                    cell = tk.Frame(inner, bg=BG3, padx=4, pady=4)
                    cell.pack(side="left")
                    if path and os.path.exists(path):
                        try:
                            ph = ImageTk.PhotoImage(
                                Image.open(path).resize((PHRASE_IMG_SIZE, PHRASE_IMG_SIZE), Image.LANCZOS)
                            )
                            img_cache.append(ph)
                            tk.Label(cell, image=ph, bg=BG3,
                                     highlightthickness=1, highlightbackground=BG4).pack()
                        except Exception:
                            tk.Label(cell, text="?", bg=BG4, fg=TEXT_DIM,
                                     width=6, height=3, font=F(8)).pack()
                    else:
                        tk.Label(cell, text="—", bg=BG4, fg=TEXT_DIM,
                                 width=6, height=3, font=F(8)).pack()
                    tk.Label(cell, text=word, bg=BG3, fg=ACCENT_G,
                             font=F(7), wraplength=PHRASE_IMG_SIZE, justify="center").pack()
                canvas.configure(scrollregion=canvas.bbox("all"))
                if inner.winfo_reqwidth() > canvas.winfo_width():
                    scroll_x.pack(fill="x", side="bottom")
                else:
                    scroll_x.pack_forget()
            inner.after(0, render)
        threading.Thread(target=load_images, daemon=True).start()

    return container, refresh_strip


# ══════════════════════════════════════════════════════════════
#  FENÊTRE TEXTE + VOIX + PHRASE
# ══════════════════════════════════════════════════════════════
def open_input_window(parent):
    win = tk.Toplevel(parent)
    win.title("TSL · Saisie")
    win.configure(bg=BG)
    win.geometry("1120x820")
    win.resizable(False, False)

    hdr = tk.Frame(win, bg=BG)
    hdr.pack(fill="x", padx=24, pady=(20, 0))
    title_row = tk.Frame(hdr, bg=BG)
    title_row.pack(side="left")
    tk.Label(title_row, text="Saisie", bg=BG, fg=WHITE,
             font=F(14, "bold")).pack(side="left")
    tk.Label(title_row, text="  Texte & Voix", bg=BG, fg=TEXT_MID,
             font=F(10)).pack(side="left")
    tk.Button(hdr, text="← Retour", command=win.destroy,
              bg=BG2, fg=TEXT_MID, font=F(9), relief="flat",
              bd=0, padx=12, pady=6, cursor="hand2").pack(side="right")
    sep(win, pady=10)

    body = tk.Frame(win, bg=BG)
    body.pack(fill="both", expand=True, padx=20)

    left = tk.Frame(body, bg=BG, width=680)
    left.pack(side="left", fill="y")
    left.pack_propagate(False)

    right = tk.Frame(body, bg=BG2, width=380,
                     highlightthickness=1, highlightbackground=BG3)
    right.pack(side="right", fill="y", padx=(16, 0))
    right.pack_propagate(False)

    # ── Section 1 : Recherche ──
    tk.Label(left, text="① Recherche d'un mot", bg=BG, fg=TEXT_MID,
             font=F(9, "bold")).pack(anchor="w", pady=(2, 6))

    input_row = tk.Frame(left, bg=BG)
    input_row.pack(fill="x")
    ef = tk.Frame(input_row, bg=BG3, highlightthickness=1, highlightbackground="#2a2a3a")
    ef.pack(side="left", fill="x", expand=True)
    entry_var = tk.StringVar()
    entry = tk.Entry(ef, textvariable=entry_var, bg=BG3, fg=WHITE,
                     insertbackground=ACCENT_G, font=F(14), relief="flat", bd=8)
    entry.pack(fill="x")
    entry.focus()

    mic_state = {"active": False}
    mic_btn = tk.Button(
        input_row, text="🎤", bg=BG3, fg=ACCENT_B,
        font=tkfont.Font(family="Courier New", size=16),
        relief="flat", bd=0, padx=10, pady=7, cursor="hand2",
        highlightthickness=1, highlightbackground="#2a2a3a",
        activebackground=ACCENT_B, activeforeground=BG
    )
    mic_btn.pack(side="left")

    badge_row = tk.Frame(left, bg=BG)
    badge_row.pack(anchor="w", pady=(5, 0))
    tk.Label(badge_row, text="⌨  Mode Écriture", bg=BG4, fg=ACCENT_G,
             font=F(8), padx=7, pady=2).pack(side="left")
    tk.Label(badge_row, text="  ·  ", bg=BG, fg=TEXT_DIM, font=F(8)).pack(side="left")
    tk.Label(badge_row, text="🎤  Mode Voix (dataset strict)", bg=BG4, fg=ACCENT_B,
             font=F(8), padx=7, pady=2).pack(side="left")

    status_var = tk.StringVar(value="")
    tk.Label(left, textvariable=status_var, bg=BG, fg=TEXT_DIM,
             font=F(8)).pack(anchor="w", pady=(4, 0))

    transcript_var = tk.StringVar(value="")
    transcript_lbl = tk.Label(left, textvariable=transcript_var, bg=BG,
                               fg=TEXT_MID, font=F(8, "bold"), wraplength=640, justify="left")
    transcript_lbl.pack(anchor="w")
    transcript_lbl.pack_forget()

    tk.Label(left, text="Suggestions :", bg=BG, fg=TEXT_DIM,
             font=F(9)).pack(anchor="w", pady=(8, 4))
    sug_frame = tk.Frame(left, bg=BG)
    sug_frame.pack(fill="x")

    sug_btns = []
    for _ in range(6):
        b = tk.Button(sug_frame, text="", bg=BG2, fg=ACCENT_G, font=F(10),
                      relief="flat", bd=0, padx=12, pady=5, anchor="w", cursor="hand2",
                      highlightthickness=1, highlightbackground=BG3,
                      activebackground=BG3, activeforeground=ACCENT_G)
        b.pack(fill="x", pady=1)
        b.pack_forget()
        sug_btns.append(b)

    selected_var = tk.StringVar(value="")
    source_var   = tk.StringVar(value="")
    sep(left, pady=7)

    sel_zone = tk.Frame(left, bg=BG)
    sel_zone.pack(fill="x")
    sel_info = tk.Frame(sel_zone, bg=BG)
    sel_info.pack(side="left", fill="x", expand=True)
    tk.Label(sel_info, text="Mot sélectionné :", bg=BG, fg=TEXT_DIM,
             font=F(9)).pack(anchor="w")
    sel_word_row = tk.Frame(sel_info, bg=BG)
    sel_word_row.pack(anchor="w", pady=(2, 0))
    tk.Label(sel_word_row, textvariable=selected_var, bg=BG, fg=ACCENT_G,
             font=F(14, "bold")).pack(side="left")
    tk.Label(sel_word_row, textvariable=source_var, bg=BG, fg=TEXT_DIM,
             font=F(8)).pack(side="left", padx=(8, 0))

    add_btn = tk.Button(
        sel_zone, text="＋ Ajouter à la phrase",
        bg=ACCENT_O, fg=BG, activebackground="#cc6622", activeforeground=BG,
        font=F(9, "bold"), relief="flat", bd=0,
        padx=12, pady=8, cursor="hand2", state="disabled"
    )
    add_btn.pack(side="right")

    # ── Section 2 : Phrase + images ──
    sep(left, color="#1e1e35", pady=8)

    phrase_header = tk.Frame(left, bg=BG)
    phrase_header.pack(fill="x")
    tk.Label(phrase_header, text="② Construction de la phrase", bg=BG, fg=TEXT_MID,
             font=F(9, "bold")).pack(side="left")
    word_count_var = tk.StringVar(value="0 mot(s)")
    tk.Label(phrase_header, textvariable=word_count_var, bg=BG, fg=TEXT_DIM,
             font=F(8)).pack(side="right")

    phrase_display_frame = tk.Frame(left, bg=BG3,
                                     highlightthickness=1, highlightbackground="#2a2a3a")
    phrase_display_frame.pack(fill="x", pady=(6, 0))
    phrase_var = tk.StringVar(value="")
    phrase_lbl = tk.Label(phrase_display_frame, textvariable=phrase_var,
                           bg=BG3, fg=WHITE, font=F(12, "bold"),
                           wraplength=640, justify="left", padx=12, pady=10, anchor="w")
    phrase_lbl.pack(fill="x")
    placeholder_lbl = tk.Label(phrase_display_frame,
                                text="La phrase s'affichera ici…",
                                bg=BG3, fg=TEXT_DIM, font=F(10),
                                padx=12, pady=10, anchor="w")
    placeholder_lbl.pack(fill="x")

    tk.Label(left, text="Images de la phrase :", bg=BG, fg=TEXT_DIM,
             font=F(8)).pack(anchor="w", pady=(8, 2))
    _, refresh_strip = build_phrase_image_strip(left)

    phrase_ctrl = tk.Frame(left, bg=BG)
    phrase_ctrl.pack(fill="x", pady=(6, 0))

    undo_btn = tk.Button(phrase_ctrl, text="⌫  Supprimer dernier",
                         bg=BG3, fg=ACCENT_Y, activebackground=BG4, activeforeground=ACCENT_Y,
                         font=F(9), relief="flat", bd=0, padx=10, pady=6,
                         cursor="hand2", state="disabled")
    undo_btn.pack(side="left")

    clear_btn = tk.Button(phrase_ctrl, text="✕  Effacer tout",
                          bg=BG3, fg="#ff6666", activebackground=BG4, activeforeground="#ff6666",
                          font=F(9), relief="flat", bd=0, padx=10, pady=6,
                          cursor="hand2", state="disabled")
    clear_btn.pack(side="left", padx=(6, 0))

    copy_btn = tk.Button(phrase_ctrl, text="⎘  Copier",
                         bg=BG3, fg=TEXT_MID, activebackground=BG4, activeforeground=WHITE,
                         font=F(9), relief="flat", bd=0, padx=10, pady=6,
                         cursor="hand2", state="disabled")
    copy_btn.pack(side="right")

    img_lbl, img_name_lbl, score_vars, loading_var, img_ref = build_image_panel(right, win)

    # ── État phrase ──
    phrase_words = []

    def refresh_phrase_ui():
        if phrase_words:
            phrase_var.set("  ".join(phrase_words))
            placeholder_lbl.pack_forget()
            phrase_lbl.pack(fill="x")
            word_count_var.set(f"{len(phrase_words)} mot(s)")
            undo_btn.config(state="normal")
            clear_btn.config(state="normal")
            copy_btn.config(state="normal")
        else:
            phrase_var.set("")
            phrase_lbl.pack_forget()
            placeholder_lbl.pack(fill="x")
            word_count_var.set("0 mot(s)")
            undo_btn.config(state="disabled")
            clear_btn.config(state="disabled")
            copy_btn.config(state="disabled")
        refresh_strip(phrase_words[:])

    def add_to_phrase():
        word = selected_var.get()
        if not word:
            return
        phrase_words.append(word)
        refresh_phrase_ui()
        add_btn.config(text="✓ Ajouté !", bg="#22aa66")
        win.after(600, lambda: add_btn.config(text="＋ Ajouter à la phrase", bg=ACCENT_O))

    def undo_last():
        if phrase_words:
            phrase_words.pop()
            refresh_phrase_ui()

    def clear_phrase():
        phrase_words.clear()
        refresh_phrase_ui()

    def copy_phrase():
        win.clipboard_clear()
        win.clipboard_append("  ".join(phrase_words))
        copy_btn.config(text="✓ Copié !")
        win.after(1000, lambda: copy_btn.config(text="⎘  Copier"))

    add_btn.config(command=add_to_phrase)
    undo_btn.config(command=undo_last)
    clear_btn.config(command=clear_phrase)
    copy_btn.config(command=copy_phrase)

    # ── Logique recherche texte ──
    def render_suggestions(sugs, source="texte"):
        for b in sug_btns:
            b.pack_forget()
            b.config(command=lambda: None)
        for i, w in enumerate(sugs):
            sug_btns[i].config(text=f"  {w}",
                               command=lambda ww=w, src=source: select(ww, src))
            sug_btns[i].pack(fill="x", pady=1)

    def select(word, source="texte"):
        selected_var.set(word)
        source_var.set(f"via {source}")
        entry_var.set(word)
        entry.icursor(tk.END)
        add_btn.config(state="normal")
        show_best_async(word, win, img_lbl, img_name_lbl, score_vars, loading_var, img_ref)
        refresh_sug_from_text()

    def refresh_sug_from_text(*_):
        q    = entry_var.get()
        sugs = get_suggestions(q)
        render_suggestions(sugs, source="texte")
        exact = q.lower().strip()
        if exact in WORDS and exact != selected_var.get():
            selected_var.set(exact)
            source_var.set("via texte")
            add_btn.config(state="normal")
            show_best_async(exact, win, img_lbl, img_name_lbl, score_vars, loading_var, img_ref)

    entry_var.trace_add("write", refresh_sug_from_text)
    entry.bind("<Return>", lambda _: [select(s, "texte")
                                      for s in get_suggestions(entry_var.get())[:1]])
    entry.bind("<Tab>",    lambda _: [select(s, "texte")
                                      for s in get_suggestions(entry_var.get())[:1]] or "break")

    # ── Mic logic ──
    def set_mic_idle():
        mic_btn.config(text="🎤", bg=BG3, fg=ACCENT_B)
        mic_state["active"] = False

    def on_mic():
        if mic_state["active"]:
            return
        try:
            import speech_recognition as sr
        except ImportError:
            status_var.set("❌  pip install SpeechRecognition pyaudio")
            return
        mic_state["active"] = True
        mic_btn.config(text="⏺", bg=ACCENT_B, fg=BG)
        status_var.set("🎤  Écoute en cours…")

        def record():
            r = sr.Recognizer()
            try:
                with sr.Microphone() as src:
                    r.adjust_for_ambient_noise(src, duration=0.4)
                    audio = r.listen(src, timeout=6, phrase_time_limit=6)
                t = None
                for lang in ("ar-TN", "ar-SA", "fr-FR"):
                    try:
                        t = r.recognize_google(audio, language=lang); break
                    except sr.UnknownValueError:
                        continue
                if t is None:
                    win.after(0, lambda: status_var.set("⚠  Mot non reconnu, réessaie."))
                    win.after(0, set_mic_idle); return

                query, suggestions = voice_to_dataset_query(t)

                def apply_voice_results():
                    transcript_var.set(f'🎤 "{t}"  →  dataset : "{query}"')
                    transcript_lbl.pack(anchor="w", pady=(2, 0))
                    if suggestions:
                        status_var.set(f"✓  {len(suggestions)} résultat(s) — correspondance stricte dataset")
                        entry_var.set(suggestions[0])
                        render_suggestions(suggestions, source="voix")
                        select(suggestions[0], "voix")
                    else:
                        status_var.set(f'⚠  "{t}" — aucun mot trouvé dans le dataset')
                        entry_var.set(query)

                win.after(0, apply_voice_results)
            except sr.WaitTimeoutError:
                win.after(0, lambda: status_var.set("⚠  Aucun son détecté."))
            except Exception as e:
                win.after(0, lambda: status_var.set(f"Erreur : {e}"))
            finally:
                win.after(0, set_mic_idle)

        threading.Thread(target=record, daemon=True).start()

    mic_btn.config(command=on_mic)

    sep(win, pady=6)
    tk.Label(win,
             text=f"{len(WORDS)} mots  ·  {len(VOICE_MAP)} entrées VOICE_MAP  ·  Entrée/Tab valider  ·  🎤 dicter",
             bg=BG, fg=TEXT_DIM, font=F(8)).pack(pady=(0, 8))


# ══════════════════════════════════════════════════════════════
#  MODE CAMÉRA
# ══════════════════════════════════════════════════════════════
def launch_camera(root):
    root.withdraw()
    prediction_history.clear()

    def run():
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (CAMERA_WIDTH, CAMERA_HEIGHT))

            ui = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH + SIDE_PANEL_WIDTH, 3), dtype=np.uint8)
            ui[:, :CAMERA_WIDTH] = frame
            ui[:, CAMERA_WIDTH:] = (8, 8, 16)

            h, w, _ = frame.shape
            x1, y1  = (w - ROI_SIZE) // 2, (h - ROI_SIZE) // 2
            x2, y2  = x1 + ROI_SIZE, y1 + ROI_SIZE
            roi     = frame[y1:y2, x1:x2]

            cv2.rectangle(ui, (x1, y1), (x2, y2), (0, 255, 170), 2)
            cv2.putText(ui, "Place ta main ici", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 170), 2)

            detected_word, stable_conf = "...", 0.0
            if roi.size != 0:
                preds = model.predict(preprocess_frame(roi), verbose=0)[0]
                idx   = int(np.argmax(preds))
                stable_idx, stable_conf = get_stable_prediction(idx, float(preds[idx]))
                if stable_conf >= CONFIDENCE_THRESHOLD:
                    detected_word = extract_word(class_mapping.get(stable_idx, ""))

            px = CAMERA_WIDTH + 16
            cv2.putText(ui, "TSL", (px, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 170), 2)
            cv2.line(ui, (px, 56), (CAMERA_WIDTH + SIDE_PANEL_WIDTH - 16, 56), (30, 30, 50), 1)
            cv2.putText(ui, "Mot detecte :", (px, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 120), 1)
            word_color = (0, 255, 170) if stable_conf >= 0.55 else \
                         (0, 200, 255) if stable_conf >= 0.40 else (80, 80, 120)
            cv2.putText(ui, detected_word, (px, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, word_color, 3)
            cv2.line(ui, (px, 185), (CAMERA_WIDTH + SIDE_PANEL_WIDTH - 16, 185), (30, 30, 50), 1)
            cv2.putText(ui, "Confiance :", (px, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 120), 1)
            bw = int((SIDE_PANEL_WIDTH - 32) * min(stable_conf, 1.0))
            cv2.rectangle(ui, (px, 220), (px + SIDE_PANEL_WIDTH - 32, 234), (20, 20, 35), -1)
            if bw > 0:
                bar_color = (0, 200, 120) if stable_conf >= 0.55 else \
                            (0, 160, 220) if stable_conf >= 0.40 else (60, 60, 100)
                cv2.rectangle(ui, (px, 220), (px + bw, 234), bar_color, -1)
            cv2.putText(ui, f"{stable_conf * 100:.0f}%  (seuil {int(CONFIDENCE_THRESHOLD*100)}%)",
                        (px, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 100, 130), 1)
            cv2.line(ui, (px, 268), (CAMERA_WIDTH + SIDE_PANEL_WIDTH - 16, 268), (30, 30, 50), 1)
            cv2.rectangle(ui, (px, 276), (px + 10, 286), (0, 200, 120), -1)
            cv2.putText(ui, "> 55% haute",    (px + 14, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 130), 1)
            cv2.rectangle(ui, (px, 292), (px + 10, 302), (0, 160, 220), -1)
            cv2.putText(ui, "40-55% moyenne", (px + 14, 301), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 130), 1)
            cv2.rectangle(ui, (0, CAMERA_HEIGHT - 32),
                          (CAMERA_WIDTH + SIDE_PANEL_WIDTH, CAMERA_HEIGHT), (12, 12, 22), -1)
            cv2.putText(ui, "Q  quitter", (16, CAMERA_HEIGHT - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 80), 1)

            cv2.imshow("TSL · Détection en temps réel", ui)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
        root.after(0, root.deiconify)

    threading.Thread(target=run, daemon=True).start()


# ══════════════════════════════════════════════════════════════
#  MENU PRINCIPAL
# ══════════════════════════════════════════════════════════════
def main():
    root = tk.Tk()
    root.title("TSL · Langue des Signes Tunisienne")
    root.configure(bg=BG)
    root.geometry("640x580")
    root.resizable(False, False)

    tk.Label(root, text="TSL", bg=BG, fg=ACCENT_G,
             font=F(52, "bold")).pack(pady=(34, 0))
    tk.Label(root, text="Langue des Signes Tunisienne",
             bg=BG, fg=TEXT_MID, font=F(10)).pack()
    tk.Label(root, text="Reconnaissance par Intelligence Artificielle",
             bg=BG, fg=TEXT_DIM, font=F(9)).pack(pady=(2, 0))

    sep(root, color=BG3, pady=22)
    tk.Label(root, text="Choisissez un mode", bg=BG, fg=TEXT_MID,
             font=F(10)).pack(pady=(0, 18))

    cards = tk.Frame(root, bg=BG)
    cards.pack(padx=44, fill="x")

    card1 = tk.Frame(cards, bg=BG2, highlightthickness=1, highlightbackground=BG3)
    card1.pack(fill="x", pady=6)
    c1i = tk.Frame(card1, bg=BG2)
    c1i.pack(fill="x", padx=20, pady=18)
    c1l = tk.Frame(c1i, bg=BG2)
    c1l.pack(side="left", fill="x", expand=True)
    tk.Label(c1l, text="Saisie  —  Texte & Voix", bg=BG2, fg=WHITE,
             font=F(12, "bold")).pack(anchor="w")
    tk.Label(c1l, text="Tape ou dicte un mot · Phrase visuelle avec images du dataset.",
             bg=BG2, fg=TEXT_MID, font=F(9)).pack(anchor="w", pady=(3, 0))
    bf = tk.Frame(c1l, bg=BG2)
    bf.pack(anchor="w", pady=(6, 0))
    for txt, col in [("⌨ Texte", ACCENT_G), ("🎤 Voix", ACCENT_B),
                     ("📝 Phrase", ACCENT_O), ("🖼 Images", ACCENT_V)]:
        tk.Label(bf, text=txt, bg=BG3, fg=col, font=F(8),
                 padx=7, pady=2).pack(side="left", padx=(0, 3))

    c1r = tk.Frame(c1i, bg=BG2)
    c1r.pack(side="right")
    tk.Button(c1r, text="Mode Écriture",
              command=lambda: open_input_window(root),
              bg=ACCENT_G, fg=BG, activebackground="#00cc88", activeforeground=BG,
              font=F(10, "bold"), relief="flat", bd=0,
              padx=14, pady=9, cursor="hand2").pack(side="left")
    mic_logo = tk.Label(c1r, text="🎤", bg=BG3, fg=ACCENT_B,
                        font=tkfont.Font(family="Courier New", size=20),
                        padx=10, pady=8, cursor="hand2",
                        highlightthickness=1, highlightbackground=BG4)
    mic_logo.pack(side="left", padx=(8, 0))
    mic_logo.bind("<Enter>",    lambda e: mic_logo.config(bg=ACCENT_B, fg=BG))
    mic_logo.bind("<Leave>",    lambda e: mic_logo.config(bg=BG3, fg=ACCENT_B))
    mic_logo.bind("<Button-1>", lambda e: open_input_window(root))

    card2 = tk.Frame(cards, bg=BG2, highlightthickness=1, highlightbackground=BG3)
    card2.pack(fill="x", pady=6)
    c2i = tk.Frame(card2, bg=BG2)
    c2i.pack(fill="x", padx=20, pady=18)
    c2l = tk.Frame(c2i, bg=BG2)
    c2l.pack(side="left", fill="x", expand=True)
    tk.Label(c2l, text="📷  Mode Caméra", bg=BG2, fg=WHITE,
             font=F(12, "bold")).pack(anchor="w")
    tk.Label(c2l, text="Détection des gestes en temps réel via le modèle TSL.",
             bg=BG2, fg=TEXT_MID, font=F(9)).pack(anchor="w", pady=(3, 0))
    b2 = tk.Frame(c2l, bg=BG2)
    b2.pack(anchor="w", pady=(6, 0))
    tk.Label(b2, text="📡 Temps réel", bg=BG3, fg=ACCENT_V,
             font=F(8), padx=7, pady=2).pack(side="left")
    tk.Label(b2, text=f"  seuil : {int(CONFIDENCE_THRESHOLD*100)}%",
             bg=BG3, fg=ACCENT_Y, font=F(8), padx=7, pady=2).pack(side="left", padx=(4, 0))
    tk.Button(c2i, text="Ouvrir Mode Caméra",
              command=lambda: launch_camera(root),
              bg=ACCENT_V, fg=BG, activebackground="#8844cc", activeforeground=BG,
              font=F(10, "bold"), relief="flat", bd=0,
              padx=14, pady=9, cursor="hand2").pack(side="right")

    sep(root, color=BG3, pady=18)
    tk.Label(root,
             text=f"modèle : {MODEL_PATH}  ·  {len(WORDS)} mots  ·  {len(VOICE_MAP)} entrées VOICE_MAP",
             bg=BG, fg=TEXT_DIM, font=F(8)).pack(pady=(0, 14))

    root.mainloop()


if __name__ == "__main__":
    main()