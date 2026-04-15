import os
import threading
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk
import cv2
import numpy as np

# =========================
# CONFIG
# =========================
DATA_PATH = r"C:\Users\Ameur\Downloads\First-ever-Tunisian-Sign-Language-Dataset-master (1)\First-ever-Tunisian-Sign-Language-Dataset-master\Data"

# =========================
# CHARGER TOUS LES MOTS DU DATASET
# =========================
def load_words(data_path):
    words = {}
    if not os.path.exists(data_path):
        print(f"⚠  Dossier introuvable : {data_path}")
        return words
    for category in os.listdir(data_path):
        cat_path = os.path.join(data_path, category)
        if not os.path.isdir(cat_path):
            continue
        for word in os.listdir(cat_path):
            word_path = os.path.join(cat_path, word)
            if os.path.isdir(word_path):
                words[word.lower()] = word_path
    return words


WORDS = load_words(DATA_PATH)
print(f"✓ {len(WORDS)} mots chargés depuis le dataset")


def get_suggestions(query, max_results=6):
    q = query.lower().strip()
    if not q:
        return []
    return [w for w in sorted(WORDS.keys()) if w.startswith(q)][:max_results]


# =========================
# IMAGE QUALITY SCORING
# =========================

def score_sharpness(gray):
    """
    Laplacian variance — mesure la netteté.
    Une image nette a un score élevé.
    """
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def score_contrast(gray):
    """
    Écart-type des niveaux de gris — mesure le contraste global.
    Un bon contraste main/fond donne un score élevé.
    """
    return float(np.std(gray))


def score_brightness(gray):
    """
    Récompense les images ni trop sombres ni trop claires.
    Score maximal autour de 120-140 (sur 255).
    Utilise une gaussienne centrée sur 128.
    """
    mean_brightness = float(np.mean(gray))
    score = np.exp(-((mean_brightness - 128) ** 2) / (2 * 60 ** 2))  # sigma=60
    return score * 100  # ramène sur une échelle ~0-100


def score_resolution(img_bgr):
    """
    Récompense les images avec une bonne résolution.
    Score = sqrt(w * h) normalisé — plafonné à 400x400.
    """
    h, w = img_bgr.shape[:2]
    return min(np.sqrt(w * h), 400 * 400 ** 0.5) / (400 * 400 ** 0.5) * 100


def compute_quality_score(image_path):
    """
    Score composite (0–100) combinant les 4 critères :
      - Netteté      35%
      - Contraste    30%
      - Luminosité   20%
      - Résolution   15%
    Retourne (score, détails) ou (0, {}) si échec.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.0, {}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        sharpness   = score_sharpness(gray)
        contrast    = score_contrast(gray)
        brightness  = score_brightness(gray)
        resolution  = score_resolution(img)

        # Normalise sharpness (typiquement 0–3000+, on plafonne à 500)
        sharpness_norm  = min(sharpness / 500.0, 1.0) * 100
        # Normalise contraste (typiquement 0–127, on plafonne à 80)
        contrast_norm   = min(contrast / 80.0, 1.0) * 100

        composite = (
            sharpness_norm * 0.35 +
            contrast_norm  * 0.30 +
            brightness     * 0.20 +
            resolution     * 0.15
        )

        details = {
            "sharpness":  round(sharpness_norm, 1),
            "contrast":   round(contrast_norm, 1),
            "brightness": round(brightness, 1),
            "resolution": round(resolution, 1),
            "total":      round(composite, 1),
        }
        return composite, details

    except Exception as e:
        print(f"Erreur scoring {image_path}: {e}")
        return 0.0, {}


def get_best_image(word_key):
    """
    Parcourt toutes les images du mot, calcule le score de chacune
    et retourne (meilleur_chemin, score_details).
    """
    folder = WORDS.get(word_key)
    if not folder or not os.path.exists(folder):
        return None, {}

    images = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    if not images:
        return None, {}

    best_path   = None
    best_score  = -1
    best_details = {}

    for path in images:
        score, details = compute_quality_score(path)
        if score > best_score:
            best_score   = score
            best_path    = path
            best_details = details

    print(f"[{word_key}] Meilleure image : {os.path.basename(best_path)}  score={best_score:.1f}")
    return best_path, best_details


# =========================
# CORRESPONDANCE VOIX -> MOT DATASET
# =========================
VOICE_MAP = {
    "مرحبا": "mar7ba", "مرحبة": "mar7ba",
    "أسلمة": "3aslema", "عسلمة": "3aslema",
    "شكرا": "chokran", "شكراً": "chokran",
    "نعم": "na3am", "لا": "la",
    "من فضلك": "men fadlek", "عفوا": "3afwan",
    "صباح الخير": "sba7 el5ir", "مساء الخير": "msa2 el5ir",
    "merci": "chokran", "bonjour": "mar7ba",
    "oui": "na3am", "non": "la",
    "s'il vous plaît": "men fadlek", "de rien": "3afwan",
}

def match_voice_to_word(transcript):
    t = transcript.lower().strip()
    for key, dataset_word in VOICE_MAP.items():
        if key.lower() in t:
            return dataset_word
    if t in WORDS:
        return t
    for word in sorted(WORDS.keys()):
        if word in t:
            return word
    suggestions = get_suggestions(t, max_results=1)
    return suggestions[0] if suggestions else None


# =========================
# INTERFACE
# =========================
def launch_input_mode():
    root = tk.Tk()
    root.title("TSL · Saisie Guidée")
    root.configure(bg="#0d0d0d")
    root.geometry("900x700")
    root.resizable(False, False)

    title_font   = tkfont.Font(family="Courier New", size=11, weight="bold")
    entry_font   = tkfont.Font(family="Courier New", size=16)
    suggest_font = tkfont.Font(family="Courier New", size=11)
    word_font    = tkfont.Font(family="Courier New", size=18, weight="bold")
    small_font   = tkfont.Font(family="Courier New", size=9)
    score_font   = tkfont.Font(family="Courier New", size=8)

    current_image_ref = {"img": None}
    recording = {"active": False}

    # ---- Header ----
    tk.Label(root, text="TSL · Saisie Guidée", bg="#0d0d0d",
             fg="#00ff88", font=title_font).pack(anchor="w", padx=30, pady=(24, 0))
    tk.Label(root, text="Tape ou dicte un mot — la meilleure image du signe est sélectionnée automatiquement",
             bg="#0d0d0d", fg="#444", font=small_font).pack(anchor="w", padx=30)
    tk.Frame(root, bg="#1e1e1e", height=1).pack(fill="x", padx=30, pady=14)

    # ---- Zone principale ----
    main = tk.Frame(root, bg="#0d0d0d")
    main.pack(fill="both", expand=True, padx=30)

    left = tk.Frame(main, bg="#0d0d0d", width=400)
    left.pack(side="left", fill="y")
    left.pack_propagate(False)

    right = tk.Frame(main, bg="#111111", width=400,
                     highlightthickness=1, highlightbackground="#1e1e1e")
    right.pack(side="right", fill="y", padx=(16, 0))
    right.pack_propagate(False)

    # ========================
    # GAUCHE
    # ========================
    tk.Label(left, text="Recherche :", bg="#0d0d0d", fg="#888",
             font=small_font).pack(anchor="w", pady=(0, 4))

    input_row = tk.Frame(left, bg="#0d0d0d")
    input_row.pack(fill="x")

    entry_frame = tk.Frame(input_row, bg="#1a1a1a",
                           highlightthickness=1, highlightbackground="#2a2a2a")
    entry_frame.pack(side="left", fill="x", expand=True)

    entry_var = tk.StringVar()
    entry = tk.Entry(entry_frame, textvariable=entry_var,
                     bg="#1a1a1a", fg="#ffffff", insertbackground="#00ff88",
                     font=entry_font, relief="flat", bd=10)
    entry.pack(fill="x")
    entry.focus()

    mic_btn = tk.Button(input_row, text="🎤", bg="#1a1a1a", fg="#00aaff",
                        font=tkfont.Font(family="Courier New", size=16),
                        relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
                        highlightthickness=1, highlightbackground="#2a2a2a",
                        activebackground="#1e1e1e", activeforeground="#00aaff")
    mic_btn.pack(side="left", padx=(6, 0))

    status_var = tk.StringVar(value="")
    tk.Label(left, textvariable=status_var, bg="#0d0d0d",
             fg="#555", font=small_font).pack(anchor="w", pady=(5, 0))

    tk.Label(left, text="Suggestions :", bg="#0d0d0d", fg="#555",
             font=small_font).pack(anchor="w", pady=(14, 6))

    suggestion_frame = tk.Frame(left, bg="#0d0d0d")
    suggestion_frame.pack(fill="x")

    suggestion_buttons = []
    for _ in range(6):
        btn = tk.Button(suggestion_frame, text="", bg="#111111", fg="#00ff88",
                        font=suggest_font, relief="flat", bd=0,
                        padx=14, pady=8, anchor="w", cursor="hand2",
                        highlightthickness=1, highlightbackground="#1e1e1e",
                        activebackground="#1e1e1e", activeforeground="#00ff88")
        btn.pack(fill="x", pady=3)
        btn.pack_forget()
        suggestion_buttons.append(btn)

    selected_var = tk.StringVar(value="")
    tk.Frame(left, bg="#1e1e1e", height=1).pack(fill="x", pady=14)
    tk.Label(left, text="Mot sélectionné :", bg="#0d0d0d", fg="#555",
             font=small_font).pack(anchor="w")
    tk.Label(left, textvariable=selected_var, bg="#0d0d0d",
             fg="#00ff88", font=word_font).pack(anchor="w", pady=(4, 0))

    # ========================
    # DROITE : image + scores
    # ========================
    tk.Label(right, text="Meilleure image du signe", bg="#111111", fg="#444",
             font=small_font).pack(pady=(16, 6))

    img_label = tk.Label(right, bg="#111111", text="─", fg="#2a2a2a",
                         font=tkfont.Font(family="Courier New", size=30))
    img_label.pack()

    img_word_label = tk.Label(right, text="", bg="#111111", fg="#555", font=small_font)
    img_word_label.pack(pady=(4, 0))

    # Score breakdown panel
    score_frame = tk.Frame(right, bg="#0d0d0d",
                           highlightthickness=1, highlightbackground="#1e1e1e")
    score_frame.pack(fill="x", padx=14, pady=10)

    score_vars = {
        "total":      tk.StringVar(value=""),
        "sharpness":  tk.StringVar(value=""),
        "contrast":   tk.StringVar(value=""),
        "brightness": tk.StringVar(value=""),
        "resolution": tk.StringVar(value=""),
    }

    score_labels = [
        ("⭐ Score global",  "total",      "#00ff88"),
        ("◈  Netteté",       "sharpness",  "#aaaaff"),
        ("◈  Contraste",     "contrast",   "#aaaaff"),
        ("◈  Luminosité",    "brightness", "#aaaaff"),
        ("◈  Résolution",    "resolution", "#aaaaff"),
    ]

    for label_text, key, color in score_labels:
        row = tk.Frame(score_frame, bg="#0d0d0d")
        row.pack(fill="x", padx=10, pady=2)
        tk.Label(row, text=label_text, bg="#0d0d0d", fg="#555",
                 font=score_font, width=18, anchor="w").pack(side="left")
        tk.Label(row, textvariable=score_vars[key], bg="#0d0d0d",
                 fg=color, font=score_font).pack(side="left")

    loading_var = tk.StringVar(value="")
    tk.Label(right, textvariable=loading_var, bg="#111111",
             fg="#555", font=score_font).pack(pady=(0, 10))

    # ========================
    # FONCTIONS
    # ========================
    def clear_scores():
        for v in score_vars.values():
            v.set("")

    def show_best_image_async(word_key):
        """Lance le scoring dans un thread pour ne pas bloquer l'UI."""
        loading_var.set("⏳ Analyse des images en cours...")
        clear_scores()
        img_label.config(image="", text="─", fg="#2a2a2a")

        def run():
            path, details = get_best_image(word_key)

            def update_ui():
                loading_var.set("")
                if not path or not os.path.exists(path):
                    img_label.config(image="", text="Aucune image", fg="#333")
                    img_word_label.config(text="")
                    return
                try:
                    pil_img = Image.open(path).resize((300, 300), Image.LANCZOS)
                    photo = ImageTk.PhotoImage(pil_img)
                    current_image_ref["img"] = photo
                    img_label.config(image=photo, text="")
                    img_word_label.config(
                        text=f"{word_key}  ·  {os.path.basename(path)}"
                    )
                    # Affiche les scores
                    if details:
                        score_vars["total"].set(f"{details['total']} / 100")
                        score_vars["sharpness"].set(f"{details['sharpness']}")
                        score_vars["contrast"].set(f"{details['contrast']}")
                        score_vars["brightness"].set(f"{details['brightness']}")
                        score_vars["resolution"].set(f"{details['resolution']}")
                except Exception as e:
                    img_label.config(image="", text="Erreur image", fg="#ff4444")
                    print(f"Erreur image : {e}")

            root.after(0, update_ui)

        threading.Thread(target=run, daemon=True).start()

    def select_word(word):
        selected_var.set(word)
        entry_var.set(word)
        entry.icursor(tk.END)
        show_best_image_async(word)
        update_suggestions()

    def update_suggestions(*args):
        query = entry_var.get()
        suggestions = get_suggestions(query)
        for btn in suggestion_buttons:
            btn.pack_forget()
            btn.config(command=lambda: None)
        for i, word in enumerate(suggestions):
            suggestion_buttons[i].config(
                text=f"  {word}",
                command=lambda w=word: select_word(w)
            )
            suggestion_buttons[i].pack(fill="x", pady=3)
        exact = entry_var.get().lower().strip()
        if exact in WORDS and exact != selected_var.get():
            selected_var.set(exact)
            show_best_image_async(exact)

    entry_var.trace_add("write", update_suggestions)

    def on_enter(event=None):
        suggestions = get_suggestions(entry_var.get())
        if suggestions:
            select_word(suggestions[0])

    def on_tab(event=None):
        suggestions = get_suggestions(entry_var.get())
        if suggestions:
            select_word(suggestions[0])
        return "break"

    entry.bind("<Return>", on_enter)
    entry.bind("<Tab>", on_tab)

    # ========================
    # MICROPHONE
    # ========================
    def set_mic_idle():
        mic_btn.config(text="🎤", bg="#1a1a1a", fg="#00aaff")
        recording["active"] = False

    def set_mic_listening():
        mic_btn.config(text="⏺", bg="#00aaff", fg="#0d0d0d")

    def on_mic_click():
        if recording["active"]:
            return
        try:
            import speech_recognition as sr
        except ImportError:
            status_var.set("❌  pip install SpeechRecognition pyaudio")
            return

        recording["active"] = True
        root.after(0, set_mic_listening)
        root.after(0, lambda: status_var.set("🎤  Écoute en cours..."))

        def record():
            r = sr.Recognizer()
            try:
                with sr.Microphone() as source:
                    r.adjust_for_ambient_noise(source, duration=0.4)
                    audio = r.listen(source, timeout=6, phrase_time_limit=6)

                transcript = None
                for lang in ("ar-TN", "ar-SA", "fr-FR"):
                    try:
                        transcript = r.recognize_google(audio, language=lang)
                        print(f"[{lang}] → {transcript}")
                        break
                    except sr.UnknownValueError:
                        continue

                if transcript is None:
                    root.after(0, lambda: status_var.set("⚠  Mot non reconnu, réessaie."))
                    root.after(0, set_mic_idle)
                    return

                matched = match_voice_to_word(transcript)
                if matched:
                    root.after(0, lambda: status_var.set(f'✓  "{transcript}"  →  {matched}'))
                    root.after(0, lambda: select_word(matched))
                else:
                    root.after(0, lambda: status_var.set(f'⚠  "{transcript}" — aucun signe trouvé'))
                    root.after(0, lambda: entry_var.set(transcript))

            except sr.WaitTimeoutError:
                root.after(0, lambda: status_var.set("⚠  Aucun son détecté."))
            except Exception as e:
                root.after(0, lambda: status_var.set(f"Erreur : {e}"))
            finally:
                root.after(0, set_mic_idle)

        threading.Thread(target=record, daemon=True).start()

    mic_btn.config(command=on_mic_click)

    # ---- Footer ----
    tk.Frame(root, bg="#1e1e1e", height=1).pack(fill="x", padx=30, pady=(12, 0))
    tk.Label(root,
             text=f"{len(WORDS)} mots  ·  Sélection automatique de la meilleure image  ·  🎤 pour dicter",
             bg="#0d0d0d", fg="#2a2a2a", font=small_font).pack(pady=8)

    root.mainloop()


if __name__ == "__main__":
    launch_input_mode()