import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import pickle

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# ============================================================
# LOAD DATA + MODEL
# ============================================================

data = pd.read_csv("emails.csv")

# Make sure these columns exist
if "text" not in data.columns or "spam" not in data.columns:
    raise ValueError("emails.csv must contain 'text' and 'spam' columns.")

data["text"] = data["text"].fillna("").astype(str)
data["spam"] = data["spam"].astype(int)

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# ============================================================
# DATASET CLASSIFICATION
# ============================================================

# Use the same trained model + vectorizer to classify the
# emails in the dataset for the dashboard lists.
X_all = vectorizer.transform(data["text"])
y_actual = data["spam"]
y_pred = model.predict(X_all)

accuracy = accuracy_score(y_actual, y_pred)
precision = precision_score(y_actual, y_pred, zero_division=0)
recall = recall_score(y_actual, y_pred, zero_division=0)
f1 = f1_score(y_actual, y_pred, zero_division=0)
cm = confusion_matrix(y_actual, y_pred)

spam_data = data[data["spam"] == 1].copy()
not_spam_data = data[data["spam"] == 0].copy()


# ============================================================
# COLORS
# ============================================================

BG = "#050b2e"
SIDEBAR = "#07133d"
CARD = "#0b1745"
CARD2 = "#101d52"
WHITE = "#f5f7ff"
LIGHT = "#b9c7f5"
BLUE = "#22b8ff"
CYAN = "#32e0ff"
GREEN = "#29d9a5"
PURPLE = "#9b5cff"
PINK = "#ff3f81"
BORDER = "#243c82"


# ============================================================
# MAIN WINDOW
# ============================================================

root = tk.Tk()
root.title("Spam Email Detection - Machine Learning Dashboard")
root.geometry("1450x850")
root.minsize(1150, 700)
root.configure(bg=BG)


# ============================================================
# ROOT LAYOUT
# ============================================================

sidebar = tk.Frame(root, bg=SIDEBAR, width=230)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

content = tk.Frame(root, bg=BG)
content.pack(side="left", fill="both", expand=True)


# ============================================================
# SIDEBAR HEADER
# ============================================================

logo_frame = tk.Frame(sidebar, bg=SIDEBAR)
logo_frame.pack(fill="x", pady=(25, 10))

tk.Label(
    logo_frame,
    text="✉",
    font=("Segoe UI", 30),
    fg=CYAN,
    bg=SIDEBAR
).pack(side="left", padx=(20, 8))

tk.Label(
    logo_frame,
    text="Spam Email\nDetection",
    font=("Segoe UI", 13, "bold"),
    fg=WHITE,
    bg=SIDEBAR,
    justify="left"
).pack(side="left")

tk.Frame(sidebar, bg=BORDER, height=1).pack(
    fill="x", padx=20, pady=15
)


# ============================================================
# PAGE SYSTEM
# ============================================================

pages = {}
sidebar_buttons = {}


def set_active(name):
    for key, (frame, label) in sidebar_buttons.items():
        if key == name:
            frame.config(bg="#1c2e91")
            label.config(
                bg="#1c2e91",
                fg=WHITE,
                font=("Segoe UI", 11, "bold")
            )
        else:
            frame.config(bg=SIDEBAR)
            label.config(
                bg=SIDEBAR,
                fg=LIGHT,
                font=("Segoe UI", 11)
            )


def create_page(name):
    frame = tk.Frame(content, bg=BG)
    pages[name] = frame
    return frame


def show_page(name):
    for frame in pages.values():
        frame.pack_forget()

    pages[name].pack(fill="both", expand=True)
    set_active(name)


def create_sidebar_button(name, text):
    frame = tk.Frame(
        sidebar,
        bg=SIDEBAR,
        height=48,
        cursor="hand2"
    )
    frame.pack(fill="x", padx=15, pady=4)

    label = tk.Label(
        frame,
        text=text,
        font=("Segoe UI", 11),
        fg=LIGHT,
        bg=SIDEBAR,
        anchor="w",
        cursor="hand2"
    )
    label.pack(fill="both", padx=18)

    sidebar_buttons[name] = (frame, label)

    frame.bind("<Button-1>", lambda e: show_page(name))
    label.bind("<Button-1>", lambda e: show_page(name))

    return frame


# ============================================================
# SIDEBAR BUTTONS
# ============================================================

create_sidebar_button("dashboard", "⌂   Dashboard")
create_sidebar_button("analysis", "▥   Analysis")
create_sidebar_button("prediction", "✉   Prediction")
create_sidebar_button("dataset", "▣   Dataset")
create_sidebar_button("about", "ⓘ   About")


# ============================================================
# SIDEBAR BOTTOM CARD
# ============================================================

bottom_card = tk.Frame(
    sidebar,
    bg="#0d1b50",
    highlightbackground="#263d89",
    highlightthickness=1
)
bottom_card.pack(side="bottom", fill="x", padx=15, pady=20)

tk.Label(
    bottom_card,
    text="◉  Machine Learning",
    font=("Segoe UI", 10, "bold"),
    fg=PURPLE,
    bg="#0d1b50"
).pack(anchor="w", padx=15, pady=(12, 3))

tk.Label(
    bottom_card,
    text="Smarter Email.\nSafer Inbox.",
    font=("Segoe UI", 9),
    fg=LIGHT,
    bg="#0d1b50",
    justify="left"
).pack(anchor="w", padx=15, pady=(0, 12))


# ============================================================
# TOP BAR
# ============================================================

topbar = tk.Frame(content, bg=BG, height=65)
topbar.pack(fill="x")
topbar.pack_propagate(False)

tk.Label(
    topbar,
    text="Spam Email Detection",
    font=("Segoe UI", 11, "bold"),
    fg=LIGHT,
    bg=BG
).pack(side="left", padx=25)

tk.Label(
    topbar,
    text="●  Model Loaded",
    font=("Segoe UI", 9, "bold"),
    fg=GREEN,
    bg=CARD,
    padx=15,
    pady=7
).pack(side="right", padx=25, pady=15)


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

dashboard = create_page("dashboard")

dash_body = tk.Frame(dashboard, bg=BG)
dash_body.pack(fill="both", expand=True, padx=20, pady=10)

header = tk.Frame(dash_body, bg=BG)
header.pack(fill="x", pady=(5, 12))

tk.Label(
    header,
    text="✉",
    font=("Segoe UI", 38),
    fg=PURPLE,
    bg=BG
).pack(side="left", padx=(15, 15))

header_text = tk.Frame(header, bg=BG)
header_text.pack(side="left")

tk.Label(
    header_text,
    text="Spam Email Detection",
    font=("Segoe UI", 28, "bold"),
    fg=WHITE,
    bg=BG
).pack(anchor="w")

tk.Label(
    header_text,
    text="Machine Learning Based Email Classification",
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=BG
).pack(anchor="w")


# Summary cards
cards = tk.Frame(dash_body, bg=BG)
cards.pack(fill="x", padx=5)

for i in range(4):
    cards.columnconfigure(i, weight=1)


def summary_card(parent, title, value, subtitle, border_color):
    frame = tk.Frame(
        parent,
        bg=CARD,
        highlightbackground=border_color,
        highlightthickness=1
    )

    tk.Label(
        frame,
        text=title,
        font=("Segoe UI", 9, "bold"),
        fg=LIGHT,
        bg=CARD
    ).pack(anchor="w", padx=18, pady=(14, 2))

    tk.Label(
        frame,
        text=value,
        font=("Segoe UI", 22, "bold"),
        fg=WHITE,
        bg=CARD
    ).pack(anchor="w", padx=18)

    tk.Label(
        frame,
        text=subtitle,
        font=("Segoe UI", 8),
        fg=LIGHT,
        bg=CARD
    ).pack(anchor="w", padx=18, pady=(2, 14))

    return frame


summary_card(
    cards, "TOTAL EMAILS", f"{len(data):,}",
    "In Dataset", BLUE
).grid(row=0, column=0, sticky="ew", padx=5)

summary_card(
    cards, "NOT SPAM", f"{len(not_spam_data):,}",
    f"{len(not_spam_data)/len(data)*100:.2f}% of total", GREEN
).grid(row=0, column=1, sticky="ew", padx=5)

summary_card(
    cards, "SPAM EMAILS", f"{len(spam_data):,}",
    f"{len(spam_data)/len(data)*100:.2f}% of total", PINK
).grid(row=0, column=2, sticky="ew", padx=5)

summary_card(
    cards, "MODEL ACCURACY", f"{accuracy*100:.2f}%",
    "Logistic Regression", PURPLE
).grid(row=0, column=3, sticky="ew", padx=5)


# Dashboard lower area
dash_lower = tk.Frame(dash_body, bg=BG)
dash_lower.pack(fill="both", expand=True, pady=15)

dash_lower.columnconfigure(0, weight=3)
dash_lower.columnconfigure(1, weight=2)
dash_lower.rowconfigure(0, weight=1)


# Donut chart
chart_card = tk.Frame(
    dash_lower,
    bg=CARD,
    highlightbackground=BORDER,
    highlightthickness=1
)
chart_card.grid(row=0, column=0, sticky="nsew", padx=(5, 8))

tk.Label(
    chart_card,
    text="▥  Email Classification",
    font=("Segoe UI", 14, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=20, pady=(15, 5))

fig = Figure(figsize=(5.0, 3.1), dpi=100, facecolor=CARD)
ax = fig.add_subplot(111)
ax.set_facecolor(CARD)

wedges, _, _ = ax.pie(
    [len(not_spam_data), len(spam_data)],
    autopct="%1.2f%%",
    startangle=90,
    counterclock=False,
    wedgeprops=dict(width=0.38, edgecolor=CARD),
    textprops=dict(color=WHITE, fontsize=9)
)

ax.text(
    0, 0.07, f"{len(data):,}",
    ha="center", va="center",
    color=WHITE, fontsize=18, fontweight="bold"
)

ax.text(
    0, -0.16, "Total Emails",
    ha="center", va="center",
    color=LIGHT, fontsize=8
)

ax.set_title(
    "Spam vs Not Spam",
    color=WHITE,
    fontsize=11
)

ax.legend(
    wedges,
    [
        f"Not Spam   {len(not_spam_data):,}",
        f"Spam       {len(spam_data):,}"
    ],
    loc="center left",
    bbox_to_anchor=(1.0, 0.5),
    frameon=False,
    labelcolor=WHITE,
    fontsize=8
)

chart_canvas = FigureCanvasTkAgg(fig, master=chart_card)
chart_canvas.draw()
chart_canvas.get_tk_widget().pack(
    fill="both", expand=True, padx=5, pady=5
)


# Performance card
performance_card = tk.Frame(
    dash_lower,
    bg=CARD,
    highlightbackground=BORDER,
    highlightthickness=1
)
performance_card.grid(row=0, column=1, sticky="nsew", padx=(8, 5))

tk.Label(
    performance_card,
    text="◎  Model Performance",
    font=("Segoe UI", 14, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=20, pady=(15, 8))


def metric_bar(parent, name, value, bar_color):
    box = tk.Frame(parent, bg=CARD2)
    box.pack(fill="x", padx=18, pady=4)

    line = tk.Frame(box, bg=CARD2)
    line.pack(fill="x", padx=10, pady=(7, 3))

    tk.Label(
        line, text=name,
        font=("Segoe UI", 9),
        fg=LIGHT, bg=CARD2
    ).pack(side="left")

    tk.Label(
        line, text=f"{value*100:.2f}%",
        font=("Segoe UI", 9, "bold"),
        fg=WHITE, bg=CARD2
    ).pack(side="right")

    bar_bg = tk.Frame(box, bg="#17285e", height=8)
    bar_bg.pack(fill="x", padx=10, pady=(0, 9))

    bar = tk.Frame(bar_bg, bg=bar_color, height=8)
    bar.place(relx=0, rely=0, relwidth=min(max(value, 0), 1), relheight=1)


metric_bar(performance_card, "Accuracy", accuracy, BLUE)
metric_bar(performance_card, "Precision", precision, GREEN)
metric_bar(performance_card, "Recall", recall, PURPLE)
metric_bar(performance_card, "F1 Score", f1, PINK)

tk.Label(
    performance_card,
    text="▦  Confusion Matrix",
    font=("Segoe UI", 11, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=20, pady=(12, 5))

matrix_box = tk.Frame(performance_card, bg=CARD2)
matrix_box.pack(fill="x", padx=18, pady=(0, 10))

for r in range(3):
    matrix_box.rowconfigure(r, weight=1)

tk.Label(matrix_box, text="", bg=CARD2).grid(row=0, column=0, padx=5, pady=5)

tk.Label(
    matrix_box, text="Not Spam",
    font=("Segoe UI", 8, "bold"),
    fg=LIGHT, bg=CARD2
).grid(row=0, column=1, padx=6, pady=5)

tk.Label(
    matrix_box, text="Spam",
    font=("Segoe UI", 8, "bold"),
    fg=LIGHT, bg=CARD2
).grid(row=0, column=2, padx=6, pady=5)

tk.Label(
    matrix_box, text="Not Spam",
    font=("Segoe UI", 8),
    fg=LIGHT, bg=CARD2
).grid(row=1, column=0, padx=5, pady=4)

tk.Label(
    matrix_box, text=str(cm[0][0]),
    font=("Segoe UI", 10, "bold"),
    fg=GREEN, bg=CARD2
).grid(row=1, column=1, padx=6, pady=4)

tk.Label(
    matrix_box, text=str(cm[0][1]),
    font=("Segoe UI", 10, "bold"),
    fg=PINK, bg=CARD2
).grid(row=1, column=2, padx=6, pady=4)

tk.Label(
    matrix_box, text="Spam",
    font=("Segoe UI", 8),
    fg=LIGHT, bg=CARD2
).grid(row=2, column=0, padx=5, pady=4)

tk.Label(
    matrix_box, text=str(cm[1][0]),
    font=("Segoe UI", 10, "bold"),
    fg=PINK, bg=CARD2
).grid(row=2, column=1, padx=6, pady=4)

tk.Label(
    matrix_box, text=str(cm[1][1]),
    font=("Segoe UI", 10, "bold"),
    fg=GREEN, bg=CARD2
).grid(row=2, column=2, padx=6, pady=4)


# Dashboard quick prediction
quick_box = tk.Frame(
    dash_body,
    bg=CARD,
    highlightbackground=BLUE,
    highlightthickness=1
)
quick_box.pack(fill="x", padx=5, pady=(0, 5))

tk.Label(
    quick_box,
    text="✉  Test Any Email",
    font=("Segoe UI", 11, "bold"),
    fg=WHITE,
    bg=CARD
).pack(side="left", padx=(15, 8))

quick_entry = tk.Entry(
    quick_box,
    font=("Segoe UI", 10),
    bg=CARD2,
    fg=WHITE,
    insertbackground=WHITE,
    relief="flat"
)
quick_entry.pack(
    side="left",
    fill="x",
    expand=True,
    padx=8,
    pady=9,
    ipady=6
)

quick_result = tk.Label(
    quick_box,
    text="",
    font=("Segoe UI", 10, "bold"),
    bg=CARD
)
quick_result.pack(side="left", padx=8)


def quick_predict():
    email = quick_entry.get().strip()

    if not email:
        messagebox.showwarning(
            "No Email",
            "Please enter an email message."
        )
        return

    vec = vectorizer.transform([email])
    result = int(model.predict(vec)[0])

    if result == 1:
        quick_result.config(text="🔴 SPAM EMAIL", fg=PINK)
    else:
        quick_result.config(text="🟢 NOT SPAM", fg=GREEN)


tk.Button(
    quick_box,
    text="PREDICT",
    command=quick_predict,
    font=("Segoe UI", 9, "bold"),
    bg=BLUE,
    fg=WHITE,
    activebackground=PURPLE,
    activeforeground=WHITE,
    relief="flat",
    padx=16,
    pady=7,
    cursor="hand2"
).pack(side="right", padx=15, pady=6)


# ============================================================
# PAGE 2: ANALYSIS
# ============================================================

analysis_page = create_page("analysis")

tk.Label(
    analysis_page,
    text="▥  Analysis",
    font=("Segoe UI", 27, "bold"),
    fg=WHITE,
    bg=BG
).pack(anchor="w", padx=30, pady=(25, 5))

tk.Label(
    analysis_page,
    text="Dataset statistics and machine learning model performance",
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=BG
).pack(anchor="w", padx=32, pady=(0, 18))

analysis_cards = tk.Frame(analysis_page, bg=BG)
analysis_cards.pack(fill="x", padx=25)

analysis_cards.columnconfigure(0, weight=1)
analysis_cards.columnconfigure(1, weight=1)
analysis_cards.columnconfigure(2, weight=1)

summary_card(
    analysis_cards,
    "TOTAL EMAILS",
    f"{len(data):,}",
    "Records", BLUE
).grid(row=0, column=0, sticky="ew", padx=6)

summary_card(
    analysis_cards,
    "NOT SPAM",
    f"{len(not_spam_data):,}",
    f"{len(not_spam_data)/len(data)*100:.2f}%", GREEN
).grid(row=0, column=1, sticky="ew", padx=6)

summary_card(
    analysis_cards,
    "SPAM",
    f"{len(spam_data):,}",
    f"{len(spam_data)/len(data)*100:.2f}%", PINK
).grid(row=0, column=2, sticky="ew", padx=6)

analysis_model = tk.Frame(
    analysis_page,
    bg=CARD,
    highlightbackground=BORDER,
    highlightthickness=1
)
analysis_model.pack(fill="x", padx=31, pady=25)

tk.Label(
    analysis_model,
    text="Model Performance",
    font=("Segoe UI", 15, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=20, pady=(18, 8))

for name, value in [
    ("Accuracy", accuracy),
    ("Precision", precision),
    ("Recall", recall),
    ("F1 Score", f1)
]:
    row = tk.Frame(analysis_model, bg=CARD2)
    row.pack(fill="x", padx=20, pady=4)

    tk.Label(
        row, text=name,
        font=("Segoe UI", 10),
        fg=LIGHT, bg=CARD2
    ).pack(side="left", padx=15, pady=10)

    tk.Label(
        row, text=f"{value*100:.2f}%",
        font=("Segoe UI", 10, "bold"),
        fg=WHITE, bg=CARD2
    ).pack(side="right", padx=15)


# ============================================================
# PAGE 3: PREDICTION
# ============================================================

prediction_page = create_page("prediction")

tk.Label(
    prediction_page,
    text="✉  Email Prediction",
    font=("Segoe UI", 27, "bold"),
    fg=WHITE,
    bg=BG
).pack(anchor="w", padx=30, pady=(25, 5))

tk.Label(
    prediction_page,
    text="Enter any email message and classify it using the trained model.",
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=BG
).pack(anchor="w", padx=32, pady=(0, 18))

prediction_card = tk.Frame(
    prediction_page,
    bg=CARD,
    highlightbackground=BLUE,
    highlightthickness=1
)
prediction_card.pack(fill="x", padx=30, pady=5)

tk.Label(
    prediction_card,
    text="Test Any Email",
    font=("Segoe UI", 16, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=25, pady=(25, 8))

tk.Label(
    prediction_card,
    text="Paste or type the complete email message:",
    font=("Segoe UI", 10),
    fg=LIGHT,
    bg=CARD
).pack(anchor="w", padx=25)

prediction_text = tk.Text(
    prediction_card,
    height=10,
    font=("Segoe UI", 11),
    bg=CARD2,
    fg=WHITE,
    insertbackground=WHITE,
    relief="flat",
    wrap="word"
)
prediction_text.pack(fill="x", padx=25, pady=20)

prediction_result = tk.Label(
    prediction_card,
    text="",
    font=("Segoe UI", 18, "bold"),
    bg=CARD
)
prediction_result.pack(pady=8)


def predict_from_page():
    email = prediction_text.get("1.0", "end").strip()

    if not email:
        messagebox.showwarning(
            "Empty Email",
            "Please enter an email message."
        )
        return

    vec = vectorizer.transform([email])
    result = int(model.predict(vec)[0])

    if result == 1:
        prediction_result.config(
            text="🔴  SPAM EMAIL",
            fg=PINK
        )
    else:
        prediction_result.config(
            text="🟢  NOT SPAM",
            fg=GREEN
        )


tk.Button(
    prediction_card,
    text="PREDICT EMAIL",
    command=predict_from_page,
    font=("Segoe UI", 10, "bold"),
    bg=BLUE,
    fg=WHITE,
    activebackground=PURPLE,
    activeforeground=WHITE,
    relief="flat",
    padx=35,
    pady=10,
    cursor="hand2"
).pack(pady=(0, 25))


# ============================================================
# PAGE 4: DATASET
# ============================================================

dataset_page = create_page("dataset")

tk.Label(
    dataset_page,
    text="▣  Email Dataset",
    font=("Segoe UI", 27, "bold"),
    fg=WHITE,
    bg=BG
).pack(anchor="w", padx=30, pady=(25, 5))

tk.Label(
    dataset_page,
    text=f"All {len(data):,} emails are separated into two lists below.",
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=BG
).pack(anchor="w", padx=32, pady=(0, 12))


dataset_counts = tk.Frame(dataset_page, bg=BG)
dataset_counts.pack(fill="x", padx=25)

summary_card(
    dataset_counts,
    "🔴 SPAM EMAILS",
    f"{len(spam_data):,}",
    "Spam messages", PINK
).pack(side="left", fill="x", expand=True, padx=6)

summary_card(
    dataset_counts,
    "🟢 NOT SPAM EMAILS",
    f"{len(not_spam_data):,}",
    "Normal messages", GREEN
).pack(side="left", fill="x", expand=True, padx=6)


lists_frame = tk.Frame(dataset_page, bg=BG)
lists_frame.pack(fill="both", expand=True, padx=25, pady=12)

lists_frame.columnconfigure(0, weight=1)
lists_frame.columnconfigure(1, weight=1)
lists_frame.rowconfigure(0, weight=1)


def create_email_list(parent, title, count, records, title_color):
    card = tk.Frame(
        parent,
        bg=CARD,
        highlightbackground=title_color,
        highlightthickness=1
    )

    tk.Label(
        card,
        text=f"{title}  ({count:,})",
        font=("Segoe UI", 13, "bold"),
        fg=title_color,
        bg=CARD
    ).pack(anchor="w", padx=15, pady=(12, 7))

    inner = tk.Frame(card, bg=CARD)
    inner.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    scrollbar = ttk.Scrollbar(inner, orient="vertical")
    scrollbar.pack(side="right", fill="y")

    listbox = tk.Listbox(
        inner,
        bg=CARD2,
        fg=WHITE,
        selectbackground="#263f91",
        selectforeground=WHITE,
        font=("Segoe UI", 9),
        relief="flat",
        borderwidth=0,
        activestyle="none",
        yscrollcommand=scrollbar.set
    )
    listbox.pack(side="left", fill="both", expand=True)

    scrollbar.config(command=listbox.yview)

    for i, email in enumerate(records, start=1):
        listbox.insert("end", f"{i}. {email}")

    return card


spam_list_card = create_email_list(
    lists_frame,
    "🔴 SPAM EMAILS",
    len(spam_data),
    spam_data["text"].tolist(),
    PINK
)
spam_list_card.grid(
    row=0, column=0, sticky="nsew", padx=(0, 7)
)

not_spam_list_card = create_email_list(
    lists_frame,
    "🟢 NOT SPAM EMAILS",
    len(not_spam_data),
    not_spam_data["text"].tolist(),
    GREEN
)
not_spam_list_card.grid(
    row=0, column=1, sticky="nsew", padx=(7, 0)
)


# ============================================================
# PAGE 5: ABOUT
# ============================================================

about_page = create_page("about")

tk.Label(
    about_page,
    text="ⓘ  About Project",
    font=("Segoe UI", 27, "bold"),
    fg=WHITE,
    bg=BG
).pack(anchor="w", padx=30, pady=(25, 5))

tk.Label(
    about_page,
    text="Spam Email Detection - Machine Learning Mini Project",
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=BG
).pack(anchor="w", padx=32, pady=(0, 18))

about_card = tk.Frame(
    about_page,
    bg=CARD,
    highlightbackground=PURPLE,
    highlightthickness=1
)
about_card.pack(fill="x", padx=30, pady=10)

tk.Label(
    about_card,
    text="Spam Email Detection",
    font=("Segoe UI", 22, "bold"),
    fg=WHITE,
    bg=CARD
).pack(anchor="w", padx=25, pady=(25, 8))

tk.Label(
    about_card,
    text="Machine Learning Based Email Classification",
    font=("Segoe UI", 12),
    fg=LIGHT,
    bg=CARD
).pack(anchor="w", padx=25)

description = (
    "This project classifies email messages into SPAM and NOT SPAM "
    "using Machine Learning.\n\n"
    "TF-IDF Vectorization converts email text into numerical features, "
    "and Logistic Regression is used as the classification algorithm.\n\n"
    "The dashboard provides dataset analysis, model performance, "
    "separate spam and non-spam email lists, and live prediction "
    "for new emails."
)

tk.Label(
    about_card,
    text=description,
    font=("Segoe UI", 11),
    fg=LIGHT,
    bg=CARD,
    justify="left",
    wraplength=950
).pack(anchor="w", padx=25, pady=(20, 25))


# Project details
details = tk.Frame(about_page, bg=CARD)
details.pack(fill="x", padx=30, pady=15)

for name, value in [
    ("Dataset", f"{len(data):,} Emails"),
    ("Algorithm", "Logistic Regression"),
    ("Feature Extraction", "TF-IDF Vectorizer"),
    ("Spam Emails", f"{len(spam_data):,}"),
    ("Not Spam Emails", f"{len(not_spam_data):,}"),
    ("Model Accuracy", f"{accuracy*100:.2f}%")
]:
    row = tk.Frame(details, bg=CARD2)
    row.pack(fill="x", padx=20, pady=4)

    tk.Label(
        row, text=name,
        font=("Segoe UI", 10),
        fg=LIGHT, bg=CARD2
    ).pack(side="left", padx=15, pady=8)

    tk.Label(
        row, text=value,
        font=("Segoe UI", 10, "bold"),
        fg=WHITE, bg=CARD2
    ).pack(side="right", padx=15)


# ============================================================
# START ON DASHBOARD
# ============================================================

show_page("dashboard")

# IMPORTANT:
# There is ONLY ONE mainloop, and it must be at the very end.
root.mainloop()
