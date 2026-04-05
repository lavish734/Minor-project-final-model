

# #THIS IS MAIN FILE

# import io
# import pickle
# from pathlib import Path
# from typing import Optional, Tuple

# import cv2
# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image

# # ── TensorFlow (optional) ──────────────────────────────────────────────────────
# try:
#     import tensorflow as tf
#     TF_OK = True
# except Exception:
#     tf = None
#     TF_OK = False

# # ── ReportLab (optional PDF export) ───────────────────────────────────────────
# try:
#     from reportlab.lib.pagesizes import A4
#     from reportlab.pdfgen import canvas
#     REPORTLAB_OK = True
# except Exception:
#     REPORTLAB_OK = False


# # ─────────────────────────────────────────────────────────────────────────────
# # CONFIGURATION
# # ─────────────────────────────────────────────────────────────────────────────
# PKL_MODEL_PATH  = "model/fingerprint_blood_group_hog_rf.pkl"
# PKL_IMG_SIZE    = (128, 128)

# H5_MODEL_PATH   = "model/fingerprint_blood_group.h5"
# H5_IMG_SIZE     = (96, 96)
# H5_CHANNELS     = 1

# CLASS_NAMES     = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]
# APP_TITLE       = "Fingerprint Blood Group Detection"

# DEMO_USERNAME   = "admin"
# DEMO_PASSWORD   = "admin123"


# # ─────────────────────────────────────────────────────────────────────────────
# # PAGE CONFIG
# # ─────────────────────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title=APP_TITLE,
#     page_icon="🩸",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ─────────────────────────────────────────────────────────────────────────────
# # ✨ PURPLE GALAXY + GOLD GLASSMORPHISM CSS
# # ─────────────────────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700;900&family=Raleway:wght@300;400;500;600;700&display=swap');

# /* ── CSS VARIABLES ── */
# :root {
#     --gold:        #f0c040;
#     --gold-light:  #fde68a;
#     --gold-dark:   #b8860b;
#     --gold-glow:   rgba(240, 192, 64, 0.35);
#     --purple-deep: #0d0618;
#     --purple-mid:  #1a0533;
#     --purple-1:    #6d28d9;
#     --purple-2:    #7c3aed;
#     --purple-3:    #8b5cf6;
#     --glass-bg:    rgba(109, 40, 217, 0.08);
#     --glass-border:rgba(240, 192, 64, 0.18);
#     --text-primary:#f8f0ff;
#     --text-muted:  rgba(248, 240, 255, 0.60);
# }

# /* ── GLOBAL BACKGROUND — deep galaxy ── */
# .stApp {
#     background:
#         radial-gradient(ellipse at 15% 20%, rgba(109,40,217,0.28) 0%, transparent 55%),
#         radial-gradient(ellipse at 85% 75%, rgba(124,58,237,0.22) 0%, transparent 55%),
#         radial-gradient(ellipse at 50% 50%, rgba(139,92,246,0.10) 0%, transparent 70%),
#         linear-gradient(160deg, #0d0618 0%, #110826 40%, #0a0415 100%);
#     font-family: 'Raleway', sans-serif;
#     color: var(--text-primary);
# }

# /* Starfield overlay */
# .stApp::before {
#     content: '';
#     position: fixed;
#     inset: 0;
#     background-image:
#         radial-gradient(1px 1px at 10% 15%, rgba(255,255,255,0.55) 0%, transparent 100%),
#         radial-gradient(1px 1px at 25% 60%, rgba(255,255,255,0.40) 0%, transparent 100%),
#         radial-gradient(1px 1px at 40% 30%, rgba(240,192,64,0.45) 0%, transparent 100%),
#         radial-gradient(1px 1px at 55% 80%, rgba(255,255,255,0.35) 0%, transparent 100%),
#         radial-gradient(1px 1px at 70% 20%, rgba(255,255,255,0.50) 0%, transparent 100%),
#         radial-gradient(1px 1px at 80% 55%, rgba(240,192,64,0.40) 0%, transparent 100%),
#         radial-gradient(1px 1px at 92% 40%, rgba(255,255,255,0.45) 0%, transparent 100%),
#         radial-gradient(1.5px 1.5px at 33% 90%, rgba(240,192,64,0.30) 0%, transparent 100%),
#         radial-gradient(1px 1px at 60% 10%, rgba(255,255,255,0.35) 0%, transparent 100%),
#         radial-gradient(1px 1px at 88% 85%, rgba(255,255,255,0.40) 0%, transparent 100%);
#     pointer-events: none;
#     z-index: 0;
# }

# .main .block-container {
#     padding-top: 1.4rem;
#     padding-bottom: 2rem;
#     max-width: 1380px;
#     position: relative;
#     z-index: 1;
# }

# /* ── HERO BANNER ── */
# .hero {
#     position: relative;
#     overflow: hidden;
#     background: linear-gradient(135deg,
#         rgba(109,40,217,0.75) 0%,
#         rgba(76,19,153,0.85) 40%,
#         rgba(30,10,60,0.90) 100%);
#     border: 1px solid var(--glass-border);
#     border-radius: 28px;
#     padding: 36px 40px;
#     color: var(--text-primary);
#     box-shadow:
#         0 0 0 1px rgba(240,192,64,0.10),
#         0 20px 60px rgba(0,0,0,0.50),
#         0 0 80px rgba(109,40,217,0.30),
#         inset 0 1px 0 rgba(240,192,64,0.20);
#     margin-bottom: 24px;
#     backdrop-filter: blur(16px);
# }

# .hero::before {
#     content: '';
#     position: absolute;
#     top: 0; left: 0; right: 0;
#     height: 2px;
#     background: linear-gradient(90deg,
#         transparent 0%,
#         var(--gold-dark) 20%,
#         var(--gold) 50%,
#         var(--gold-dark) 80%,
#         transparent 100%);
#     border-radius: 28px 28px 0 0;
# }

# .hero::after {
#     content: '';
#     position: absolute;
#     top: -40px; right: -40px;
#     width: 200px; height: 200px;
#     background: radial-gradient(circle, rgba(240,192,64,0.15) 0%, transparent 70%);
#     border-radius: 50%;
#     pointer-events: none;
# }

# .hero h1 {
#     margin: 0;
#     font-family: 'Cinzel', serif;
#     font-size: 2.1rem;
#     font-weight: 700;
#     letter-spacing: 0.04em;
#     background: linear-gradient(135deg, var(--gold-light) 0%, var(--gold) 50%, #fff8dc 100%);
#     -webkit-background-clip: text;
#     -webkit-text-fill-color: transparent;
#     background-clip: text;
#     filter: drop-shadow(0 0 18px var(--gold-glow));
# }

# .hero p {
#     margin-top: 10px;
#     margin-bottom: 0;
#     font-size: 1rem;
#     color: rgba(248,240,255,0.80);
#     letter-spacing: 0.02em;
# }

# /* ── GLASS CARDS ── */
# .glass-card {
#     position: relative;
#     background: linear-gradient(135deg,
#         rgba(109,40,217,0.12) 0%,
#         rgba(76,29,149,0.08) 100%);
#     border: 1px solid var(--glass-border);
#     border-radius: 24px;
#     padding: 22px 24px;
#     box-shadow:
#         0 8px 32px rgba(0,0,0,0.35),
#         0 0 0 1px rgba(240,192,64,0.06),
#         inset 0 1px 0 rgba(240,192,64,0.12),
#         inset 0 -1px 0 rgba(109,40,217,0.15);
#     backdrop-filter: blur(12px);
#     margin-bottom: 20px;
#     overflow: hidden;
#     transition: box-shadow 0.3s ease, border-color 0.3s ease;
# }

# .glass-card::before {
#     content: '';
#     position: absolute;
#     top: 0; left: 0; right: 0;
#     height: 1px;
#     background: linear-gradient(90deg, transparent, rgba(240,192,64,0.40), transparent);
# }

# .glass-card:hover {
#     border-color: rgba(240,192,64,0.30);
#     box-shadow:
#         0 12px 40px rgba(0,0,0,0.40),
#         0 0 30px rgba(240,192,64,0.08),
#         inset 0 1px 0 rgba(240,192,64,0.18);
# }

# /* ── LOGIN CARD ── */
# .login-card {
#     max-width: 460px;
#     margin: 60px auto 0;
#     position: relative;
#     background: linear-gradient(160deg, rgba(109,40,217,0.18) 0%, rgba(30,10,60,0.60) 100%);
#     border: 1px solid rgba(240,192,64,0.25);
#     border-radius: 28px;
#     padding: 36px 32px;
#     box-shadow:
#         0 0 0 1px rgba(240,192,64,0.08),
#         0 24px 64px rgba(0,0,0,0.55),
#         0 0 60px rgba(109,40,217,0.25),
#         inset 0 1px 0 rgba(240,192,64,0.20);
#     backdrop-filter: blur(20px);
#     overflow: hidden;
# }

# .login-card::before {
#     content: '';
#     position: absolute;
#     top: 0; left: 0; right: 0;
#     height: 2px;
#     background: linear-gradient(90deg, transparent, var(--gold-dark), var(--gold), var(--gold-dark), transparent);
# }

# .login-title {
#     text-align: center;
#     font-family: 'Cinzel', serif;
#     font-size: 1.75rem;
#     font-weight: 700;
#     margin-bottom: 8px;
#     letter-spacing: 0.05em;
#     background: linear-gradient(135deg, var(--gold-light), var(--gold));
#     -webkit-background-clip: text;
#     -webkit-text-fill-color: transparent;
#     background-clip: text;
#     filter: drop-shadow(0 0 12px var(--gold-glow));
# }

# .login-sub {
#     text-align: center;
#     color: var(--text-muted);
#     margin-bottom: 22px;
#     font-size: 0.92rem;
#     letter-spacing: 0.03em;
# }

# /* ── METRICS ── */
# div[data-testid="stMetric"] {
#     background: linear-gradient(135deg,
#         rgba(109,40,217,0.15) 0%,
#         rgba(240,192,64,0.05) 100%);
#     border: 1px solid rgba(240,192,64,0.20);
#     border-radius: 20px;
#     padding: 16px 18px;
#     box-shadow: 0 4px 20px rgba(0,0,0,0.30), inset 0 1px 0 rgba(240,192,64,0.15);
#     transition: transform 0.2s ease, box-shadow 0.2s ease;
# }

# div[data-testid="stMetric"]:hover {
#     transform: translateY(-2px);
#     box-shadow: 0 8px 28px rgba(0,0,0,0.35), 0 0 20px rgba(240,192,64,0.12);
# }

# div[data-testid="stMetricLabel"] {
#     color: var(--gold) !important;
#     font-family: 'Raleway', sans-serif;
#     font-weight: 600;
#     font-size: 0.80rem;
#     letter-spacing: 0.10em;
#     text-transform: uppercase;
# }

# div[data-testid="stMetricValue"] {
#     font-family: 'Cinzel', serif !important;
#     font-size: 1.8rem !important;
#     font-weight: 700 !important;
#     background: linear-gradient(135deg, var(--gold-light), var(--gold)) !important;
#     -webkit-background-clip: text !important;
#     -webkit-text-fill-color: transparent !important;
#     background-clip: text !important;
# }

# /* ── BUTTONS ── */
# .stButton > button {
#     background: linear-gradient(135deg, var(--gold-dark) 0%, var(--gold) 50%, #ffd700 100%) !important;
#     color: #1a0533 !important;
#     border: none !important;
#     border-radius: 14px !important;
#     font-family: 'Raleway', sans-serif !important;
#     font-weight: 700 !important;
#     font-size: 0.95rem !important;
#     letter-spacing: 0.06em !important;
#     text-transform: uppercase !important;
#     padding: 0.6rem 1.4rem !important;
#     box-shadow: 0 4px 20px rgba(240,192,64,0.35) !important;
#     transition: all 0.25s ease !important;
# }

# .stButton > button:hover {
#     background: linear-gradient(135deg, var(--gold) 0%, var(--gold-light) 100%) !important;
#     box-shadow: 0 6px 28px rgba(240,192,64,0.50), 0 0 40px rgba(240,192,64,0.20) !important;
#     transform: translateY(-1px) !important;
# }

# /* ── DOWNLOAD BUTTON ── */
# .stDownloadButton > button {
#     background: linear-gradient(135deg, rgba(109,40,217,0.6), rgba(76,19,153,0.8)) !important;
#     color: var(--gold-light) !important;
#     border: 1px solid rgba(240,192,64,0.35) !important;
#     border-radius: 14px !important;
#     font-family: 'Raleway', sans-serif !important;
#     font-weight: 600 !important;
#     letter-spacing: 0.05em !important;
#     transition: all 0.25s ease !important;
# }

# .stDownloadButton > button:hover {
#     border-color: var(--gold) !important;
#     box-shadow: 0 6px 28px rgba(240,192,64,0.25) !important;
#     transform: translateY(-1px) !important;
# }

# /* ── INPUTS ── */
# .stTextInput > div > div > input {
#     background: rgba(109,40,217,0.12) !important;
#     border: 1px solid rgba(240,192,64,0.22) !important;
#     border-radius: 12px !important;
#     color: var(--text-primary) !important;
#     font-family: 'Raleway', sans-serif !important;
#     transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
# }

# .stTextInput > div > div > input:focus {
#     border-color: var(--gold) !important;
#     box-shadow: 0 0 0 3px rgba(240,192,64,0.15) !important;
# }

# .stTextInput > label {
#     color: var(--gold-light) !important;
#     font-family: 'Raleway', sans-serif !important;
#     font-weight: 600 !important;
#     font-size: 0.85rem !important;
#     letter-spacing: 0.06em !important;
#     text-transform: uppercase !important;
# }

# /* ── FILE UPLOADER ── */
# [data-testid="stFileUploader"] {
#     background: linear-gradient(135deg, rgba(109,40,217,0.10) 0%, rgba(240,192,64,0.04) 100%) !important;
#     border: 2px dashed rgba(240,192,64,0.28) !important;
#     border-radius: 18px !important;
#     transition: border-color 0.25s ease !important;
# }

# [data-testid="stFileUploader"]:hover {
#     border-color: rgba(240,192,64,0.55) !important;
#     background: rgba(109,40,217,0.15) !important;
# }

# /* ── SIDEBAR ── */
# [data-testid="stSidebar"] {
#     background: linear-gradient(180deg, rgba(13,6,24,0.97) 0%, rgba(26,5,51,0.97) 100%) !important;
#     border-right: 1px solid rgba(240,192,64,0.15) !important;
# }

# [data-testid="stSidebar"] p,
# [data-testid="stSidebar"] span,
# [data-testid="stSidebar"] label {
#     color: var(--text-primary) !important;
#     font-family: 'Raleway', sans-serif !important;
# }

# [data-testid="stSidebar"] h1,
# [data-testid="stSidebar"] h2,
# [data-testid="stSidebar"] h3 {
#     font-family: 'Cinzel', serif !important;
#     color: var(--gold) !important;
#     letter-spacing: 0.05em !important;
# }

# /* ── DATAFRAME ── */
# [data-testid="stDataFrame"] {
#     border: 1px solid rgba(240,192,64,0.18) !important;
#     border-radius: 16px !important;
#     overflow: hidden !important;
# }

# /* ── HEADINGS ── */
# h1, h2, h3 { font-family: 'Cinzel', serif !important; letter-spacing: 0.04em !important; }
# h2, h3     { color: var(--gold-light) !important; }

# /* ── ALERTS ── */
# .stSuccess {
#     background: rgba(109,40,217,0.18) !important;
#     border: 1px solid rgba(240,192,64,0.25) !important;
#     border-radius: 14px !important;
# }
# .stError {
#     background: rgba(180,30,60,0.18) !important;
#     border: 1px solid rgba(255,80,100,0.30) !important;
#     border-radius: 14px !important;
# }
# .stWarning {
#     background: rgba(180,120,0,0.18) !important;
#     border: 1px solid rgba(240,192,64,0.30) !important;
#     border-radius: 14px !important;
# }

# /* ── DIVIDER ── */
# hr { border-color: rgba(240,192,64,0.18) !important; }

# /* ── FOOTER NOTE ── */
# .footer-note {
#     font-size: 0.88rem;
#     color: var(--text-muted);
#     font-style: italic;
#     letter-spacing: 0.02em;
# }

# /* ── SCROLLBAR ── */
# ::-webkit-scrollbar { width: 6px; }
# ::-webkit-scrollbar-track { background: rgba(13,6,24,0.8); }
# ::-webkit-scrollbar-thumb {
#     background: linear-gradient(180deg, var(--gold-dark), var(--purple-2));
#     border-radius: 3px;
# }
# ::-webkit-scrollbar-thumb:hover { background: var(--gold); }

# /* ── CODE ── */
# code {
#     background: rgba(109,40,217,0.20) !important;
#     border: 1px solid rgba(240,192,64,0.15) !important;
#     border-radius: 8px !important;
#     color: var(--gold-light) !important;
# }

# /* ── CAPTION ── */
# .stCaption, small {
#     color: var(--text-muted) !important;
#     font-family: 'Raleway', sans-serif !important;
# }
# </style>
# """, unsafe_allow_html=True)


# # ─────────────────────────────────────────────────────────────────────────────
# # SESSION STATE
# # ─────────────────────────────────────────────────────────────────────────────
# for key, default in [
#     ("logged_in", False),
#     ("prediction_done", False),
#     ("last_result", None),
# ]:
#     if key not in st.session_state:
#         st.session_state[key] = default


# # ─────────────────────────────────────────────────────────────────────────────
# # MODEL LOADERS
# # ─────────────────────────────────────────────────────────────────────────────

# @st.cache_resource
# def load_pkl_model():
#     path = Path(PKL_MODEL_PATH)
#     if not path.exists():
#         raise FileNotFoundError(
#             f"PKL model not found at: {PKL_MODEL_PATH}\n"
#             "Copy fingerprint_blood_group_hog_rf.pkl into your model/ folder."
#         )
#     with open(path, "rb") as f:
#         data = pickle.load(f)
#     return data["model"], data["label_encoder"]


# @st.cache_resource
# def load_h5_model():
#     if not TF_OK:
#         raise ImportError("TensorFlow not installed. Run: pip install tensorflow")
#     path = Path(H5_MODEL_PATH)
#     if not path.exists():
#         raise FileNotFoundError(f"H5 model not found at: {H5_MODEL_PATH}")
#     return tf.keras.models.load_model(str(path))


# # ─────────────────────────────────────────────────────────────────────────────
# # PREDICTION
# # ─────────────────────────────────────────────────────────────────────────────

# def predict_with_pkl(pil_image: Image.Image):
#     clf, le = load_pkl_model()
#     img  = np.array(pil_image.convert("L"))
#     img  = cv2.resize(img, PKL_IMG_SIZE)
#     hog  = cv2.HOGDescriptor(PKL_IMG_SIZE, (16,16), (8,8), (8,8), 9)
#     feat = hog.compute(img).flatten().reshape(1, -1)
#     pred_enc    = clf.predict(feat)[0]
#     proba       = clf.predict_proba(feat)[0]
#     blood_group = le.inverse_transform([pred_enc])[0]
#     confidence  = float(proba[pred_enc]) * 100.0
#     class_proba = np.zeros(len(CLASS_NAMES))
#     for i, cls in enumerate(le.classes_):
#         if cls in CLASS_NAMES:
#             class_proba[CLASS_NAMES.index(cls)] = proba[i]
#     preview = pil_image.convert("L").resize(PKL_IMG_SIZE)
#     return blood_group, confidence, class_proba, preview


# def predict_with_h5(pil_image: Image.Image):
#     model = load_h5_model()
#     if H5_CHANNELS == 1:
#         img = np.array(pil_image.convert("L").resize(H5_IMG_SIZE), dtype=np.float32) / 255.0
#         img = img[..., np.newaxis]
#     else:
#         img = np.array(pil_image.convert("RGB").resize(H5_IMG_SIZE), dtype=np.float32) / 255.0
#     inp   = np.expand_dims(img, axis=0)
#     preds = model.predict(inp, verbose=0)[0]
#     pred_idx    = int(np.argmax(preds))
#     blood_group = CLASS_NAMES[pred_idx]
#     confidence  = float(preds[pred_idx]) * 100.0
#     preview = pil_image.convert("L").resize(H5_IMG_SIZE)
#     return blood_group, confidence, preds, preview


# def predict_blood_group(pil_image: Image.Image, use_h5: bool):
#     return predict_with_h5(pil_image) if use_h5 else predict_with_pkl(pil_image)


# # ─────────────────────────────────────────────────────────────────────────────
# # UTILITIES
# # ─────────────────────────────────────────────────────────────────────────────

# def confidence_label(c: float) -> str:
#     if c >= 90: return "High ✦"
#     if c >= 70: return "Moderate"
#     return "Low"


# def create_pdf_report(filename, pred_class, confidence, prob_df) -> bytes:
#     if not REPORTLAB_OK:
#         raise ImportError("reportlab not installed. Run: pip install reportlab")
#     buf = io.BytesIO()
#     c   = canvas.Canvas(buf, pagesize=A4)
#     _, height = A4
#     y = height - 50
#     c.setFont("Helvetica-Bold", 16)
#     c.drawString(50, y, "Fingerprint Blood Group Detection — Report")
#     y -= 32; c.setFont("Helvetica", 11)
#     for label, val in [("File Name", filename), ("Predicted Blood Group", pred_class),
#                         ("Confidence", f"{confidence:.2f}%"),
#                         ("Confidence Level", confidence_label(confidence))]:
#         c.drawString(50, y, f"{label}: {val}"); y -= 20
#     y -= 10; c.setFont("Helvetica-Bold", 12)
#     c.drawString(50, y, "Class Probabilities"); y -= 22
#     c.setFont("Helvetica", 10)
#     for _, row in prob_df.iterrows():
#         c.drawString(60, y, f"  {row['Blood Group']}: {row['Probability (%)']:.2f}%"); y -= 16
#         if y < 80: c.showPage(); y = height - 50; c.setFont("Helvetica", 10)
#     y -= 20; c.setFont("Helvetica-Oblique", 9)
#     c.drawString(50, y, "Academic/demo use only. Confirm with laboratory testing.")
#     c.save(); buf.seek(0)
#     return buf.getvalue()


# # ─────────────────────────────────────────────────────────────────────────────
# # LOGIN PAGE
# # ─────────────────────────────────────────────────────────────────────────────

# def show_login():
#     st.markdown("""
#     <div class="login-card">
#         <div class="login-title">🩸 Blood Group Detection</div>
#         <div class="login-sub">Enter your credentials to access the dashboard</div>
#     </div>
#     """, unsafe_allow_html=True)

#     _, c2, _ = st.columns([1, 1.1, 1])
#     with c2:
#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         username = st.text_input("Username")
#         password = st.text_input("Password", type="password")
#         if st.button("✦  Enter Dashboard", use_container_width=True):
#             if username == DEMO_USERNAME and password == DEMO_PASSWORD:
#                 st.session_state.logged_in = True
#                 st.rerun()
#             else:
#                 st.error("⚠ Invalid username or password.")
#         st.caption("Demo credentials: admin / admin123")
#         st.markdown("</div>", unsafe_allow_html=True)


# # ─────────────────────────────────────────────────────────────────────────────
# # MAIN DASHBOARD
# # ─────────────────────────────────────────────────────────────────────────────

# def show_dashboard():
#     st.markdown(f"""
#     <div class="hero">
#         <h1>🩸 {APP_TITLE}</h1>
#         <p>Upload a fingerprint image to predict the blood group using AI-powered analysis.</p>
#     </div>
#     """, unsafe_allow_html=True)

#     with st.sidebar:
#         st.header("⚙ Settings")
#         model_choice = st.radio(
#             "Model Backend",
#             options=["PKL — HOG + Random Forest (no TF needed)",
#                      "H5 — CNN (requires TensorFlow)"],
#             index=0,
#         )
#         use_h5 = model_choice.startswith("H5")
#         if use_h5:
#             st.info(f"**H5 model**\n`{H5_MODEL_PATH}`\nInput: {H5_IMG_SIZE[0]}×{H5_IMG_SIZE[1]}")
#             if not TF_OK:
#                 st.error("TensorFlow not installed!\n`pip install tensorflow`")
#         else:
#             st.success(f"**PKL model ready**\n`{PKL_MODEL_PATH}`\nInput: {PKL_IMG_SIZE[0]}×{PKL_IMG_SIZE[1]} grayscale")
#         st.markdown("---")
#         st.write(f"**Classes:** {', '.join(CLASS_NAMES)}")
#         show_demo = st.checkbox("Use random demo image")
#         st.markdown("---")
#         if st.button("⬠  Logout", use_container_width=True):
#             for k in ["logged_in", "prediction_done", "last_result"]:
#                 st.session_state[k] = False if k == "logged_in" else None
#             st.rerun()

#     left_col, right_col = st.columns([1, 1])
#     image: Optional[Image.Image] = None
#     filename = "demo_image.png"

#     with left_col:
#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("① Upload Fingerprint")
#         uploaded_file = st.file_uploader(
#             "Drag & drop fingerprint image here",
#             type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
#         )
#         if uploaded_file is not None:
#             image = Image.open(uploaded_file); filename = uploaded_file.name
#         elif show_demo:
#             image = Image.fromarray(np.uint8(np.random.rand(256,256,3)*255))
#         predict_btn = st.button("✦  Analyse Blood Group", use_container_width=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right_col:
#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("② Fingerprint Preview")
#         if image is not None:
#             st.image(image, caption="Uploaded Fingerprint", use_container_width=True)
#         else:
#             st.info("Upload a fingerprint image to preview it here.")
#         st.markdown("</div>", unsafe_allow_html=True)

#     if predict_btn:
#         if image is None:
#             st.warning("Please upload a fingerprint image first.")
#         else:
#             with st.spinner("✦  Analysing fingerprint patterns…"):
#                 try:
#                     pred_class, confidence, probs, processed_preview = predict_blood_group(image, use_h5)
#                     probability_df = pd.DataFrame({
#                         "Blood Group":    CLASS_NAMES,
#                         "Probability (%)": [round(float(p)*100, 2) for p in probs],
#                     })
#                     st.session_state.prediction_done = True
#                     st.session_state.last_result = {
#                         "filename": filename, "pred_class": pred_class,
#                         "confidence": confidence, "processed_preview": processed_preview,
#                         "probability_df": probability_df, "original_image": image,
#                     }
#                 except Exception as e:
#                     st.session_state.prediction_done = False
#                     st.session_state.last_result = None
#                     st.error(f"❌ Prediction failed:\n\n{e}")

#     if st.session_state.prediction_done and st.session_state.last_result:
#         r = st.session_state.last_result

#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("③ Prediction Result")
#         m1, m2, m3 = st.columns(3)
#         m1.metric("Predicted Blood Group", r["pred_class"])
#         m2.metric("Confidence Score",      f"{r['confidence']:.2f}%")
#         m3.metric("Confidence Level",      confidence_label(r["confidence"]))
#         st.markdown("</div>", unsafe_allow_html=True)

#         img1, img2 = st.columns(2)
#         with img1:
#             st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#             st.subheader("Original Image")
#             st.image(r["original_image"], use_container_width=True)
#             st.markdown("</div>", unsafe_allow_html=True)
#         with img2:
#             st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#             st.subheader("Preprocessed Input")
#             st.image(r["processed_preview"], caption="Resized grayscale model input", use_container_width=True)
#             st.markdown("</div>", unsafe_allow_html=True)

#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("④ Class Probability Table")
#         st.dataframe(r["probability_df"], use_container_width=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("⑤ Probability Chart")
#         st.bar_chart(r["probability_df"], x="Blood Group", y="Probability (%)")
#         st.markdown("</div>", unsafe_allow_html=True)

#         st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#         st.subheader("⑥ Download PDF Report")
#         if REPORTLAB_OK:
#             pdf_bytes = create_pdf_report(r["filename"], r["pred_class"], r["confidence"], r["probability_df"])
#             st.download_button("⬇  Download PDF Report", data=pdf_bytes,
#                                file_name="blood_group_report.pdf", mime="application/pdf",
#                                use_container_width=True)
#         else:
#             st.warning("Install reportlab: `pip install reportlab`")
#         st.markdown("</div>", unsafe_allow_html=True)

#     st.markdown('<div class="glass-card">', unsafe_allow_html=True)
#     st.subheader("About")
#     st.write(
#         "This dashboard supports two model backends — **PKL (HOG + Random Forest)** "
#         "for instant use with ~88.6% accuracy, and **H5 (CNN)** for higher accuracy "
#         "after local training with `train_tensorflow_h5.py`."
#     )
#     st.code("streamlit run app.py", language="bash")
#     st.markdown(
#         '<div class="footer-note">⚠ Blood group prediction from fingerprints is experimental '
#         'and intended for academic demonstration only. Always confirm with laboratory testing.</div>',
#         unsafe_allow_html=True,
#     )
#     st.markdown("</div>", unsafe_allow_html=True)


# # ─────────────────────────────────────────────────────────────────────────────
# # ENTRY
# # ─────────────────────────────────────────────────────────────────────────────
# if not st.session_state.logged_in:
#     show_login()
# else:
#     show_dashboard()





import io
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── TensorFlow (optional) ──────────────────────────────────────────────────────
try:
    import tensorflow as tf
    TF_OK = True
except Exception:
    tf = None
    TF_OK = False

# ── ReportLab (optional PDF export) ───────────────────────────────────────────
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    REPORTLAB_OK = True
except Exception:
    REPORTLAB_OK = False


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
PKL_MODEL_PATH = "model/fingerprint_blood_group_hog_rf.pkl"
PKL_IMG_SIZE = (128, 128)

H5_MODEL_PATH = "model/fingerprint_blood_group.h5"
H5_IMG_SIZE = (96, 96)
H5_CHANNELS = 1

CLASS_NAMES = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]
APP_TITLE = "Fingerprint Blood Group Detection"

DEMO_USERNAME = "admin"
DEMO_PASSWORD = "admin123"


# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# ENHANCED UI CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --bg-1: #090414;
    --bg-2: #120725;
    --bg-3: #1b0e32;
    --panel: rgba(20, 12, 38, 0.64);
    --panel-2: rgba(35, 20, 62, 0.52);
    --line: rgba(255,255,255,0.10);
    --text: #f7f3ff;
    --muted: rgba(247,243,255,0.72);
    --gold: #ffd166;
    --gold-2: #f4b942;
    --violet: #8b5cf6;
    --pink: #ec4899;
    --cyan: #22d3ee;
    --success: #6ee7b7;
    --danger: #fb7185;
    --shadow: 0 18px 45px rgba(0,0,0,0.34);
}

html, body, [class*="css"]  {
    font-family: 'Outfit', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 15%, rgba(139,92,246,0.20) 0%, transparent 28%),
        radial-gradient(circle at 85% 20%, rgba(34,211,238,0.12) 0%, transparent 24%),
        radial-gradient(circle at 80% 80%, rgba(236,72,153,0.11) 0%, transparent 24%),
        linear-gradient(145deg, var(--bg-1) 0%, var(--bg-2) 46%, var(--bg-3) 100%);
    color: var(--text);
}

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        radial-gradient(2px 2px at 10% 12%, rgba(255,255,255,0.24) 0, transparent 100%),
        radial-gradient(2px 2px at 31% 27%, rgba(255,255,255,0.16) 0, transparent 100%),
        radial-gradient(2px 2px at 63% 18%, rgba(255,209,102,0.24) 0, transparent 100%),
        radial-gradient(2px 2px at 88% 38%, rgba(255,255,255,0.18) 0, transparent 100%),
        radial-gradient(2px 2px at 72% 72%, rgba(34,211,238,0.18) 0, transparent 100%),
        radial-gradient(2px 2px at 20% 82%, rgba(255,255,255,0.14) 0, transparent 100%);
    opacity: 0.9;
    z-index: 0;
}

.main .block-container {
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1380px;
    position: relative;
    z-index: 1;
}

.hero-wrap {
    position: relative;
    overflow: hidden;
    padding: 30px 34px;
    border-radius: 28px;
    border: 1px solid rgba(255,255,255,0.10);
    background:
        linear-gradient(135deg, rgba(139,92,246,0.30) 0%, rgba(18,7,37,0.56) 35%, rgba(34,211,238,0.08) 100%);
    backdrop-filter: blur(18px);
    box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,0.10);
    margin-bottom: 18px;
}

.hero-wrap::after {
    content: "";
    position: absolute;
    right: -90px;
    top: -90px;
    width: 240px;
    height: 240px;
    border-radius: 999px;
    background: radial-gradient(circle, rgba(255,209,102,0.24) 0%, transparent 70%);
    filter: blur(6px);
}

.hero-kicker {
    display: inline-block;
    padding: 8px 14px;
    border-radius: 999px;
    color: #fff7df;
    background: linear-gradient(90deg, rgba(255,209,102,0.18), rgba(236,72,153,0.12));
    border: 1px solid rgba(255,209,102,0.20);
    font-size: 0.82rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 12px;
    font-weight: 700;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    margin: 0;
    font-size: 2.4rem;
    line-height: 1.12;
    color: var(--text);
}

.hero-title span {
    background: linear-gradient(135deg, #fff4cd 0%, #ffd166 38%, #f4b942 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    margin: 10px 0 0 0;
    color: var(--muted);
    font-size: 1rem;
    max-width: 860px;
}

.info-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
    margin: 18px 0 22px 0;
}

.info-chip {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 18px;
    padding: 14px 16px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.08);
}
.info-chip b {
    color: #fff5d9;
    display: block;
    font-size: 0.86rem;
    margin-bottom: 6px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.info-chip span {
    color: var(--muted);
    font-size: 0.95rem;
}

.panel {
    background: linear-gradient(180deg, rgba(255,255,255,0.055), rgba(255,255,255,0.035));
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 24px;
    padding: 20px 20px 18px 20px;
    box-shadow: var(--shadow);
    backdrop-filter: blur(14px);
    margin-bottom: 18px;
}

.panel-soft {
    background: linear-gradient(180deg, rgba(139,92,246,0.08), rgba(255,255,255,0.03));
}

.section-title {
    margin: 0 0 6px 0;
    font-size: 1.08rem;
    color: #fff4cd;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.section-sub {
    color: var(--muted);
    font-size: 0.94rem;
    margin-bottom: 12px;
}

.login-shell {
    max-width: 520px;
    margin: 48px auto 0 auto;
}

.login-head {
    text-align: center;
    margin-bottom: 18px;
}

.login-head h1 {
    font-family: 'Playfair Display', serif;
    margin-bottom: 6px;
    color: var(--text);
}
.login-head p {
    color: var(--muted);
}

div[data-testid="stMetric"] {
    background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(139,92,246,0.08));
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 20px;
    padding: 16px 18px;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.07);
}

div[data-testid="stMetricLabel"] {
    color: #fff1b8 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 700;
}

div[data-testid="stMetricValue"] {
    color: white !important;
    font-weight: 800 !important;
}

.stButton > button,
.stDownloadButton > button {
    width: 100%;
    border-radius: 14px !important;
    border: 0 !important;
    font-weight: 700 !important;
    letter-spacing: 0.03em !important;
    min-height: 2.9rem !important;
    box-shadow: 0 12px 28px rgba(0,0,0,0.18) !important;
}

.stButton > button {
    color: #1f1338 !important;
    background: linear-gradient(135deg, #ffd166 0%, #f4b942 100%) !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 16px 34px rgba(244,185,66,0.24) !important;
}

.stDownloadButton > button {
    color: white !important;
    background: linear-gradient(135deg, rgba(139,92,246,0.80), rgba(236,72,153,0.72)) !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-1px);
}

.stTextInput > div > div > input,
.stTextArea textarea {
    background: rgba(255,255,255,0.06) !important;
    color: white !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 14px !important;
}

.stTextInput > label {
    color: #fff4cd !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
}

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04) !important;
    border: 2px dashed rgba(255,209,102,0.28) !important;
    border-radius: 18px !important;
    padding: 4px !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(9,4,20,0.98) 0%, rgba(23,10,40,0.98) 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffe39f !important;
}

.stRadio label,
.stCheckbox label {
    color: white !important;
}

.stSuccess, .stInfo, .stWarning, .stError {
    border-radius: 16px !important;
}

.stDataFrame {
    border-radius: 16px !important;
    overflow: hidden !important;
}

hr {
    border-color: rgba(255,255,255,0.08) !important;
}

.footer-note {
    color: var(--muted);
    font-size: 0.92rem;
    line-height: 1.6;
}

.small-badge {
    display: inline-block;
    font-size: 0.78rem;
    color: #fff4cd;
    background: rgba(255,209,102,0.12);
    border: 1px solid rgba(255,209,102,0.16);
    padding: 6px 10px;
    border-radius: 999px;
    margin-right: 8px;
    margin-bottom: 6px;
}

@media (max-width: 900px) {
    .hero-title { font-size: 1.85rem; }
    .info-strip { grid-template-columns: 1fr; }
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for key, default in [
    ("logged_in", False),
    ("prediction_done", False),
    ("last_result", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_pkl_model():
    path = Path(PKL_MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"PKL model not found at: {PKL_MODEL_PATH}\n"
            "Copy fingerprint_blood_group_hog_rf.pkl into your model/ folder."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["label_encoder"]


@st.cache_resource
def load_h5_model():
    if not TF_OK:
        raise ImportError("TensorFlow not installed. Run: pip install tensorflow")
    path = Path(H5_MODEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"H5 model not found at: {H5_MODEL_PATH}")
    return tf.keras.models.load_model(str(path))


# ─────────────────────────────────────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────────────────────────────────────
def predict_with_pkl(pil_image: Image.Image):
    clf, le = load_pkl_model()
    img = np.array(pil_image.convert("L"))
    img = cv2.resize(img, PKL_IMG_SIZE)
    hog = cv2.HOGDescriptor(PKL_IMG_SIZE, (16, 16), (8, 8), (8, 8), 9)
    feat = hog.compute(img).flatten().reshape(1, -1)
    pred_enc = clf.predict(feat)[0]
    proba = clf.predict_proba(feat)[0]
    blood_group = le.inverse_transform([pred_enc])[0]
    confidence = float(proba[pred_enc]) * 100.0

    class_proba = np.zeros(len(CLASS_NAMES))
    for i, cls in enumerate(le.classes_):
        if cls in CLASS_NAMES:
            class_proba[CLASS_NAMES.index(cls)] = proba[i]

    preview = pil_image.convert("L").resize(PKL_IMG_SIZE)
    return blood_group, confidence, class_proba, preview


def predict_with_h5(pil_image: Image.Image):
    model = load_h5_model()

    if H5_CHANNELS == 1:
        img = np.array(pil_image.convert("L").resize(H5_IMG_SIZE), dtype=np.float32) / 255.0
        img = img[..., np.newaxis]
    else:
        img = np.array(pil_image.convert("RGB").resize(H5_IMG_SIZE), dtype=np.float32) / 255.0

    inp = np.expand_dims(img, axis=0)
    preds = model.predict(inp, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    blood_group = CLASS_NAMES[pred_idx]
    confidence = float(preds[pred_idx]) * 100.0
    preview = pil_image.convert("L").resize(H5_IMG_SIZE)
    return blood_group, confidence, preds, preview


def predict_blood_group(pil_image: Image.Image, use_h5: bool):
    return predict_with_h5(pil_image) if use_h5 else predict_with_pkl(pil_image)


# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def confidence_label(c: float) -> str:
    if c >= 90:
        return "High ✦"
    if c >= 70:
        return "Moderate"
    return "Low"


def create_pdf_report(filename, pred_class, confidence, prob_df) -> bytes:
    if not REPORTLAB_OK:
        raise ImportError("reportlab not installed. Run: pip install reportlab")

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    _, height = A4
    y = height - 50

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "Fingerprint Blood Group Detection — Report")
    y -= 32

    c.setFont("Helvetica", 11)
    for label, val in [
        ("File Name", filename),
        ("Predicted Blood Group", pred_class),
        ("Confidence", f"{confidence:.2f}%"),
        ("Confidence Level", confidence_label(confidence)),
    ]:
        c.drawString(50, y, f"{label}: {val}")
        y -= 20

    y -= 10
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Class Probabilities")
    y -= 22
    c.setFont("Helvetica", 10)

    for _, row in prob_df.iterrows():
        c.drawString(60, y, f"  {row['Blood Group']}: {row['Probability (%)']:.2f}%")
        y -= 16
        if y < 80:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 10)

    y -= 20
    c.setFont("Helvetica-Oblique", 9)
    c.drawString(50, y, "Academic/demo use only. Confirm with laboratory testing.")
    c.save()
    buf.seek(0)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# LOGIN PAGE
# ─────────────────────────────────────────────────────────────────────────────
def show_login():
    st.markdown("""
    <div class="login-shell">
        <div class="panel panel-soft">
            <div class="login-head">
                <div class="hero-kicker">Secure Access</div>
                <h1>Welcome to the AI Dashboard</h1>
                <p>Sign in to access the fingerprint blood group detection workspace.</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 1.15, 1])
    with center_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Login</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Use the demo credentials below to enter the dashboard.</div>', unsafe_allow_html=True)

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Enter Dashboard", use_container_width=True):
            if username == DEMO_USERNAME and password == DEMO_PASSWORD:
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password.")

        st.caption("Demo credentials: admin / admin123")
        st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
def show_dashboard():
    st.markdown(f"""
    <div class="hero-wrap">
        <div class="hero-kicker">AI Fingerprint Analysis</div>
        <h1 class="hero-title">Smarter <span>Blood Group Detection</span> Dashboard</h1>
        <p class="hero-sub">
            Upload a fingerprint image and let the model analyse fingerprint patterns,
            estimate class probabilities, and generate a clean academic report.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="info-strip">
        <div class="info-chip">
            <b>Available Classes</b>
            <span>{", ".join(CLASS_NAMES)}</span>
        </div>
        <div class="info-chip">
            <b>PKL Input</b>
            <span>{PKL_IMG_SIZE[0]} × {PKL_IMG_SIZE[1]} grayscale</span>
        </div>
        <div class="info-chip">
            <b>H5 Input</b>
            <span>{H5_IMG_SIZE[0]} × {H5_IMG_SIZE[1]} {"grayscale" if H5_CHANNELS == 1 else "RGB"}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙ Settings")
        model_choice = st.radio(
            "Model Backend",
            options=[
                "PKL — HOG + Random Forest (no TF needed)",
                "H5 — CNN (requires TensorFlow)",
            ],
            index=0,
        )
        use_h5 = model_choice.startswith("H5")

        if use_h5:
            st.info(f"**H5 model**\n`{H5_MODEL_PATH}`\nInput: {H5_IMG_SIZE[0]}×{H5_IMG_SIZE[1]}")
            if not TF_OK:
                st.error("TensorFlow not installed!\n`pip install tensorflow`")
        else:
            st.success(f"**PKL model ready**\n`{PKL_MODEL_PATH}`\nInput: {PKL_IMG_SIZE[0]}×{PKL_IMG_SIZE[1]} grayscale")

        st.markdown("---")
        st.write(f"**Classes:** {', '.join(CLASS_NAMES)}")
        show_demo = st.checkbox("Use random demo image")
        st.markdown("---")

        if st.button("Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.prediction_done = False
            st.session_state.last_result = None
            st.rerun()

    left_col, right_col = st.columns([1.02, 0.98])
    image: Optional[Image.Image] = None
    filename = "demo_image.png"

    with left_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">① Upload Fingerprint</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Supported formats: PNG, JPG, JPEG, BMP, TIF, TIFF.</div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload your fingerprint image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            filename = uploaded_file.name
        elif show_demo:
            image = Image.fromarray(np.uint8(np.random.rand(256, 256, 3) * 255))

        predict_btn = st.button("Analyse Blood Group", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="panel panel-soft">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">② Fingerprint Preview</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Preview of the uploaded image before preprocessing.</div>', unsafe_allow_html=True)

        if image is not None:
            st.image(image, caption="Uploaded Fingerprint", use_container_width=True)
        else:
            st.info("Upload a fingerprint image to preview it here.")

        st.markdown("</div>", unsafe_allow_html=True)

    if predict_btn:
        if image is None:
            st.warning("Please upload a fingerprint image first.")
        else:
            with st.spinner("Analysing fingerprint patterns..."):
                try:
                    pred_class, confidence, probs, processed_preview = predict_blood_group(image, use_h5)

                    probability_df = pd.DataFrame({
                        "Blood Group": CLASS_NAMES,
                        "Probability (%)": [round(float(p) * 100, 2) for p in probs],
                    })

                    st.session_state.prediction_done = True
                    st.session_state.last_result = {
                        "filename": filename,
                        "pred_class": pred_class,
                        "confidence": confidence,
                        "processed_preview": processed_preview,
                        "probability_df": probability_df,
                        "original_image": image,
                    }
                except Exception as e:
                    st.session_state.prediction_done = False
                    st.session_state.last_result = None
                    st.error(f"Prediction failed:\n\n{e}")

    if st.session_state.prediction_done and st.session_state.last_result:
        r = st.session_state.last_result

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">③ Prediction Result</div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Blood Group", r["pred_class"])
        m2.metric("Confidence Score", f"{r['confidence']:.2f}%")
        m3.metric("Confidence Level", confidence_label(r["confidence"]))
        st.markdown("</div>", unsafe_allow_html=True)

        img1, img2 = st.columns(2)
        with img1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Original Image</div>', unsafe_allow_html=True)
            st.image(r["original_image"], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with img2:
            st.markdown('<div class="panel panel-soft">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Preprocessed Input</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">Resized grayscale model input used for inference.</div>', unsafe_allow_html=True)
            st.image(r["processed_preview"], use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">④ Class Probability Table</div>', unsafe_allow_html=True)
        st.dataframe(r["probability_df"], use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel panel-soft">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⑤ Probability Chart</div>', unsafe_allow_html=True)
        st.bar_chart(r["probability_df"], x="Blood Group", y="Probability (%)")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">⑥ Download PDF Report</div>', unsafe_allow_html=True)

        if REPORTLAB_OK:
            pdf_bytes = create_pdf_report(
                r["filename"],
                r["pred_class"],
                r["confidence"],
                r["probability_df"]
            )
            st.download_button(
                "Download PDF Report",
                data=pdf_bytes,
                file_name="blood_group_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        else:
            st.warning("Install reportlab: `pip install reportlab`")

        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">About the Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <span class="small-badge">PKL Support</span>
        <span class="small-badge">CNN Support</span>
        <span class="small-badge">PDF Export</span>
        <span class="small-badge">Live Preview</span>
        """,
        unsafe_allow_html=True,
    )
    st.write(
        "This dashboard keeps your original project flow intact and supports two model backends — "
        "**PKL (HOG + Random Forest)** for quick execution and **H5 (CNN)** for trained deep learning inference."
    )
    st.code("streamlit run app.py", language="bash")
    st.markdown(
        '<div class="footer-note">⚠ Blood group prediction from fingerprints is experimental and intended only for academic demonstration. '
        'Please confirm actual blood group using laboratory testing.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY
# ─────────────────────────────────────────────────────────────────────────────
if not st.session_state.logged_in:
    show_login()
else:
    show_dashboard()
