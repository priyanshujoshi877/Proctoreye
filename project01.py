# -*- coding: utf-8 -*-
from fastapi import FastAPI, HTTPException, Cookie, Response
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import base64, cv2, numpy as np, webbrowser, threading, math, hashlib, secrets, random
from datetime import datetime, timedelta
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.units import inch
import os, json, smtplib, socket
from ultralytics import YOLO
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication

app = FastAPI()

# ── YOLO ──────────────────────────────────────────────────────────────────────
print("Loading YOLO model (yolov8s)...")
model = YOLO('yolov8s.pt')
print("YOLO model loaded!")

# ── DNN FACE DETECTOR (OpenCV SSD ResNet10 — much more accurate than Haar) ────
print("Loading DNN face detector...")
_FACE_PROTO  = "deploy.prototxt"
_FACE_MODEL  = "res10_300x300_ssd.caffemodel"
_face_net = None
if os.path.exists(_FACE_PROTO) and os.path.exists(_FACE_MODEL):
    _face_net = cv2.dnn.readNetFromCaffe(_FACE_PROTO, _FACE_MODEL)
    print("DNN face detector loaded!")
else:
    print("DNN model files not found — falling back to Haar cascade")

# ── DATABASE FILES ─────────────────────────────────────────────────────────────
USERS_FILE = "users_db.json"
SESSIONS_FILE = "sessions_db.json"
LOGIN_HISTORY_FILE = "login_history.json"
RECORDINGS_DIR = "recordings"
REPORTS_DIR = "reports"

os.makedirs(RECORDINGS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

users_db = {}
sessions_db = {}
login_history = []
active_sessions = {}
otp_storage = {}
admin_sessions = {}
live_frames = {}   # session_id -> {username, frame_b64, alerts, stats, timestamp}

# ── ADMIN CREDENTIALS ─────────────────────────────────────────────────────────
ADMIN_USERNAME = "Admin"
ADMIN_PASSWORD = "ProctorEye"

# ── EMAIL CONFIG ───────────────────────────────────────────────────────────────
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_EMAIL = "proctor.eye0@gmail.com"
SMTP_PASSWORD = "sblkmvoaemgzmohc"
ENABLE_REAL_EMAIL = True

# ── LOAD / SAVE ────────────────────────────────────────────────────────────────
def load_data():
    global users_db, sessions_db, login_history
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            users_db = json.load(f)
    if os.path.exists(SESSIONS_FILE):
        with open(SESSIONS_FILE, 'r') as f:
            sessions_db = json.load(f)
    if os.path.exists(LOGIN_HISTORY_FILE):
        with open(LOGIN_HISTORY_FILE, 'r') as f:
            login_history = json.load(f)

def save_users():
    with open(USERS_FILE, 'w') as f:
        json.dump(users_db, f, indent=2)

def save_sessions():
    with open(SESSIONS_FILE, 'w') as f:
        json.dump(sessions_db, f, indent=2)

def save_login_history():
    with open(LOGIN_HISTORY_FILE, 'w') as f:
        json.dump(login_history, f, indent=2)

load_data()

# ── HELPERS ────────────────────────────────────────────────────────────────────
def hash_password(p): return hashlib.sha256(p.encode()).hexdigest()
def generate_token(): return secrets.token_urlsafe(32)
def generate_otp(): return str(random.randint(100000, 999999))

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

# ── EMAIL ──────────────────────────────────────────────────────────────────────
def send_email_with_otp(email: str, otp: str, purpose: str):
    print(f"\n{'='*50}\n� OpTP EMAIL → {email}\n🔐 OTP: {otp}\n{'='*50}\n")
    if not ENABLE_REAL_EMAIL:
        return True
    try:
        msg = MIMEMultipart()
        msg['From'] = SMTP_EMAIL
        msg['To'] = email
        msg['Subject'] = f"Your OTP for {purpose} - Proctor Eye"
        body = f"""<html><body style="font-family:Arial;padding:20px;">
        <div style="max-width:600px;margin:0 auto;background:#f5f5f5;padding:30px;border-radius:10px;">
            <h2 style="color:#667eea;">👁️ Proctor Eye</h2>
            <p>Your OTP for <strong>{purpose}</strong>:</p>
            <div style="background:white;padding:20px;text-align:center;border-radius:8px;margin:20px 0;">
                <h1 style="color:#667eea;font-size:36px;letter-spacing:5px;">{otp}</h1>
            </div>
            <p style="color:#666;">Valid for <strong>5 minutes</strong>.</p>
            <p style="color:#999;font-size:12px;">Proctor Eye - AI Exam Proctoring</p>
        </div></body></html>"""
        msg.attach(MIMEText(body, 'html'))
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SMTP_EMAIL, SMTP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"✅ OTP email sent to {email}")
        return True
    except Exception as e:
        print(f"❌ Email error: {e}")
        return False

def send_email_with_report(email: str, pdf_path: str, username: str):
    print(f"\n📧 Sending report to {email}")
    if not ENABLE_REAL_EMAIL:
        return True
    try:
        msg = MIMEMultipart()
        msg['From'] = SMTP_EMAIL
        msg['To'] = email
        msg['Subject'] = f"Proctor Eye - Session Report for {username}"
        body = f"""<html><body style="font-family:Arial;padding:20px;">
        <div style="max-width:600px;margin:0 auto;background:#f5f5f5;padding:30px;border-radius:10px;">
            <h2 style="color:#667eea;">👁️ Proctor Eye</h2>
            <p>Dear <strong>{username}</strong>, your session report is attached.</p>
            <p style="color:#999;font-size:12px;">Proctor Eye - AI Exam Proctoring</p>
        </div></body></html>"""
        msg.attach(MIMEText(body, 'html'))
        with open(pdf_path, 'rb') as f:
            att = MIMEApplication(f.read(), _subtype='pdf')
            att.add_header('Content-Disposition', 'attachment', filename=os.path.basename(pdf_path))
            msg.attach(att)
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SMTP_EMAIL, SMTP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"✅ Report emailed to {email}")
        return True
    except Exception as e:
        print(f"❌ Email error: {e}")
        return False

# ── PYDANTIC MODELS ────────────────────────────────────────────────────────────
class EmailRequest(BaseModel):
    email: str

class RegisterOTPRequest(BaseModel):
    email: str
    otp: str
    username: str
    password: str
    phone: str = ""

class LoginRequest(BaseModel):
    email: str
    password: str

class AnalyzeRequest(BaseModel):
    image: str
    session_id: str
    audio_level: float = 0.0

class VideoChunkRequest(BaseModel):
    session_id: str
    chunk: str  # base64 encoded webm chunk

class EmailReportRequest(BaseModel):
    session_id: str
    email: str

class AdminLoginRequest(BaseModel):
    username: str
    password: str

# ── CV SETUP ───────────────────────────────────────────────────────────────────
# Haar kept only as fallback
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

proctoring_sessions = {}
session_reports = {}

RELEVANT_CLASSES = {
    'cell phone': '📱 Mobile Phone', 'book': '📚 Book', 'laptop': '💻 Laptop',
    'keyboard': '⌨️ Keyboard', 'mouse': '🖱️ Mouse', 'bottle': '🍾 Bottle',
    'cup': '☕ Cup', 'backpack': '🎒 Backpack', 'remote': '📡 Remote',
    'scissors': '✂️ Scissors', 'earphones': '🎧 Earphones'
}

# ── TEMPORAL SMOOTHING BUFFERS ─────────────────────────────────────────────────
FACE_CONFIRM_FRAMES   = 3   # consecutive frames without face before alerting
OBJECT_CONFIRM_FRAMES = 2   # consecutive frames with object before alerting
MULTI_FACE_CONFIRM    = 2

detection_buffers = {}  # session_id -> {no_face, multi_face, objects}

def get_detection_buffer(session_id):
    if session_id not in detection_buffers:
        detection_buffers[session_id] = {"no_face": 0, "multi_face": 0, "objects": {}}
    return detection_buffers[session_id]

def get_proctoring_session(session_id):
    if session_id not in proctoring_sessions:
        proctoring_sessions[session_id] = {
            "prev_face_cx": None, "prev_face_cy": None,
            "prev_alerts": set(), "frame_count": 0,
            "start_time": datetime.now(),
            "stats": {
                "total_frames": 0, "face_violations": 0, "eye_violations": 0,
                "movement_violations": 0, "book_detections": 0,
                "mobile_detections": 0, "other_objects": 0, "audio_violations": 0
            }
        }
        session_reports[session_id] = {
            "start_time": datetime.now(),
            "alerts": [],
            "stats": proctoring_sessions[session_id]["stats"]
        }
    return proctoring_sessions[session_id]

def detect_faces_dnn(img_bgr, h, w):
    """
    OpenCV DNN SSD ResNet10 face detector.
    Returns list of (x, y, fw, fh). Falls back to Haar if DNN not loaded.
    """
    if _face_net is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img_bgr, (300, 300)), 1.0, (300, 300), (104, 177, 123)
        )
        _face_net.setInput(blob)
        detections = _face_net.forward()
        faces = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < 0.55:
                continue
            x1 = max(0, int(detections[0, 0, i, 3] * w))
            y1 = max(0, int(detections[0, 0, i, 4] * h))
            x2 = min(w, int(detections[0, 0, i, 5] * w))
            y2 = min(h, int(detections[0, 0, i, 6] * h))
            fw, fh = x2 - x1, y2 - y1
            if fw > 20 and fh > 20:
                faces.append((x1, y1, fw, fh))
        return faces
    # Haar fallback
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    haar = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(40, 40))
    return [tuple(f) for f in haar]

def estimate_gaze(img_bgr, face_bbox, h, w):
    """
    Estimates gaze direction using eye region analysis.
    Detects if the person is looking significantly left/right/up/down.
    """
    try:
        x, y, fw, fh = face_bbox
        # Eye region is roughly the top 55% of the face
        ey1 = y + int(fh * 0.15)
        ey2 = y + int(fh * 0.55)
        ex1, ex2 = x, x + fw
        eye_roi = img_bgr[ey1:ey2, ex1:ex2]
        if eye_roi.size == 0:
            return None
        gray_eye = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
        # Detect pupils using HoughCircles on the eye region
        gray_eye = cv2.GaussianBlur(gray_eye, (7, 7), 0)
        eh, ew = gray_eye.shape
        # Split into left/right halves
        left_half  = gray_eye[:, :ew//2]
        right_half = gray_eye[:, ew//2:]
        # Darker region = pupil — find min intensity location
        _, _, _, lmax_loc = cv2.minMaxLoc(left_half)
        _, _, lmin_loc, _ = cv2.minMaxLoc(left_half)
        _, _, rmin_loc, _ = cv2.minMaxLoc(right_half)
        # Pupil x ratio within each eye half
        l_ratio = lmin_loc[0] / (ew // 2 + 1e-6)
        r_ratio = rmin_loc[0] / (ew // 2 + 1e-6)
        avg_ratio = (l_ratio + r_ratio) / 2
        # Face vertical: check if face is in upper/lower part of frame
        face_cy = y + fh / 2
        vert_ratio = face_cy / h
        if avg_ratio < 0.25:
            return "Looking Left"
        elif avg_ratio > 0.75:
            return "Looking Right"
        elif vert_ratio < 0.20:
            return "Looking Up"
        return None
    except:
        return None

def detect_objects_yolo(img, face_bbox, h, w):
    """YOLOv8s with conf=0.40, iou=0.45."""
    detected = []
    results = model(img, conf=0.40, iou=0.45, verbose=False)
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls]
            if class_name not in RELEVANT_CLASSES:
                continue
            bw, bh = x2 - x1, y2 - y1
            if bw < 25 or bh < 25:
                continue
            if face_bbox:
                fx, fy, fw, fh = face_bbox
                ox = max(0, min(x2, fx + fw) - max(x1, fx))
                oy = max(0, min(y2, fy + fh) - max(y1, fy))
                if (ox * oy) / (bw * bh + 1e-6) > 0.50:
                    continue
            detected.append({
                'class': class_name, 'confidence': conf,
                'display_name': RELEVANT_CLASSES[class_name]
            })
    return detected

def generate_pdf_report(session_id, username):
    if session_id not in session_reports:
        return None
    report = session_reports[session_id]
    filename = os.path.join(REPORTS_DIR, f"report_{username}_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
    doc = SimpleDocTemplate(filename, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('T', parent=styles['Heading1'], fontSize=22,
                                 textColor=colors.HexColor('#1e40af'), spaceAfter=20)
    story.append(Paragraph("👁️ Proctor Eye - Session Report", title_style))
    story.append(Spacer(1, 0.2*inch))
    info = [["User:", username], ["Session ID:", session_id],
            ["Start:", report['start_time'].strftime('%Y-%m-%d %H:%M:%S')],
            ["End:", datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ["Duration:", str(datetime.now() - report['start_time']).split('.')[0]]]
    t = Table(info, colWidths=[2*inch, 4*inch])
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(0,-1),colors.HexColor('#e0e7ff')),
                            ('GRID',(0,0),(-1,-1),1,colors.grey),
                            ('FONTNAME',(0,0),(0,-1),'Helvetica-Bold'),
                            ('PADDING',(0,0),(-1,-1),10)]))
    story.append(t)
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph("Statistics", styles['Heading2']))
    stats = report['stats']
    sd = [["Metric","Count"],
          ["Total Frames", str(stats['total_frames'])],
          ["Face Violations", str(stats['face_violations'])],
          ["Eye Issues", str(stats['eye_violations'])],
          ["Movement Violations", str(stats['movement_violations'])],
          ["Books Detected", str(stats['book_detections'])],
          ["Mobile Phones", str(stats['mobile_detections'])],
          ["Other Objects", str(stats['other_objects'])],
          ["Audio/Voice Violations", str(stats.get('audio_violations', 0))]]
    st = Table(sd, colWidths=[3*inch, 2*inch])
    st.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1e40af')),
                             ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
                             ('GRID',(0,0),(-1,-1),1,colors.black),
                             ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
                             ('BACKGROUND',(0,1),(-1,-1),colors.beige)]))
    story.append(st)
    if report['alerts']:
        story.append(Spacer(1, 0.3*inch))
        story.append(Paragraph("Alerts Log", styles['Heading2']))
        ad = [["Time","Type","Description"]]
        for a in report['alerts'][-50:]:
            ad.append([a['time'].strftime('%H:%M:%S'), a['type'], a['message']])
        at = Table(ad, colWidths=[1.2*inch, 1.5*inch, 3.3*inch])
        at.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dc2626')),
                                 ('TEXTCOLOR',(0,0),(-1,0),colors.whitesmoke),
                                 ('GRID',(0,0),(-1,-1),1,colors.black),
                                 ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),
                                 ('FONTSIZE',(0,0),(-1,-1),9),
                                 ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.lightgrey])]))
        story.append(at)
    story.append(Spacer(1, 0.3*inch))
    story.append(Paragraph("Generated by Proctor Eye", styles['Italic']))
    doc.build(story)
    return filename

# ── HTML TEMPLATES ─────────────────────────────────────────────────────────────
LOGIN_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proctor Eye - Login</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:linear-gradient(135deg,#667eea,#764ba2);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.admin-btn{position:fixed;top:16px;right:16px;background:#1e1b4b;color:#a5b4fc;border:2px solid #4338ca;padding:9px 18px;border-radius:10px;font-weight:bold;cursor:pointer;font-size:13px;text-decoration:none;transition:all 0.2s;z-index:100}
.admin-btn:hover{background:#312e81;color:white}
.container{background:white;padding:40px;border-radius:20px;width:100%;max-width:400px;box-shadow:0 20px 60px rgba(0,0,0,0.3)}
h1{color:#667eea;text-align:center;margin-bottom:8px;font-size:28px}
.subtitle{text-align:center;color:#888;margin-bottom:30px;font-size:14px}
.form-group{margin-bottom:18px}
label{display:block;margin-bottom:6px;font-weight:600;color:#333;font-size:14px}
input{width:100%;padding:12px;border:2px solid #e0e0e0;border-radius:8px;font-size:15px;transition:border 0.2s}
input:focus{outline:none;border-color:#667eea}
button{width:100%;padding:14px;background:#667eea;color:white;border:none;border-radius:8px;font-weight:bold;cursor:pointer;font-size:16px;margin-top:8px;transition:background 0.2s}
button:hover{background:#5568d3}
.link{text-align:center;margin-top:20px;font-size:14px}
a{color:#667eea;text-decoration:none;font-weight:600}
.error{background:#fee2e2;color:#dc2626;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
.success{background:#dcfce7;color:#16a34a;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
</style></head><body>
<a href="/admin" class="admin-btn">&#9679; Login as Admin</a>
<div class="container">
  <h1>&#128065;&#65039; Proctor Eye</h1>
  <p class="subtitle">AI Exam Proctoring System</p>
  <div id="msg"></div>
  <form id="loginForm">
    <div class="form-group"><label>Email Address</label><input type="email" id="email" required placeholder="your@email.com"></div>
    <div class="form-group"><label>Password</label><input type="password" id="password" required placeholder="Enter your password"></div>
    <button type="submit" id="btn">Login</button>
  </form>
  <div class="link">Don't have an account? <a href="/register">Register here</a></div>
</div>
<script>
document.getElementById('loginForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn');
  btn.textContent = 'Logging in...'; btn.disabled = true;
  const email = document.getElementById('email').value;
  const password = document.getElementById('password').value;
  try {
    const res = await fetch('/api/login', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({email, password})});
    const data = await res.json();
    if (res.ok) {
      document.getElementById('msg').innerHTML = '<div class="success">Login successful! Redirecting...</div>';
      setTimeout(() => window.location.href = '/app', 1000);
    } else {
      document.getElementById('msg').innerHTML = '<div class="error">' + data.detail + '</div>';
      btn.textContent = 'Login'; btn.disabled = false;
    }
  } catch(err) {
    document.getElementById('msg').innerHTML = '<div class="error">Connection error. Try again.</div>';
    btn.textContent = 'Login'; btn.disabled = false;
  }
});
</script></body></html>"""

REGISTER_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proctor Eye - Register</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:linear-gradient(135deg,#667eea,#764ba2);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.container{background:white;padding:40px;border-radius:20px;width:100%;max-width:450px;box-shadow:0 20px 60px rgba(0,0,0,0.3)}
h1{color:#667eea;text-align:center;margin-bottom:8px;font-size:28px}
.subtitle{text-align:center;color:#888;margin-bottom:30px;font-size:14px}
.form-group{margin-bottom:16px}
label{display:block;margin-bottom:6px;font-weight:600;color:#333;font-size:14px}
input{width:100%;padding:12px;border:2px solid #e0e0e0;border-radius:8px;font-size:15px;transition:border 0.2s}
input:focus{outline:none;border-color:#667eea}
button{width:100%;padding:14px;background:#667eea;color:white;border:none;border-radius:8px;font-weight:bold;cursor:pointer;font-size:16px;margin-top:8px;transition:background 0.2s}
button:hover{background:#5568d3}
button:disabled{opacity:0.6;cursor:not-allowed}
.link{text-align:center;margin-top:20px;font-size:14px}
a{color:#667eea;text-decoration:none;font-weight:600}
.error{background:#fee2e2;color:#dc2626;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
.success{background:#dcfce7;color:#16a34a;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
.info{background:#e0e7ff;color:#3730a3;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
#otpSection{display:none}
.otp-input{font-size:24px;text-align:center;letter-spacing:8px;font-weight:bold}
</style></head><body>
<div class="container">
  <h1>👁️ Proctor Eye</h1>
  <p class="subtitle">Create your account</p>
  <div id="msg"></div>

  <div id="formSection">
    <form id="registerForm">
      <div class="form-group"><label>Email Address *</label><input type="email" id="email" required placeholder="your@email.com"></div>
      <div class="form-group"><label>Username *</label><input type="text" id="username" required placeholder="Choose a username" minlength="3"></div>
      <div class="form-group"><label>Phone (optional)</label><input type="tel" id="phone" placeholder="+91 9876543210"></div>
      <div class="form-group"><label>Password *</label><input type="password" id="password" required placeholder="Min 6 characters" minlength="6"></div>
      <div class="form-group"><label>Confirm Password *</label><input type="password" id="confirmPassword" required placeholder="Re-enter password"></div>
      <button type="submit" id="sendOtpBtn">Send OTP to Email</button>
    </form>
    <div class="link">Already have an account? <a href="/">Login here</a></div>
  </div>

  <div id="otpSection">
    <div class="info">📧 OTP sent to your email! Check your inbox (and spam folder).</div>
    <form id="otpForm">
      <div class="form-group"><label>Enter 6-digit OTP</label><input type="text" id="otp" required placeholder="000000" maxlength="6" class="otp-input" inputmode="numeric"></div>
      <button type="submit" id="verifyBtn">Verify & Create Account</button>
    </form>
    <button onclick="goBack()" style="background:#94a3b8;margin-top:10px">← Go Back</button>
  </div>
</div>
<script>
let savedData = {};

document.getElementById('registerForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const email = document.getElementById('email').value.trim();
  const username = document.getElementById('username').value.trim();
  const phone = document.getElementById('phone').value.trim();
  const password = document.getElementById('password').value;
  const confirm = document.getElementById('confirmPassword').value;

  if (password !== confirm) {
    document.getElementById('msg').innerHTML = '<div class="error">❌ Passwords do not match</div>';
    return;
  }
  if (username.length < 3) {
    document.getElementById('msg').innerHTML = '<div class="error">❌ Username must be at least 3 characters</div>';
    return;
  }

  savedData = {email, username, phone, password};
  const btn = document.getElementById('sendOtpBtn');
  btn.textContent = 'Sending OTP...'; btn.disabled = true;

  try {
    const res = await fetch('/api/register/send_otp', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({email})
    });
    const data = await res.json();
    if (res.ok) {
      document.getElementById('formSection').style.display = 'none';
      document.getElementById('otpSection').style.display = 'block';
      document.getElementById('msg').innerHTML = '';
    } else {
      document.getElementById('msg').innerHTML = '<div class="error">❌ ' + data.detail + '</div>';
      btn.textContent = 'Send OTP to Email'; btn.disabled = false;
    }
  } catch(err) {
    document.getElementById('msg').innerHTML = '<div class="error">❌ Connection error. Try again.</div>';
    btn.textContent = 'Send OTP to Email'; btn.disabled = false;
  }
});

document.getElementById('otpForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const otp = document.getElementById('otp').value.trim();
  const btn = document.getElementById('verifyBtn');
  btn.textContent = 'Verifying...'; btn.disabled = true;

  try {
    const res = await fetch('/api/register/verify_otp', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...savedData, otp})
    });
    const data = await res.json();
    if (res.ok) {
      document.getElementById('msg').innerHTML = '<div class="success">✓ Account created! Redirecting to login...</div>';
      setTimeout(() => window.location.href = '/', 1500);
    } else {
      document.getElementById('msg').innerHTML = '<div class="error">❌ ' + data.detail + '</div>';
      btn.textContent = 'Verify & Create Account'; btn.disabled = false;
    }
  } catch(err) {
    document.getElementById('msg').innerHTML = '<div class="error">❌ Connection error. Try again.</div>';
    btn.textContent = 'Verify & Create Account'; btn.disabled = false;
  }
});

function goBack() {
  document.getElementById('formSection').style.display = 'block';
  document.getElementById('otpSection').style.display = 'none';
  document.getElementById('msg').innerHTML = '';
  document.getElementById('sendOtpBtn').textContent = 'Send OTP to Email';
  document.getElementById('sendOtpBtn').disabled = false;
}
</script></body></html>"""

APP_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proctor Eye</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:#0f172a;color:white;min-height:100vh}
header{padding:15px 30px;background:rgba(0,0,0,0.4);display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b}
.logo{font-size:22px;color:#38bdf8;font-weight:bold}
.user-info{display:flex;align-items:center;gap:12px}
.logout-btn{background:#ef4444;color:white;border:none;padding:8px 16px;border-radius:8px;cursor:pointer;font-weight:bold}
.container{max-width:1400px;margin:0 auto;padding:20px}
.wrap{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px}
@media(max-width:768px){.wrap{grid-template-columns:1fr}}
.card{background:#1e293b;padding:20px;border-radius:15px}
.card h3{color:#38bdf8;margin-bottom:15px;font-size:16px}
video{width:100%;border-radius:10px;background:#000;display:block;max-height:360px}
.controls{text-align:center;margin-top:12px;display:flex;justify-content:center;flex-wrap:wrap;gap:8px}
.btn{padding:12px 24px;border:none;border-radius:10px;font-weight:bold;cursor:pointer;font-size:14px}
.btn:disabled{opacity:0.4;cursor:not-allowed}
.btn-start{background:#10b981;color:white}
.btn-stop{background:#ef4444;color:white}
.btn-report{background:#f59e0b;color:white;display:none}
.stats-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}
.stat-box{background:#334155;padding:14px;border-radius:10px;text-align:center}
.stat-value{font-size:28px;font-weight:bold;color:#38bdf8}
.stat-label{font-size:12px;color:#94a3b8;margin-top:4px}
.audio-bar{margin-top:12px;background:#334155;border-radius:8px;overflow:hidden;height:12px}
.audio-fill{height:100%;background:#10b981;transition:width 0.1s;width:0%}
.audio-label{font-size:12px;color:#94a3b8;margin-top:4px}
.debug{background:#064e3b;color:#6ee7b7;padding:8px 12px;border-radius:8px;margin-top:10px;font-size:11px}
.object-list{margin-top:10px;max-height:150px;overflow-y:auto}
.object-item{background:#334155;padding:8px 12px;margin:4px 0;border-radius:6px;display:flex;justify-content:space-between;font-size:13px}
#alerts-box{max-height:400px;overflow-y:auto}
.alert-item{margin:6px 0;padding:12px;border-radius:8px;font-size:13px}
.alert-face{background:#7f1d1d;color:#fef2f2}
.alert-object{background:#1e3a8a;color:#bfdbfe}
.alert-audio{background:#713f12;color:#fef3c7}
.alert-minor{background:#374151;color:#d1d5db}
.modal{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.8);align-items:center;justify-content:center;z-index:100}
.modal.show{display:flex}
.modal-box{background:white;color:#333;padding:30px;border-radius:15px;max-width:380px;width:90%;text-align:center}
.modal-box h2{margin-bottom:12px;color:#1e40af}
.modal-box p{margin-bottom:20px;color:#555}
.modal-btns{display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.modal-btns button{padding:10px 20px;border:none;border-radius:8px;font-weight:bold;cursor:pointer}
</style></head><body>
<header>
  <div class="logo">👁️ Proctor Eye</div>
  <div class="user-info">
    <span id="currentUser" style="color:#94a3b8;font-size:14px"></span>
    <button class="logout-btn" onclick="logout()">Logout</button>
  </div>
</header>
<div class="container">
  <div class="wrap">
    <div class="card">
      <h3>📹 Live Camera</h3>
      <video id="video" autoplay muted playsinline></video>
      <div class="controls">
        <button class="btn btn-start" onclick="startProctoring()" id="startBtn">▶ Start Proctoring</button>
        <button class="btn btn-stop" onclick="stopProctoring()" id="stopBtn" disabled>⏹ Stop</button>
        <button class="btn btn-report" onclick="showModal()" id="reportBtn">📄 Get Report</button>
      </div>
      <div class="audio-bar"><div class="audio-fill" id="audioFill"></div></div>
      <div class="audio-label" id="audioLabel">🎤 Microphone: Inactive</div>
    </div>
    <div class="card">
      <h3>📊 Live Statistics</h3>
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-value" id="statFaces">0</div><div class="stat-label">Faces Detected</div></div>
        <div class="stat-box"><div class="stat-value" id="statObjects">0</div><div class="stat-label">Objects Found</div></div>
        <div class="stat-box"><div class="stat-value" id="statAlerts">0</div><div class="stat-label">Total Alerts</div></div>
        <div class="stat-box"><div class="stat-value" id="statFrames">0</div><div class="stat-label">Frames Analyzed</div></div>
      </div>
      <div class="debug" id="debugInfo">Waiting to start...</div>
      <div class="object-list" id="objectList"></div>
    </div>
  </div>
  <div class="card">
    <h3>🚨 Alert Log</h3>
    <div id="alerts-box"><p style="color:#64748b;padding:10px">No alerts yet. Start proctoring to begin monitoring.</p></div>
  </div>
</div>

<div class="modal" id="reportModal">
  <div class="modal-box">
    <h2>📄 Session Report</h2>
    <p>Your proctoring session has ended. How would you like your report?</p>
    <div class="modal-btns">
      <button onclick="sendEmailReport()" style="background:#667eea;color:white">📧 Email Report</button>
      <button onclick="downloadReport()" style="background:#10b981;color:white">⬇ Download PDF</button>
      <button onclick="closeModal()" style="background:#94a3b8;color:white">✕ Close</button>
    </div>
  </div>
</div>

<canvas id="cap" width="640" height="360" style="display:none"></canvas>
<script>
let currentUser = '', currentEmail = '';
let video = document.getElementById('video');
let canvas = document.getElementById('cap');
let ctx = canvas.getContext('2d');
let running = false, timer = null;
let session_id = Math.random().toString(36).substring(2, 15);
let totalAlerts = 0;
let audioCtx = null, analyser = null, mic = null, audioLevel = 0;
let mediaRecorder = null, recordedChunks = [];

async function checkAuth() {
  try {
    const res = await fetch('/api/check_auth');
    if (!res.ok) { window.location.href = '/'; return; }
    const d = await res.json();
    currentUser = d.username; currentEmail = d.email;
    document.getElementById('currentUser').textContent = '👤 ' + currentUser;
  } catch { window.location.href = '/'; }
}
checkAuth();

function logout() {
  fetch('/api/logout', {method:'POST'}).then(() => window.location.href = '/');
}

async function startProctoring() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:{width:640,height:360}, audio:true});
    video.srcObject = stream;
    running = true;
    document.getElementById('startBtn').disabled = true;
    document.getElementById('stopBtn').disabled = false;
    document.getElementById('reportBtn').style.display = 'none';
    totalAlerts = 0;
    document.getElementById('alerts-box').innerHTML = '';

    // Audio setup
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    mic = audioCtx.createMediaStreamSource(stream);
    mic.connect(analyser);
    monitorAudio();

    // Video recording
    recordedChunks = [];
    try {
      mediaRecorder = new MediaRecorder(stream, {mimeType: 'video/webm;codecs=vp8'});
    } catch {
      mediaRecorder = new MediaRecorder(stream);
    }
    mediaRecorder.ondataavailable = e => { if (e.data.size > 0) recordedChunks.push(e.data); };
    mediaRecorder.start(1000);

    timer = setInterval(sendFrame, 800);
    document.getElementById('audioLabel').textContent = '🎤 Microphone: Active';
  } catch(err) {
    alert('Camera/Microphone error: ' + err.message + '\\n\\nPlease allow camera and microphone access.');
  }
}

function monitorAudio() {
  if (!running) return;
  const data = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(data);
  const avg = data.reduce((a,b) => a+b, 0) / data.length;
  audioLevel = avg / 255;
  const pct = Math.round(audioLevel * 100);
  document.getElementById('audioFill').style.width = pct + '%';
  document.getElementById('audioFill').style.background = pct > 30 ? '#ef4444' : '#10b981';
  document.getElementById('audioLabel').textContent = '🎤 Audio Level: ' + pct + '%' + (pct > 30 ? ' ⚠️ VOICE DETECTED' : '');
  setTimeout(monitorAudio, 100);
}

function stopProctoring() {
  running = false;
  if (timer) clearInterval(timer);

  // Stop recording and upload
  if (mediaRecorder && mediaRecorder.state !== 'inactive') {
    mediaRecorder.stop();
    mediaRecorder.onstop = async () => {
      const blob = new Blob(recordedChunks, {type: 'video/webm'});
      const reader = new FileReader();
      reader.onloadend = async () => {
        try {
          await fetch('/api/upload_recording', {method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({session_id, chunk: reader.result})});
        } catch(e) { console.error('Recording upload failed:', e); }
      };
      reader.readAsDataURL(blob);
    };
  }

  if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
  video.srcObject = null;
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  document.getElementById('startBtn').disabled = false;
  document.getElementById('stopBtn').disabled = true;
  document.getElementById('reportBtn').style.display = 'inline-block';
  document.getElementById('audioLabel').textContent = 'Microphone: Inactive';
  document.getElementById('audioFill').style.width = '0%';
}

async function sendFrame() {
  if (!running) return;
  ctx.drawImage(video, 0, 0, 640, 360);
  const imgData = canvas.toDataURL('image/jpeg', 0.8);
  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: imgData, session_id, audio_level: audioLevel})
    });
    const d = await res.json();
    document.getElementById('statFaces').textContent = d.faces;
    document.getElementById('statObjects').textContent = d.objects || 0;
    document.getElementById('statFrames').textContent = d.frame_count || 0;
    document.getElementById('debugInfo').textContent = d.debug || '';

    if (d.detected_objects && d.detected_objects.length > 0) {
      document.getElementById('objectList').innerHTML = '<strong style="color:#94a3b8;font-size:12px">🎯 Detected Objects:</strong>' +
        d.detected_objects.map(o => `<div class="object-item"><span>${o.name}</span><span style="color:#38bdf8">${o.confidence}%</span></div>`).join('');
    } else {
      document.getElementById('objectList').innerHTML = '';
    }

    if (d.alerts && d.alerts.length) {
      const box = document.getElementById('alerts-box');
      d.alerts.forEach(a => {
        totalAlerts++;
        document.getElementById('statAlerts').textContent = totalAlerts;
        const div = document.createElement('div');
        let cls = 'alert-face';
        if (a.includes('📚') || a.includes('📱') || a.includes('💻')) cls = 'alert-object';
        else if (a.includes('🔊')) cls = 'alert-audio';
        else if (a.includes('Minor') || a.includes('Eyes')) cls = 'alert-minor';
        div.className = 'alert-item ' + cls;
        div.innerHTML = '<span style="opacity:0.7;font-size:11px">[' + new Date().toLocaleTimeString() + ']</span> ' + a;
        box.insertBefore(div, box.firstChild);
      });
      while (box.children.length > 40) box.removeChild(box.lastChild);
    }
  } catch(err) { console.error('Frame error:', err); }
}

function showModal() { document.getElementById('reportModal').classList.add('show'); }
function closeModal() { document.getElementById('reportModal').classList.remove('show'); }

async function sendEmailReport() {
  try {
    const res = await fetch('/api/email_report', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({session_id, email: currentEmail})
    });
    if (res.ok) { alert('✓ Report sent to ' + currentEmail); closeModal(); }
    else { alert('Failed to send email. Try downloading instead.'); }
  } catch(err) { alert('Error: ' + err.message); }
}

async function downloadReport() {
  try {
    const res = await fetch('/api/generate_report/' + session_id);
    if (res.ok) {
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'ProctorEye_Report_' + currentUser + '.pdf';
      document.body.appendChild(a); a.click();
      URL.revokeObjectURL(url); document.body.removeChild(a);
      closeModal();
    } else { alert('Failed to generate report.'); }
  } catch(err) { alert('Error: ' + err.message); }
}
</script></body></html>"""

ADMIN_LOGIN_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proctor Eye - Admin</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:linear-gradient(135deg,#1e1b4b,#312e81);min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px}
.container{background:white;padding:40px;border-radius:20px;width:100%;max-width:400px;box-shadow:0 20px 60px rgba(0,0,0,0.5)}
h1{color:#312e81;text-align:center;margin-bottom:6px;font-size:26px}
.subtitle{text-align:center;color:#888;margin-bottom:30px;font-size:13px}
.badge{background:#312e81;color:white;padding:4px 12px;border-radius:20px;font-size:12px;display:inline-block;margin:0 auto 20px;display:block;text-align:center;width:fit-content;margin:0 auto 20px}
.form-group{margin-bottom:18px}
label{display:block;margin-bottom:6px;font-weight:600;color:#333;font-size:14px}
input{width:100%;padding:12px;border:2px solid #e0e0e0;border-radius:8px;font-size:15px}
input:focus{outline:none;border-color:#312e81}
button{width:100%;padding:14px;background:#312e81;color:white;border:none;border-radius:8px;font-weight:bold;cursor:pointer;font-size:16px;margin-top:8px}
button:hover{background:#1e1b4b}
.error{background:#fee2e2;color:#dc2626;padding:12px;border-radius:8px;margin-bottom:16px;font-size:14px}
.back{text-align:center;margin-top:16px;font-size:13px}<a{color:#312e81}
</style></head><body>
<div class="container">
  <h1>Admin Portal</h1>
  <span class="badge">Proctor Eye Administration</span>
  <p class="subtitle">Restricted access - authorized personnel only</p>
  <div id="msg"></div>
  <form id="adminForm">
    <div class="form-group"><label>Admin Username</label><input type="text" id="username" required placeholder="Enter admin username"></div>
    <div class="form-group"><label>Admin Password</label><input type="password" id="password" required placeholder="Enter admin password"></div>
    <button type="submit" id="btn">Login to Admin Panel</button>
  </form>
  <div class="back"><a href="/" style="color:#312e81">Back to main site</a></div>
</div>
<script>
document.getElementById('adminForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('btn');
  btn.textContent = 'Logging in...'; btn.disabled = true;
  try {
    const res = await fetch('/api/admin/login', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({username: document.getElementById('username').value, password: document.getElementById('password').value})});
    const data = await res.json();
    if (res.ok) { window.location.href = '/admin/dashboard'; }
    else { document.getElementById('msg').innerHTML = '<div class="error">Invalid credentials</div>'; btn.textContent='Login to Admin Panel'; btn.disabled=false; }
  } catch { document.getElementById('msg').innerHTML = '<div class="error">Connection error</div>'; btn.textContent='Login to Admin Panel'; btn.disabled=false; }
});
</script></body></html>"""

ADMIN_DASHBOARD_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Proctor Eye - Admin Dashboard</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:#0f0f23;color:white;min-height:100vh}
header{padding:15px 30px;background:#1e1b4b;display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #312e81}
.logo{font-size:20px;color:#a5b4fc;font-weight:bold}
.logout-btn{background:#ef4444;color:white;border:none;padding:8px 16px;border-radius:8px;cursor:pointer;font-weight:bold}
.container{max-width:1500px;margin:0 auto;padding:20px}
.stats-row{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}
@media(max-width:768px){.stats-row{grid-template-columns:repeat(2,1fr)}}
.stat-card{background:#1e1b4b;padding:20px;border-radius:12px;text-align:center;border:1px solid #312e81}
.stat-num{font-size:36px;font-weight:bold;color:#a5b4fc}
.stat-lbl{font-size:13px;color:#94a3b8;margin-top:4px}
.tabs{display:flex;gap:8px;margin-bottom:20px;flex-wrap:wrap}
.tab{padding:10px 20px;border:none;border-radius:8px;cursor:pointer;font-weight:bold;font-size:14px;background:#1e293b;color:#94a3b8;transition:all 0.2s}
.tab.active{background:#312e81;color:white}
.tab.live-tab{background:#064e3b;color:#6ee7b7}
.tab.live-tab.active{background:#065f46;color:white}
.panel{display:none}.panel.active{display:block}
.card{background:#1e293b;border-radius:12px;overflow:hidden;margin-bottom:20px}
.card-header{padding:16px 20px;background:#312e81;font-weight:bold;font-size:15px;display:flex;justify-content:space-between;align-items:center}
table{width:100%;border-collapse:collapse}
th{background:#1e1b4b;padding:12px 16px;text-align:left;font-size:13px;color:#a5b4fc;white-space:nowrap}
td{padding:11px 16px;border-bottom:1px solid #1e293b;font-size:13px;vertical-align:middle}
tr:hover td{background:#1e1b4b}
.badge{padding:3px 10px;border-radius:20px;font-size:11px;font-weight:bold}
.badge-active{background:#064e3b;color:#6ee7b7}
.badge-done{background:#1e3a8a;color:#93c5fd}
.badge-fail{background:#7f1d1d;color:#fca5a5}
.btn-sm{padding:5px 12px;border:none;border-radius:6px;cursor:pointer;font-size:12px;font-weight:bold;margin:2px}
.btn-pdf{background:#f59e0b;color:white}
.btn-vid{background:#8b5cf6;color:white}
.btn-view{background:#0ea5e9;color:white}
.search-bar{padding:10px 16px;background:#1e293b;border-bottom:1px solid #312e81}
.search-bar input{width:100%;padding:8px 12px;background:#0f0f23;border:1px solid #312e81;border-radius:8px;color:white;font-size:14px}
.search-bar input::placeholder{color:#64748b}
.no-data{padding:30px;text-align:center;color:#64748b}
.expand-row{background:#0f0f23;display:none}
.expand-row.show{display:table-row}
.expand-content{padding:16px}
.session-mini{background:#1e293b;padding:10px;border-radius:8px;margin:6px 0;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
/* Live Monitor */
.live-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(480px,1fr));gap:20px}
@media(max-width:600px){.live-grid{grid-template-columns:1fr}}
.live-card{background:#1e293b;border-radius:12px;overflow:hidden;border:2px solid #065f46}
.live-card-header{background:#065f46;padding:12px 16px;display:flex;justify-content:space-between;align-items:center}
.live-card-header .uname{font-weight:bold;font-size:15px;color:#6ee7b7}
.live-card-header .live-dot{width:10px;height:10px;background:#22c55e;border-radius:50%;display:inline-block;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
.live-feed{position:relative}
.live-feed img{width:100%;display:block;background:#000;min-height:200px}
.live-alerts{padding:10px 14px;max-height:160px;overflow-y:auto}
.live-alert{padding:6px 10px;margin:4px 0;border-radius:6px;font-size:12px}
.la-face{background:#7f1d1d;color:#fef2f2}
.la-obj{background:#1e3a8a;color:#bfdbfe}
.la-audio{background:#713f12;color:#fef3c7}
.la-minor{background:#374151;color:#d1d5db}
.live-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:10px 14px;background:#0f0f23}
.ls-box{text-align:center;background:#1e293b;padding:8px;border-radius:8px}
.ls-val{font-size:20px;font-weight:bold;color:#a5b4fc}
.ls-lbl{font-size:10px;color:#64748b}
.no-live{padding:60px;text-align:center;color:#64748b;font-size:16px}
.pulse-badge{background:#064e3b;color:#6ee7b7;padding:4px 12px;border-radius:20px;font-size:12px;font-weight:bold}
</style></head><body>
<header>
  <div class="logo">Proctor Eye - Admin Dashboard</div>
  <div style="display:flex;gap:10px;align-items:center">
    <span id="liveCount" class="pulse-badge">0 Live</span>
    <button class="logout-btn" onclick="adminLogout()">Logout</button>
  </div>
</header>
<div class="container">
  <div class="stats-row">
    <div class="stat-card"><div class="stat-num" id="sTotal">-</div><div class="stat-lbl">Total Users</div></div>
    <div class="stat-card"><div class="stat-num" id="sSessions">-</div><div class="stat-lbl">Total Sessions</div></div>
    <div class="stat-card"><div class="stat-num" id="sLogins">-</div><div class="stat-lbl">Total Logins</div></div>
    <div class="stat-card"><div class="stat-num" id="sLive" style="color:#6ee7b7">0</div><div class="stat-lbl">Live Now</div></div>
  </div>
  <div class="tabs">
    <button class="tab live-tab active" onclick="showTab('live', this)">&#9679; Live Monitor</button>
    <button class="tab" onclick="showTab('users', this)">Users Database</button>
    <button class="tab" onclick="showTab('sessions', this)">All Sessions</button>
    <button class="tab" onclick="showTab('history', this)">Login History</button>
  </div>

  <!-- LIVE MONITOR -->
  <div id="panel-live" class="panel active">
    <div class="card">
      <div class="card-header">
        <span>Live Proctoring Monitor</span>
        <span id="liveStatus" style="font-size:12px;color:#6ee7b7">Auto-refreshing every 2s</span>
      </div>
      <div id="liveGrid" class="live-grid" style="padding:16px">
        <div class="no-live">No active proctoring sessions right now.<br><br>When a user starts proctoring, their live feed will appear here.</div>
      </div>
    </div>
  </div>

  <!-- USERS -->
  <div id="panel-users" class="panel">
    <div class="card">
      <div class="card-header"><span>Registered Users</span></div>
      <div class="search-bar"><input type="text" id="userSearch" placeholder="Search by username or email..." oninput="filterUsers()"></div>
      <div style="overflow-x:auto">
      <table id="usersTable">
        <thead><tr><th>#</th><th>Username</th><th>Email</th><th>Phone</th><th>Registered</th><th>Sessions</th><th>Last Login</th><th>Actions</th></tr></thead>
        <tbody id="usersBody"></tbody>
      </table>
      </div>
    </div>
  </div>

  <!-- SESSIONS -->
  <div id="panel-sessions" class="panel">
    <div class="card">
      <div class="card-header"><span>All Proctoring Sessions</span></div>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Session ID</th><th>User</th><th>Start Time</th><th>Duration</th><th>Status</th><th>Face</th><th>Objects</th><th>Audio</th><th>Files</th></tr></thead>
        <tbody id="sessionsBody"></tbody>
      </table>
      </div>
    </div>
  </div>

  <!-- HISTORY -->
  <div id="panel-history" class="panel">
    <div class="card">
      <div class="card-header"><span>Recent Login History (Last 50)</span></div>
      <div style="overflow-x:auto">
      <table>
        <thead><tr><th>#</th><th>Username</th><th>Time</th><th>Status</th><th>Device</th></tr></thead>
        <tbody id="historyBody"></tbody>
      </table>
      </div>
    </div>
  </div>
</div>

<script>
let allData = {};
let liveData = {};

// ── LIVE MONITOR ──────────────────────────────────────────────────────────────
let activeSessionIds = new Set();
let framePollers = {};  // session_id -> intervalId

// Rebuilds card structure only — does NOT touch the <img> src
async function refreshLive() {
  try {
    const res = await fetch('/api/admin/live');
    if (!res.ok) return;
    const data = await res.json();
    const sessions = data.active_sessions;
    document.getElementById('sLive').textContent = sessions.length;
    document.getElementById('liveCount').textContent = sessions.length + ' Live';

    const grid = document.getElementById('liveGrid');
    if (sessions.length === 0) {
      // Stop all pollers
      Object.keys(framePollers).forEach(sid => { clearInterval(framePollers[sid]); delete framePollers[sid]; });
      activeSessionIds.clear();
      grid.innerHTML = '<div class="no-live">No active proctoring sessions right now.<br><br>When a user starts proctoring, their live feed will appear here.</div>';
      return;
    }

    const newIds = new Set(sessions.map(s => s.session_id));

    // Remove cards for ended sessions and stop their pollers
    activeSessionIds.forEach(sid => {
      if (!newIds.has(sid)) {
        const card = document.getElementById('lc-' + sid);
        if (card) card.remove();
        if (framePollers[sid]) { clearInterval(framePollers[sid]); delete framePollers[sid]; }
        activeSessionIds.delete(sid);
      }
    });

    sessions.forEach(s => {
      const sid = s.session_id;
      let card = document.getElementById('lc-' + sid);
      const isNew = !card;

      if (isNew) {
        // First time: build the full card including the img element
        card = document.createElement('div');
        card.className = 'live-card';
        card.id = 'lc-' + sid;
        card.innerHTML = `
          <div class="live-card-header">
            <span class="uname">&#128100; ${s.username}</span>
            <span><span class="live-dot"></span> LIVE</span>
          </div>
          <div class="live-feed">
            <img id="frame-${sid}" src="" alt="Connecting...">
          </div>
          <div class="live-stats" id="stats-${sid}"></div>
          <div class="live-alerts" id="alerts-${sid}">
            <div style="font-size:11px;color:#64748b;margin-bottom:6px">Recent Alerts:</div>
            <div style="color:#64748b;font-size:12px">Waiting...</div>
          </div>`;
        grid.appendChild(card);
        activeSessionIds.add(sid);

        // Start a dedicated fast frame poller for this session
        framePollers[sid] = setInterval(() => fetchFrame(sid), 500);
      }

      // Always update stats and alerts in-place (no img rebuild)
      updateCardStats(sid, s);
    });

  } catch(e) { console.error('Live refresh error:', e); }
}

function updateCardStats(sid, s) {
  const statsEl = document.getElementById('stats-' + sid);
  const alertsEl = document.getElementById('alerts-' + sid);
  if (statsEl) {
    statsEl.innerHTML = `
      <div class="ls-box"><div class="ls-val">${s.stats.faces}</div><div class="ls-lbl">Faces</div></div>
      <div class="ls-box"><div class="ls-val">${s.stats.objects}</div><div class="ls-lbl">Objects</div></div>
      <div class="ls-box"><div class="ls-val">${s.stats.audio}%</div><div class="ls-lbl">Audio</div></div>`;
  }
  if (alertsEl) {
    const alertsHtml = (s.alerts || []).slice(-6).map(a => {
      let cls = 'la-face';
      if (a.includes('Book') || a.includes('Phone') || a.includes('Laptop')) cls = 'la-obj';
      else if (a.includes('Voice') || a.includes('Audio')) cls = 'la-audio';
      else if (a.includes('Minor') || a.includes('Eyes')) cls = 'la-minor';
      return `<div class="live-alert ${cls}">${a}</div>`;
    }).join('');
    alertsEl.innerHTML = `
      <div style="font-size:11px;color:#64748b;margin-bottom:6px">Recent Alerts:</div>
      ${alertsHtml || '<div style="color:#64748b;font-size:12px">No alerts yet</div>'}`;
  }
}

// Only updates the img src — never rebuilds the element
async function fetchFrame(sessionId) {
  try {
    const res = await fetch('/api/admin/live_frame/' + sessionId);
    if (!res.ok) return;
    const data = await res.json();
    if (data.frame) {
      const img = document.getElementById('frame-' + sessionId);
      if (img) img.src = data.frame;
    }
  } catch {}
}

// ── DATA LOAD ─────────────────────────────────────────────────────────────────
async function loadData() {
  try {
    const res = await fetch('/api/admin/data');
    if (!res.ok) { window.location.href = '/admin'; return; }
    allData = await res.json();
    document.getElementById('sTotal').textContent = allData.total_users;
    document.getElementById('sSessions').textContent = allData.total_sessions;
    document.getElementById('sLogins').textContent = allData.total_logins;
    renderUsers(allData.users);
    renderSessions();
    renderHistory(allData.login_history);
  } catch(e) { console.error(e); }
}

function renderUsers(users) {
  const tbody = document.getElementById('usersBody');
  if (!users.length) { tbody.innerHTML = '<tr><td colspan="8" class="no-data">No users registered yet</td></tr>'; return; }
  tbody.innerHTML = users.map((u, i) => `
    <tr>
      <td>${i+1}</td><td><strong>${u.username}</strong></td><td>${u.email}</td>
      <td>${u.phone || '-'}</td>
      <td>${u.created_at ? u.created_at.substring(0,10) : '-'}</td>
      <td><span class="badge badge-done">${u.session_count}</span></td>
      <td style="font-size:11px">${u.last_login !== 'Never' ? u.last_login.substring(0,16).replace('T',' ') : 'Never'}</td>
      <td><button class="btn-sm btn-view" onclick="toggleSessions('${u.username}')">Sessions</button></td>
    </tr>
    <tr class="expand-row" id="exp-${u.username}">
      <td colspan="8"><div class="expand-content">
        <strong style="color:#a5b4fc">Sessions for ${u.username}:</strong>
        ${u.sessions.length ? u.sessions.map(s => `
          <div class="session-mini">
            <span style="color:#94a3b8;font-size:11px">${(s.session_id||'N/A').substring(0,14)}...</span>
            <span>${s.start_time ? s.start_time.substring(0,16).replace('T',' ') : '-'}</span>
            <span>Face:${s.face_violations||0} Obj:${s.objects_detected||0} Audio:${s.audio_violations||0}</span>
            <span class="badge ${s.status==='active'?'badge-active':'badge-done'}">${s.status||'done'}</span>
            <span>
              ${s.report_path ? `<button class="btn-sm btn-pdf" onclick="dlReport('${s.session_id||''}')">PDF</button>` : '<span style="color:#64748b;font-size:11px">No PDF</span>'}
              ${s.recording_path ? `<button class="btn-sm btn-vid" onclick="dlRecording('${s.session_id||''}')">Video</button>` : '<span style="color:#64748b;font-size:11px">No Video</span>'}
            </span>
          </div>`).join('') : '<p style="color:#64748b;padding:10px">No sessions yet</p>'}
      </div></td>
    </tr>`).join('');
}

function renderSessions() {
  const tbody = document.getElementById('sessionsBody');
  const all = allData.users.flatMap(u => u.sessions.map(s => ({...s, username: u.username})));
  if (!all.length) { tbody.innerHTML = '<tr><td colspan="9" class="no-data">No sessions yet</td></tr>'; return; }
  tbody.innerHTML = all.map(s => `
    <tr>
      <td style="font-size:11px;color:#64748b">${(s.session_id||'N/A').substring(0,12)}...</td>
      <td><strong>${s.username}</strong></td>
      <td style="font-size:11px">${s.start_time ? s.start_time.substring(0,16).replace('T',' ') : '-'}</td>
      <td>${s.duration || '-'}</td>
      <td><span class="badge ${s.status==='active'?'badge-active':'badge-done'}">${s.status||'done'}</span></td>
      <td>${s.face_violations||0}</td><td>${s.objects_detected||0}</td><td>${s.audio_violations||0}</td>
      <td>
        ${s.report_path ? `<button class="btn-sm btn-pdf" onclick="dlReport('${s.session_id||''}')">PDF</button>` : ''}
        ${s.recording_path ? `<button class="btn-sm btn-vid" onclick="dlRecording('${s.session_id||''}')">Video</button>` : ''}
      </td>
    </tr>`).join('');
}

function renderHistory(history) {
  const tbody = document.getElementById('historyBody');
  if (!history.length) { tbody.innerHTML = '<tr><td colspan="5" class="no-data">No login history</td></tr>'; return; }
  tbody.innerHTML = history.map((h, i) => `
    <tr>
      <td>${i+1}</td><td>${h.username}</td>
      <td style="font-size:11px">${h.timestamp ? h.timestamp.substring(0,16).replace('T',' ') : '-'}</td>
      <td><span class="badge ${h.status==='success'?'badge-active':'badge-fail'}">${h.status}</span></td>
      <td>${h.device||'Web'}</td>
    </tr>`).join('');
}

function filterUsers() {
  const q = document.getElementById('userSearch').value.toLowerCase();
  renderUsers(allData.users.filter(u => u.username.toLowerCase().includes(q) || u.email.toLowerCase().includes(q)));
}

function toggleSessions(username) {
  document.getElementById('exp-' + username).classList.toggle('show');
}

function showTab(name, el) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('panel-' + name).classList.add('active');
  el.classList.add('active');
}

function dlReport(sid) { window.open('/api/admin/report/' + sid, '_blank'); }
function dlRecording(sid) { window.open('/api/admin/recording/' + sid, '_blank'); }
function adminLogout() { fetch('/api/admin/logout', {method:'POST'}).then(() => window.location.href = '/admin'); }

loadData();
setInterval(loadData, 30000);
refreshLive();
setInterval(refreshLive, 3000);  // card structure refresh (not frames — frames have their own 500ms poller)
</script></body></html>"""

# ── API ROUTES ─────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def login_page(): return LOGIN_HTML

@app.get("/register", response_class=HTMLResponse)
def register_page(): return REGISTER_HTML

@app.get("/app", response_class=HTMLResponse)
def app_page(): return APP_HTML

@app.post("/api/register/send_otp")
def register_send_otp(req: EmailRequest):
    email = req.email.strip().lower()
    for u in users_db.values():
        if u.get('email', '').lower() == email:
            raise HTTPException(status_code=400, detail="Email already registered. Please login.")
    otp = generate_otp()
    otp_storage[email] = {"otp": otp, "expires": datetime.now() + timedelta(minutes=5), "purpose": "registration"}
    send_email_with_otp(email, otp, "Registration")
    return {"message": "OTP sent to email"}

@app.post("/api/register/verify_otp")
def register_verify_otp(req: RegisterOTPRequest):
    email = req.email.strip().lower()
    if email not in otp_storage:
        raise HTTPException(status_code=400, detail="No OTP found. Please request a new OTP.")
    stored = otp_storage[email]
    if datetime.now() > stored["expires"]:
        del otp_storage[email]
        raise HTTPException(status_code=400, detail="OTP expired. Please register again.")
    if stored["otp"] != req.otp.strip():
        raise HTTPException(status_code=400, detail="Invalid OTP. Please check and try again.")
    if req.username in users_db:
        raise HTTPException(status_code=400, detail="Username already taken. Choose another.")
    users_db[req.username] = {
        "password": hash_password(req.password),
        "email": email, "phone": req.phone,
        "created_at": datetime.now().isoformat(), "session_count": 0
    }
    save_users()
    del otp_storage[email]
    return {"message": "Registration successful"}

@app.post("/api/login")
def login(req: LoginRequest, response: Response):
    email = req.email.strip().lower()
    user, username = None, None
    for uname, data in users_db.items():
        if data.get('email', '').lower() == email:
            user, username = data, uname
            break
    if not user:
        raise HTTPException(status_code=401, detail="Email not registered. Please register first.")
    if user['password'] != hash_password(req.password):
        login_history.append({"username": username, "timestamp": datetime.now().isoformat(), "status": "failed", "ip": "N/A", "device": "Web"})
        save_login_history()
        raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")
    token = generate_token()
    active_sessions[token] = {"username": username, "email": email, "login_time": datetime.now()}
    login_history.append({"username": username, "timestamp": datetime.now().isoformat(), "status": "success", "ip": "N/A", "device": "Web"})
    save_login_history()
    response.set_cookie(key="session_token", value=token, httponly=True, max_age=86400)
    return {"message": "Login successful", "username": username}

@app.get("/api/check_auth")
def check_auth(session_token: str = Cookie(None)):
    if not session_token or session_token not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    s = active_sessions[session_token]
    return {"username": s["username"], "email": s["email"]}

@app.post("/api/logout")
def logout(response: Response, session_token: str = Cookie(None)):
    if session_token and session_token in active_sessions:
        del active_sessions[session_token]
    response.delete_cookie("session_token")
    return {"message": "Logged out"}

@app.post("/api/analyze")
def analyze(req: AnalyzeRequest, session_token: str = Cookie(None)):
    if not session_token or session_token not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    username = active_sessions[session_token]["username"]
    header, encoded = req.image.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    h, w = img_bgr.shape[:2]

    session = get_proctoring_session(req.session_id)
    buf = get_detection_buffer(req.session_id)
    session["frame_count"] += 1
    session["stats"]["total_frames"] += 1
    session["username"] = username
    alerts = []
    detected_object_info = []

    # ── FACE DETECTION (OpenCV DNN SSD) ───────────────────────────────────────
    faces = detect_faces_dnn(img_bgr, h, w)
    face_bbox = None

    if len(faces) == 0:
        buf["no_face"] += 1
        buf["multi_face"] = 0
        if buf["no_face"] >= FACE_CONFIRM_FRAMES:
            alerts.append("⚠️ No Face Detected")
            session["stats"]["face_violations"] += 1
            if buf["no_face"] == FACE_CONFIRM_FRAMES:  # log once per streak
                session_reports[req.session_id]["alerts"].append(
                    {"time": datetime.now(), "type": "Face", "message": "No face detected"})
    elif len(faces) >= 2:
        buf["no_face"] = 0
        buf["multi_face"] += 1
        if buf["multi_face"] >= MULTI_FACE_CONFIRM:
            alerts.append("⚠️ Multiple Faces Detected")
            session["stats"]["face_violations"] += 1
            if buf["multi_face"] == MULTI_FACE_CONFIRM:
                session_reports[req.session_id]["alerts"].append(
                    {"time": datetime.now(), "type": "Face", "message": f"{len(faces)} faces detected"})
    else:
        buf["no_face"] = 0
        buf["multi_face"] = 0

    if len(faces) >= 1:
        # Use the largest face as the primary subject
        (x, y, fw, fh) = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = x + fw / 2, y + fh / 2
        face_bbox = (x, y, fw, fh)

        # Position check
        if not (w * 0.10 < cx < w * 0.90 and h * 0.10 < cy < h * 0.90):
            alerts.append("⚠️ Face Not Centered")
            session["stats"]["face_violations"] += 1

        # Size check
        ratio = (fw * fh) / (w * h)
        if ratio > 0.35:
            alerts.append("⚠️ Too Close to Camera")
            session["stats"]["face_violations"] += 1
        elif ratio < 0.015:
            alerts.append("⚠️ Too Far from Camera")
            session["stats"]["face_violations"] += 1

        # Gaze direction via eye region analysis
        gaze = estimate_gaze(img_bgr, face_bbox, h, w)
        if gaze:
            alerts.append(f"⚠️ {gaze}")
            session["stats"]["eye_violations"] += 1

        # Head movement — only alert on significant movement (not jitter)
        if session["prev_face_cx"] is not None:
            dist = math.sqrt((cx - session["prev_face_cx"]) ** 2 + (cy - session["prev_face_cy"]) ** 2)
            # Normalize by face size to be resolution-independent
            norm_dist = dist / (fw + 1e-6)
            if norm_dist > 0.20:  # moved more than 20% of face width
                dx, dy = cx - session["prev_face_cx"], cy - session["prev_face_cy"]
                d = "Right" if abs(dx) > abs(dy) and dx > 0 else \
                    "Left"  if abs(dx) > abs(dy) else \
                    "Down"  if dy > 0 else "Up"
                alerts.append(f"⚠️ Head Turned {d}")
                session["stats"]["movement_violations"] += 1
        session["prev_face_cx"], session["prev_face_cy"] = cx, cy

    # ── OBJECT DETECTION (YOLOv8s + temporal confirmation) ────────────────────
    detected_objects = detect_objects_yolo(img_bgr, face_bbox, h, w)
    current_classes = {obj['class'] for obj in detected_objects}

    # Increment counters for seen objects, decrement for unseen
    for cls in list(buf["objects"].keys()):
        if cls not in current_classes:
            buf["objects"][cls] = max(0, buf["objects"][cls] - 1)
    for obj in detected_objects:
        cls = obj['class']
        buf["objects"][cls] = buf["objects"].get(cls, 0) + 1

    confirmed_objects = {cls for cls, cnt in buf["objects"].items() if cnt >= OBJECT_CONFIRM_FRAMES}

    book_alerted = mobile_alerted = False
    for obj in detected_objects:
        cn, conf, dn = obj['class'], obj['confidence'], obj['display_name']
        if cn not in confirmed_objects:
            continue  # not confirmed yet
        detected_object_info.append({'name': dn, 'confidence': int(conf * 100)})
        if cn == 'book' and not book_alerted:
            book_alerted = True
            alerts.append(f"📚 Book Detected ({int(conf*100)}%)")
            session["stats"]["book_detections"] += 1
            session_reports[req.session_id]["alerts"].append(
                {"time": datetime.now(), "type": "Object", "message": f"Book ({int(conf*100)}%)"})
        elif cn == 'cell phone' and not mobile_alerted:
            mobile_alerted = True
            alerts.append(f"📱 Phone Detected ({int(conf*100)}%)")
            session["stats"]["mobile_detections"] += 1
            session_reports[req.session_id]["alerts"].append(
                {"time": datetime.now(), "type": "Object", "message": f"Phone ({int(conf*100)}%)"})
        elif cn not in ('book', 'cell phone'):
            alerts.append(f"{dn} ({int(conf*100)}%)")
            session["stats"]["other_objects"] += 1

    # Audio detection
    if req.audio_level > 0.30:
        alerts.append(f"🔊 Voice Detected ({int(req.audio_level*100)}%)")
        session["stats"]["audio_violations"] += 1
        session_reports[req.session_id]["alerts"].append({"time": datetime.now(), "type": "Audio", "message": f"Voice detected ({int(req.audio_level*100)}%)"})

    # Save to DB
    if req.session_id not in sessions_db:
        sessions_db[req.session_id] = {"username": username, "start_time": session["start_time"].isoformat(),
            "face_violations": 0, "eye_violations": 0, "movement_violations": 0,
            "objects_detected": 0, "audio_violations": 0, "status": "active",
            "report_path": "", "recording_path": "", "session_id": req.session_id}
    sessions_db[req.session_id].update({
        "face_violations": session["stats"]["face_violations"],
        "eye_violations": session["stats"]["eye_violations"],
        "movement_violations": session["stats"]["movement_violations"],
        "objects_detected": session["stats"]["book_detections"] + session["stats"]["mobile_detections"] + session["stats"]["other_objects"],
        "audio_violations": session["stats"]["audio_violations"]
    })
    save_sessions()

    curr = set(alerts)
    new_alerts = list(curr - session["prev_alerts"])
    session["prev_alerts"] = curr.copy()

    # Store live frame for admin monitoring — compress to reduce payload size
    try:
        small = cv2.resize(img_bgr, (480, 270))  # 480p thumbnail
        _, buf_enc = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 60])
        thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf_enc).decode()
    except:
        thumb_b64 = req.image  # fallback to original if resize fails

    live_frames[req.session_id] = {
        "username": username,
        "frame": thumb_b64,
        "alerts": list(curr),
        "stats": {
            "faces": len(faces),
            "objects": len(detected_objects),
            "audio": int(req.audio_level * 100),
            "frame_count": session["frame_count"],
            "face_violations": session["stats"]["face_violations"],
            "audio_violations": session["stats"]["audio_violations"],
            "objects_detected": session["stats"]["book_detections"] + session["stats"]["mobile_detections"] + session["stats"]["other_objects"]
        },
        "detected_objects": detected_object_info,
        "timestamp": datetime.now().isoformat()
    }

    return {
        "faces": len(faces), "objects": len(detected_objects),
        "alerts": new_alerts, "frame_count": session["frame_count"],
        "debug": f"Frame:{session['frame_count']} | Faces:{len(faces)} | Objects:{len(detected_objects)} | Audio:{int(req.audio_level*100)}%",
        "detected_objects": detected_object_info
    }

@app.get("/api/generate_report/{session_id}")
def generate_report_endpoint(session_id: str, session_token: str = Cookie(None)):
    if not session_token or session_token not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    username = active_sessions[session_token]["username"]
    if session_id in sessions_db:
        sessions_db[session_id]["status"] = "completed"
        sessions_db[session_id]["end_time"] = datetime.now().isoformat()
        if session_id in proctoring_sessions:
            dur = datetime.now() - proctoring_sessions[session_id]["start_time"]
            sessions_db[session_id]["duration"] = str(dur).split('.')[0]
        save_sessions()
    filename = generate_pdf_report(session_id, username)
    if filename and os.path.exists(filename):
        if session_id in sessions_db:
            sessions_db[session_id]["report_path"] = filename
            save_sessions()
        return FileResponse(filename, media_type='application/pdf', filename=os.path.basename(filename))
    raise HTTPException(status_code=500, detail="Report generation failed")

@app.post("/api/email_report")
def email_report(req: EmailReportRequest, session_token: str = Cookie(None)):
    if not session_token or session_token not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    username = active_sessions[session_token]["username"]
    filename = generate_pdf_report(req.session_id, username)
    if filename and os.path.exists(filename):
        if req.session_id in sessions_db:
            sessions_db[req.session_id]["report_path"] = filename
            save_sessions()
        send_email_with_report(req.email, filename, username)
        return {"message": "Report sent to email"}
    raise HTTPException(status_code=500, detail="Failed to generate report")

@app.post("/api/upload_recording")
def upload_recording(req: VideoChunkRequest, session_token: str = Cookie(None)):
    """Save recorded video from browser"""
    if not session_token or session_token not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    username = active_sessions[session_token]["username"]
    try:
        video_data = base64.b64decode(req.chunk.split(",")[-1])
        rec_path = os.path.join(RECORDINGS_DIR, f"rec_{username}_{req.session_id}.webm")
        with open(rec_path, 'wb') as f:
            f.write(video_data)
        if req.session_id in sessions_db:
            sessions_db[req.session_id]["recording_path"] = rec_path
            save_sessions()
        return {"message": "Recording saved"}
    except Exception as e:
        return {"error": str(e)}

# ── ADMIN ROUTES ───────────────────────────────────────────────────────────────
@app.get("/admin", response_class=HTMLResponse)
def admin_login_page():
    return ADMIN_LOGIN_HTML

@app.get("/admin/dashboard", response_class=HTMLResponse)
def admin_dashboard_page(admin_token: str = Cookie(None)):
    if not admin_token or admin_token not in admin_sessions:
        from fastapi.responses import RedirectResponse
        return RedirectResponse(url="/admin")
    return ADMIN_DASHBOARD_HTML

@app.post("/api/admin/login")
def admin_login(req: AdminLoginRequest, response: Response):
    if req.username != ADMIN_USERNAME or req.password != ADMIN_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid admin credentials")
    token = generate_token()
    admin_sessions[token] = {"username": ADMIN_USERNAME, "login_time": datetime.now()}
    response.set_cookie(key="admin_token", value=token, httponly=True, max_age=86400)
    return {"message": "Admin login successful"}

@app.post("/api/admin/logout")
def admin_logout(response: Response, admin_token: str = Cookie(None)):
    if admin_token and admin_token in admin_sessions:
        del admin_sessions[admin_token]
    response.delete_cookie("admin_token")
    return {"message": "Logged out"}

@app.get("/api/admin/data")
def admin_get_data(admin_token: str = Cookie(None)):
    if not admin_token or admin_token not in admin_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    users_list = []
    for uname, udata in users_db.items():
        user_sessions = {sid: sdata for sid, sdata in sessions_db.items() if sdata.get("username") == uname}
        user_logins = [l for l in login_history if l.get("username") == uname]
        users_list.append({
            "username": uname,
            "email": udata.get("email", ""),
            "phone": udata.get("phone", ""),
            "created_at": udata.get("created_at", ""),
            "session_count": len(user_sessions),
            "last_login": user_logins[-1]["timestamp"] if user_logins else "Never",
            "sessions": list(user_sessions.values())
        })
    return {
        "users": users_list,
        "total_users": len(users_db),
        "total_sessions": len(sessions_db),
        "total_logins": len(login_history),
        "login_history": login_history[-50:][::-1]
    }

@app.get("/api/admin/report/{session_id}")
def admin_get_report(session_id: str, admin_token: str = Cookie(None)):
    if not admin_token or admin_token not in admin_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if session_id not in sessions_db:
        raise HTTPException(status_code=404, detail="Session not found")
    sdata = sessions_db[session_id]
    report_path = sdata.get("report_path", "")
    if report_path and os.path.exists(report_path):
        return FileResponse(report_path, media_type='application/pdf', filename=os.path.basename(report_path))
    # Try to generate it
    username = sdata.get("username", "unknown")
    if session_id in session_reports:
        filename = generate_pdf_report(session_id, username)
        if filename and os.path.exists(filename):
            sessions_db[session_id]["report_path"] = filename
            save_sessions()
            return FileResponse(filename, media_type='application/pdf', filename=os.path.basename(filename))
    raise HTTPException(status_code=404, detail="Report not available")

@app.get("/api/admin/recording/{session_id}")
def admin_get_recording(session_id: str, admin_token: str = Cookie(None)):
    if not admin_token or admin_token not in admin_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if session_id not in sessions_db:
        raise HTTPException(status_code=404, detail="Session not found")
    rec_path = sessions_db[session_id].get("recording_path", "")
    if rec_path and os.path.exists(rec_path):
        return FileResponse(rec_path, media_type='video/webm', filename=os.path.basename(rec_path))
    raise HTTPException(status_code=404, detail="Recording not available")

@app.get("/api/admin/live")
def admin_live_sessions(admin_token: str = Cookie(None)):
    """Returns all currently active live sessions with latest frame"""
    if not admin_token or admin_token not in admin_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    # Clean up stale frames (older than 10 seconds = user stopped)
    now = datetime.now()
    active = {}
    for sid, data in live_frames.items():
        try:
            ts = datetime.fromisoformat(data["timestamp"])
            if (now - ts).total_seconds() < 10:
                active[sid] = {k: v for k, v in data.items() if k != "frame"}
                active[sid]["session_id"] = sid
        except:
            pass
    return {"active_sessions": list(active.values()), "count": len(active)}

@app.get("/api/admin/live_frame/{session_id}")
def admin_live_frame(session_id: str, admin_token: str = Cookie(None)):
    """Returns the latest frame for a specific session"""
    if not admin_token or admin_token not in admin_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if session_id not in live_frames:
        raise HTTPException(status_code=404, detail="No live feed for this session")
    data = live_frames[session_id]
    try:
        ts = datetime.fromisoformat(data["timestamp"])
        if (datetime.now() - ts).total_seconds() > 10:
            raise HTTPException(status_code=404, detail="Session no longer active")
    except:
        pass
    return data

# ── STARTUP ────────────────────────────────────────────────────────────────────
def open_browser():
    webbrowser.open("http://127.0.0.1:8000")

if __name__ == "__main__":
    import uvicorn
    local_ip = get_local_ip()
    print("\n" + "="*60)
    print("PROCTOR EYE - AI Exam Proctoring System")
    print("="*60)
    print(f"\nLocal:   http://127.0.0.1:8000")
    print(f"Network: http://{local_ip}:8000")
    print("\nFeatures: Registration/Login, YOLO Detection, Audio, PDF Reports")
    print("="*60 + "\n")
    threading.Timer(1.5, open_browser).start()
    uvicorn.run(app, host="0.0.0.0", port=8000)
