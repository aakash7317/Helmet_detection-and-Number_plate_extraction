"""
"""

# import streamlit as st
# import cv2, numpy as np, tempfile, os, time
# from pathlib import Path
# from detect import HelmetPlateDetector, CONFIG

# # ─── Page Config ──────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="Helmet & Plate Detection",
#     page_icon="🪖",
#     layout="wide"
# )

# # ─── Sidebar ──────────────────────────────────────────────────────────────────
# with st.sidebar:
#     st.image("https://img.icons8.com/color/96/000000/motorcycle-helmet.png", width=80)
#     st.title("Settings")

#     conf    = st.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)
#     iou     = st.slider("IoU Threshold",        0.1, 1.0, 0.45, 0.05)
#     save_v  = st.checkbox("Save Violations", value=True)

#     st.markdown("---")
#     st.markdown("### About")
#     st.info(
#         "This app detects **helmet violations** on two-wheeler riders and "
#         "extracts the **number plate** using deep learning (YOLOv8 + EasyOCR)."
#     )

# # ─── Load detector (cached) ───────────────────────────────────────────────────
# @st.cache_resource
# def load_detector(conf, iou, save):
#     cfg = {**CONFIG, "conf_threshold": conf, "iou_threshold": iou, "save_violations": save}
#     return HelmetPlateDetector(cfg)

# # ─── Header ───────────────────────────────────────────────────────────────────
# st.title("🪖 Helmet Detection & Number Plate Extraction")
# st.caption("AI-powered traffic violation detection using YOLOv8 + EasyOCR")

# tab1, tab2, tab3 = st.tabs(["📷 Image", "🎞️ Video", "📊 Violation Log"])

# # ─── Tab 1: Image ─────────────────────────────────────────────────────────────
# with tab1:
#     uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png","bmp"])
#     if uploaded:
#         file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
#         frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("Original")
#             st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)

#         with st.spinner("Running detection..."):
#             detector = load_detector(conf, iou, save_v)
#             annotated, violations = detector.process_frame(frame)

#         with col2:
#             st.subheader("Detection Result")
#             st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_column_width=True)

#         if violations:
#             st.error(f"🚨 {len(violations)} violation(s) detected!")
#             for i, v in enumerate(violations, 1):
#                 st.metric(f"Violation {i} – Number Plate",
#                           v["plate"] or "NOT DETECTED",
#                           f"OCR confidence: {v['ocr_conf']:.0%}")
#         else:
#             st.success("✅ No violations detected.")

# # ─── Tab 2: Video ─────────────────────────────────────────────────────────────
# with tab2:
#     vid_file = st.file_uploader("Upload a video", type=["mp4","avi","mov","mkv"])
#     frame_skip = st.slider("Process every N frames", 1, 10, 2)

#     if vid_file and st.button("▶ Run Detection"):
#         tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
#         tmp.write(vid_file.read())
#         tmp.flush()

#         cap      = cv2.VideoCapture(tmp.name)
#         stframe  = st.empty()
#         vio_box  = st.empty()
#         progress = st.progress(0)

#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
#         detector     = load_detector(conf, iou, save_v)
#         fid          = 0
#         all_vio      = []

#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break
#             if fid % frame_skip == 0:
#                 annotated, violations = detector.process_frame(frame, fid)
#                 all_vio.extend(violations)
#                 stframe.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
#                               channels="RGB", use_column_width=True)
#                 vio_box.warning(f"Total violations so far: **{len(all_vio)}**")
#             fid += 1
#             progress.progress(min(fid / total_frames, 1.0))

#         cap.release()
#         os.unlink(tmp.name)
#         st.success(f"Done! Total violations: {len(all_vio)}")

# # ─── Tab 3: Violation Log ─────────────────────────────────────────────────────
# with tab3:
#     log_path = CONFIG["log_csv"]
#     if os.path.exists(log_path):
#         import pandas as pd
#         df = pd.read_csv(log_path)
#         st.subheader(f"Violations Log ({len(df)} records)")
#         st.dataframe(df, use_container_width=True)

#         # Show saved images
#         img_paths = df["saved_image"].dropna().tolist()
#         if img_paths:
#             st.subheader("Violation Snapshots")
#             cols = st.columns(3)
#             for i, p in enumerate(img_paths[-9:]):
#                 if os.path.exists(p):
#                     img = cv2.imread(p)
#                     cols[i % 3].image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
#                                       caption=Path(p).name)
#     else:
#         st.info("No violation log found yet. Run detection first.")
import os
import cv2
import base64
import csv
import numpy as np
import tempfile
import threading
import json
from pathlib import Path
from flask import Flask, request, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename

# Import your existing detector
from detect import HelmetPlateDetector, CONFIG

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB

# ─── Detector Cache ────────────────────────────────────────────────────────────
_detector_cache = {}
_detector_lock  = threading.Lock()

def get_detector(conf=0.5, iou=0.45, save=True):
    key = (conf, iou, save)
    with _detector_lock:
        if key not in _detector_cache:
            cfg = {**CONFIG, "conf_threshold": conf, "iou_threshold": iou, "save_violations": save}
            _detector_cache[key] = HelmetPlateDetector(cfg)
        return _detector_cache[key]

# ─── Embedded HTML ─────────────────────────────────────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Helmet & Plate Detection</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#0b0d11;--surface:#13161d;--surface2:#1c2029;--border:#252930;
  --accent:#f5c518;--accent2:#ff6b2b;--text:#e8eaf0;--muted:#6b7280;
  --danger:#ef4444;--success:#22c55e;--radius:10px;
  --font-display:'Syne',sans-serif;--font-mono:'DM Mono',monospace;
}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:var(--font-display);min-height:100vh;overflow-x:hidden}
.shell{display:flex;min-height:100vh}

/* Sidebar */
.sidebar{width:260px;min-width:260px;background:var(--surface);border-right:1px solid var(--border);
  display:flex;flex-direction:column;padding:28px 20px 24px;gap:32px;
  position:sticky;top:0;height:100vh;overflow-y:auto}
.sidebar-logo{display:flex;align-items:center;gap:12px}
.sidebar-logo .icon{width:44px;height:44px;background:var(--accent);border-radius:10px;
  display:grid;place-items:center;font-size:22px;flex-shrink:0}
.sidebar-logo h1{font-size:15px;font-weight:800;line-height:1.25;letter-spacing:-.3px}
.sidebar-logo span{color:var(--muted);font-size:11px;font-weight:400}
.settings-label{font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--muted);margin-bottom:16px}
.setting-row{margin-bottom:20px}
.setting-row label{font-size:12px;color:var(--muted);display:flex;justify-content:space-between;margin-bottom:8px}
.setting-row label span{color:var(--accent);font-family:var(--font-mono);font-size:12px}
input[type=range]{-webkit-appearance:none;width:100%;height:4px;background:var(--border);border-radius:99px;outline:none;cursor:pointer}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;
  background:var(--accent);border:2px solid var(--bg);box-shadow:0 0 0 2px var(--accent)}
.toggle-row{display:flex;align-items:center;justify-content:space-between;font-size:13px;color:var(--text)}
.toggle{position:relative;width:40px;height:22px}
.toggle input{opacity:0;width:0;height:0}
.toggle-slider{position:absolute;inset:0;background:var(--border);border-radius:99px;cursor:pointer;transition:.2s}
.toggle-slider::before{content:'';position:absolute;width:16px;height:16px;border-radius:50%;
  background:#fff;left:3px;top:3px;transition:.2s}
.toggle input:checked+.toggle-slider{background:var(--accent)}
.toggle input:checked+.toggle-slider::before{transform:translateX(18px)}
.about-box{background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);
  padding:14px;font-size:12px;color:var(--muted);line-height:1.6}
.about-box strong{color:var(--accent)}

/* Main */
.main{flex:1;display:flex;flex-direction:column;min-width:0}
.topbar{border-bottom:1px solid var(--border);padding:22px 36px 0}
.topbar-head{margin-bottom:20px}
.topbar-head h2{font-size:22px;font-weight:800;letter-spacing:-.5px}
.topbar-head p{font-size:13px;color:var(--muted);margin-top:4px}
.tabs{display:flex;gap:2px}
.tab-btn{padding:10px 20px;font-family:var(--font-display);font-size:13px;font-weight:700;
  background:none;border:none;color:var(--muted);cursor:pointer;border-bottom:2px solid transparent;transition:.15s}
.tab-btn.active{color:var(--accent);border-bottom-color:var(--accent)}
.tab-btn:hover:not(.active){color:var(--text)}
.content{padding:32px 36px;flex:1}
.tab-panel{display:none}
.tab-panel.active{display:block}

/* Dropzone */
.dropzone{border:2px dashed var(--border);border-radius:var(--radius);padding:48px 24px;
  text-align:center;cursor:pointer;transition:.2s;position:relative}
.dropzone:hover,.dropzone.dragover{border-color:var(--accent);background:rgba(245,197,24,.04)}
.dropzone input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.dropzone .dz-icon{font-size:36px;margin-bottom:12px}
.dropzone h3{font-size:15px;font-weight:700;margin-bottom:6px}
.dropzone p{font-size:12px;color:var(--muted)}

/* Buttons */
.btn{display:inline-flex;align-items:center;gap:8px;padding:10px 22px;border-radius:var(--radius);
  font-family:var(--font-display);font-size:13px;font-weight:700;cursor:pointer;border:none;transition:.15s}
.btn-primary{background:var(--accent);color:#000}
.btn-primary:hover{background:#ffd84d}
.btn-primary:disabled{opacity:.45;cursor:not-allowed}
.btn-outline{background:none;border:1px solid var(--border);color:var(--text)}
.btn-outline:hover{border-color:var(--accent);color:var(--accent)}

/* Result grid */
.result-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:24px}
.result-card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden}
.result-card-head{padding:12px 16px;border-bottom:1px solid var(--border);font-size:12px;font-weight:700;
  letter-spacing:.5px;text-transform:uppercase;color:var(--muted)}
.result-card img{width:100%;height:auto;display:block}

/* Alerts */
.alert{border-radius:var(--radius);padding:14px 16px;font-size:13px;margin-top:16px;
  display:flex;align-items:flex-start;gap:10px}
.alert-danger{background:rgba(239,68,68,.1);border:1px solid rgba(239,68,68,.25);color:#fca5a5}
.alert-success{background:rgba(34,197,94,.1);border:1px solid rgba(34,197,94,.25);color:#86efac}
.alert-info{background:rgba(245,197,24,.07);border:1px solid rgba(245,197,24,.2);color:#fde68a}

/* Violation cards */
.violation-list{margin-top:16px;display:flex;flex-direction:column;gap:10px}
.vio-card{background:var(--surface2);border:1px solid rgba(239,68,68,.25);border-radius:var(--radius);
  padding:14px 18px;display:flex;align-items:center;justify-content:space-between}
.vio-card .plate{font-family:var(--font-mono);font-size:18px;font-weight:500;letter-spacing:2px;color:var(--accent)}
.vio-card .conf{font-size:11px;color:var(--muted)}

/* Video */
.video-frame-wrap{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);overflow:hidden;margin-top:20px}
.video-frame-wrap img{width:100%;display:block}
.progress-bar-wrap{background:var(--border);border-radius:99px;height:6px;margin-top:12px;overflow:hidden}
.progress-bar{height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:99px;width:0%;transition:width .2s}

/* Table */
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:var(--radius);margin-top:20px}
table{width:100%;border-collapse:collapse;font-size:12px}
thead tr{background:var(--surface2)}
th{padding:12px 14px;text-align:left;font-weight:700;font-size:11px;letter-spacing:.5px;
  text-transform:uppercase;color:var(--muted);border-bottom:1px solid var(--border)}
td{padding:11px 14px;border-bottom:1px solid rgba(37,41,48,.8);color:var(--text);vertical-align:middle}
tr:last-child td{border-bottom:none}
tr:hover td{background:rgba(255,255,255,.02)}

/* Spinner */
.spinner{width:32px;height:32px;border:3px solid var(--border);border-top-color:var(--accent);
  border-radius:50%;animation:spin .7s linear infinite;margin:0 auto 12px}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-msg{text-align:center;color:var(--muted);font-size:13px;padding:40px 0}

/* Misc */
.mt-16{margin-top:16px}
.flex-row{display:flex;align-items:center;gap:12px}
.badge{display:inline-block;padding:3px 9px;border-radius:99px;font-size:11px;font-weight:700;
  background:rgba(245,197,24,.15);color:var(--accent)}
.badge-danger{background:rgba(239,68,68,.15);color:#f87171}

@media(max-width:900px){
  .sidebar{width:200px;min-width:200px}
  .result-grid{grid-template-columns:1fr}
  .content{padding:20px 18px}
  .topbar{padding:16px 18px 0}
}
@media(max-width:640px){
  .shell{flex-direction:column}
  .sidebar{width:100%;height:auto;position:relative}
}
</style>
</head>
<body>
<div class="shell">

<!-- Sidebar -->
<aside class="sidebar">
  <div class="sidebar-logo">
    <div class="icon">&#x1FA96;</div>
    <div><h1>Helmet &amp; Plate<br>Detection</h1><span>YOLOv8 + EasyOCR</span></div>
  </div>
  <div>
    <div class="settings-label">Settings</div>
    <div class="setting-row">
      <label>Confidence Threshold <span id="conf-val">0.50</span></label>
      <input type="range" id="conf" min="0.1" max="1" step="0.05" value="0.5"
             oninput="document.getElementById('conf-val').textContent=parseFloat(this.value).toFixed(2)"/>
    </div>
    <div class="setting-row">
      <label>IoU Threshold <span id="iou-val">0.45</span></label>
      <input type="range" id="iou" min="0.1" max="1" step="0.05" value="0.45"
             oninput="document.getElementById('iou-val').textContent=parseFloat(this.value).toFixed(2)"/>
    </div>
    <div class="toggle-row">
      <span>Save Violations</span>
      <label class="toggle">
        <input type="checkbox" id="save-vio" checked/>
        <span class="toggle-slider"></span>
      </label>
    </div>
  </div>
  <div class="about-box">
    Detects <strong>helmet violations</strong> on two-wheeler riders and extracts the
    <strong>number plate</strong> using deep learning.
  </div>
</aside>

<!-- Main -->
<main class="main">
  <div class="topbar">
    <div class="topbar-head">
      <h2>Traffic Violation Detection</h2>
      <p>AI-powered helmet &amp; number plate analysis</p>
    </div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="image">&#x1F4F7; Image</button>
      <button class="tab-btn" data-tab="video">&#x1F39E; Video</button>
      <button class="tab-btn" data-tab="log">&#x1F4CA; Violation Log</button>
    </div>
  </div>

  <div class="content">

    <!-- IMAGE TAB -->
    <div class="tab-panel active" id="tab-image">
      <div class="dropzone" id="img-dropzone">
        <input type="file" id="img-file" accept=".jpg,.jpeg,.png,.bmp"/>
        <div class="dz-icon">&#x1F5BC;</div>
        <h3>Upload an Image</h3>
        <p>JPG, PNG, BMP &mdash; click or drag &amp; drop</p>
      </div>
      <div class="flex-row mt-16">
        <button class="btn btn-primary" id="img-run-btn" disabled onclick="runImage()">&#9654; Run Detection</button>
        <button class="btn btn-outline" onclick="resetImage()">&#8634; Reset</button>
        <span id="img-filename" style="font-size:12px;color:var(--muted)"></span>
      </div>
      <div id="img-loading" class="loading-msg" style="display:none">
        <div class="spinner"></div>Running detection&hellip;
      </div>
      <div id="img-results" style="display:none">
        <div class="result-grid">
          <div class="result-card">
            <div class="result-card-head">Original</div>
            <img id="img-original" alt="original"/>
          </div>
          <div class="result-card">
            <div class="result-card-head">Detection Result</div>
            <img id="img-annotated" alt="annotated"/>
          </div>
        </div>
        <div id="img-alert"></div>
        <div id="img-vio-list" class="violation-list"></div>
      </div>
    </div>

    <!-- VIDEO TAB -->
    <div class="tab-panel" id="tab-video">
      <div class="dropzone" id="vid-dropzone">
        <input type="file" id="vid-file" accept=".mp4,.avi,.mov,.mkv"/>
        <div class="dz-icon">&#x1F3AC;</div>
        <h3>Upload a Video</h3>
        <p>MP4, AVI, MOV, MKV &mdash; click or drag &amp; drop</p>
      </div>
      <div class="setting-row mt-16" style="max-width:360px">
        <label>Process every N frames <span id="skip-val">2</span></label>
        <input type="range" id="frame-skip" min="1" max="10" step="1" value="2"
               oninput="document.getElementById('skip-val').textContent=this.value"/>
      </div>
      <div class="flex-row">
        <button class="btn btn-primary" id="vid-run-btn" disabled onclick="runVideo()">&#9654; Run Detection</button>
        <button class="btn btn-outline" id="vid-stop-btn" style="display:none" onclick="stopVideo()">&#9632; Stop</button>
        <span id="vid-filename" style="font-size:12px;color:var(--muted)"></span>
      </div>
      <div id="vid-progress-wrap" style="display:none;margin-top:16px">
        <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:6px">
          <span id="vid-status">Processing&hellip;</span>
          <span id="vid-vio-count" class="badge badge-danger">0 violations</span>
        </div>
        <div class="progress-bar-wrap"><div class="progress-bar" id="vid-progress-bar"></div></div>
      </div>
      <div class="video-frame-wrap" id="vid-frame-wrap" style="display:none">
        <img id="vid-frame" alt="video frame"/>
      </div>
    </div>

    <!-- LOG TAB -->
    <div class="tab-panel" id="tab-log">
      <div class="flex-row">
        <h3 style="font-size:15px;font-weight:700">Violation Log</h3>
        <button class="btn btn-outline" onclick="loadLog()">&#8634; Refresh</button>
      </div>
      <div id="log-loading" class="loading-msg" style="display:none">
        <div class="spinner"></div>Loading log&hellip;
      </div>
      <div id="log-content">
        <div class="alert alert-info mt-16">Click <strong>Refresh</strong> to load the violation log.</div>
      </div>
    </div>

  </div>
</main>
</div>

<script>
// Tab switching
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    if (btn.dataset.tab === 'log') loadLog();
  });
});

const getConf = () => parseFloat(document.getElementById('conf').value);
const getIou  = () => parseFloat(document.getElementById('iou').value);
const getSave = () => document.getElementById('save-vio').checked;

function dropzoneSetup(dz, input, btn, nameEl) {
  input.addEventListener('change', () => {
    if (input.files[0]) { nameEl.textContent = input.files[0].name; btn.disabled = false; }
  });
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('dragover');
    const f = e.dataTransfer.files[0]; if (!f) return;
    const dt = new DataTransfer(); dt.items.add(f);
    input.files = dt.files; nameEl.textContent = f.name; btn.disabled = false;
  });
}

dropzoneSetup(
  document.getElementById('img-dropzone'), document.getElementById('img-file'),
  document.getElementById('img-run-btn'),  document.getElementById('img-filename')
);
dropzoneSetup(
  document.getElementById('vid-dropzone'), document.getElementById('vid-file'),
  document.getElementById('vid-run-btn'),  document.getElementById('vid-filename')
);

// Image Detection
function resetImage() {
  document.getElementById('img-results').style.display = 'none';
  document.getElementById('img-alert').innerHTML = '';
  document.getElementById('img-vio-list').innerHTML = '';
  document.getElementById('img-file').value = '';
  document.getElementById('img-filename').textContent = '';
  document.getElementById('img-run-btn').disabled = true;
}

async function runImage() {
  const file = document.getElementById('img-file').files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => { document.getElementById('img-original').src = e.target.result; };
  reader.readAsDataURL(file);

  document.getElementById('img-loading').style.display = 'block';
  document.getElementById('img-results').style.display = 'none';
  document.getElementById('img-run-btn').disabled = true;

  const fd = new FormData();
  fd.append('file', file); fd.append('conf', getConf());
  fd.append('iou', getIou()); fd.append('save', getSave());

  try {
    const res  = await fetch('/detect/image', { method:'POST', body:fd });
    const data = await res.json();
    document.getElementById('img-loading').style.display = 'none';
    document.getElementById('img-results').style.display = 'block';
    document.getElementById('img-annotated').src = 'data:image/jpeg;base64,' + data.image;

    const alertEl = document.getElementById('img-alert');
    const listEl  = document.getElementById('img-vio-list');
    listEl.innerHTML = '';
    if (data.count > 0) {
      alertEl.innerHTML = `<div class="alert alert-danger">&#x1F6A8; <strong>${data.count}</strong> violation(s) detected!</div>`;
      data.violations.forEach((v, i) => {
        listEl.innerHTML += `
          <div class="vio-card">
            <div>
              <div style="font-size:11px;color:var(--muted);margin-bottom:4px">VIOLATION ${i+1} &mdash; NUMBER PLATE</div>
              <div class="plate">${v.plate}</div>
            </div>
            <div class="conf">OCR confidence<br><strong style="color:var(--text)">${(v.ocr_conf*100).toFixed(0)}%</strong></div>
          </div>`;
      });
    } else {
      alertEl.innerHTML = `<div class="alert alert-success">&#x2705; No violations detected.</div>`;
    }
  } catch(e) {
    document.getElementById('img-loading').style.display = 'none';
    document.getElementById('img-alert').innerHTML = `<div class="alert alert-danger">&#x274C; Error: ${e.message}</div>`;
    document.getElementById('img-results').style.display = 'block';
  }
  document.getElementById('img-run-btn').disabled = false;
}

// Video Detection
let vidAbort = null;

function stopVideo() {
  if (vidAbort) { vidAbort.abort(); vidAbort = null; }
}

async function runVideo() {
  const file = document.getElementById('vid-file').files[0];
  if (!file) return;

  const runBtn    = document.getElementById('vid-run-btn');
  const stopBtn   = document.getElementById('vid-stop-btn');
  const progWrap  = document.getElementById('vid-progress-wrap');
  const progBar   = document.getElementById('vid-progress-bar');
  const statusEl  = document.getElementById('vid-status');
  const countEl   = document.getElementById('vid-vio-count');
  const frameWrap = document.getElementById('vid-frame-wrap');
  const frameImg  = document.getElementById('vid-frame');

  runBtn.disabled = true; stopBtn.style.display = 'inline-flex';
  progWrap.style.display = 'block'; frameWrap.style.display = 'block';
  progBar.style.width = '0%'; countEl.textContent = '0 violations';
  statusEl.textContent = 'Processing\u2026';

  const fd = new FormData();
  fd.append('file', file); fd.append('conf', getConf());
  fd.append('iou', getIou()); fd.append('save', getSave());
  fd.append('frame_skip', document.getElementById('frame-skip').value);

  vidAbort = new AbortController();
  try {
    const res = await fetch('/detect/video', { method:'POST', body:fd, signal:vidAbort.signal });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream:true });
      const lines = buf.split('\n'); buf = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const obj = JSON.parse(line);
          if (obj.done) {
            statusEl.textContent = 'Done! Total violations: ' + obj.total_violations;
            progBar.style.width = '100%';
            countEl.textContent = obj.total_violations + ' violations';
          } else {
            frameImg.src = 'data:image/jpeg;base64,' + obj.frame;
            progBar.style.width = (obj.progress * 100).toFixed(1) + '%';
            countEl.textContent = obj.total_so_far + ' violations';
          }
        } catch(_) {}
      }
    }
  } catch(e) {
    statusEl.textContent = e.name === 'AbortError' ? 'Stopped.' : 'Error: ' + e.message;
  }
  runBtn.disabled = false; stopBtn.style.display = 'none'; vidAbort = null;
}

// Violation Log
async function loadLog() {
  const content = document.getElementById('log-content');
  const loading = document.getElementById('log-loading');
  loading.style.display = 'block'; content.innerHTML = '';
  try {
    const res  = await fetch('/log');
    const data = await res.json();
    loading.style.display = 'none';
    if (!data.records.length) {
      content.innerHTML = '<div class="alert alert-info mt-16">No violation log found yet. Run detection first.</div>';
      return;
    }
    const thead = '<tr>' + data.columns.map(c => '<th>' + c + '</th>').join('') + '</tr>';
    const tbody = data.records.map(r =>
      '<tr>' + data.columns.map(c => {
        const val = r[c] || '';
        if (c === 'saved_image' && val)
          return '<td><a href="/log/image/' + encodeURIComponent(val) + '" target="_blank" style="color:var(--accent);text-decoration:none">&#x1F4F7; View</a></td>';
        if (c.toLowerCase().includes('plate'))
          return '<td><span style="font-family:var(--font-mono);letter-spacing:1px;color:var(--accent)">' + val + '</span></td>';
        return '<td>' + val + '</td>';
      }).join('') + '</tr>'
    ).join('');
    content.innerHTML =
      '<div class="flex-row mt-16"><span class="badge">' + data.records.length + ' records</span></div>' +
      '<div class="table-wrap"><table><thead>' + thead + '</thead><tbody>' + tbody + '</tbody></table></div>';
  } catch(e) {
    loading.style.display = 'none';
    content.innerHTML = '<div class="alert alert-danger mt-16">Error loading log: ' + e.message + '</div>';
  }
}
</script>
</body>
</html>"""

# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return HTML


@app.route("/detect/image", methods=["POST"])
def detect_image():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    conf = float(request.form.get("conf", 0.5))
    iou  = float(request.form.get("iou",  0.45))
    save = request.form.get("save", "true").lower() == "true"

    file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
    frame      = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    detector              = get_detector(conf, iou, save)
    annotated, violations = detector.process_frame(frame)

    _, buf  = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_b64 = base64.b64encode(buf).decode("utf-8")

    vio_list = [
        {"plate": v.get("plate") or "NOT DETECTED",
         "ocr_conf": round(float(v.get("ocr_conf", 0)), 4)}
        for v in violations
    ]

    return jsonify({"image": img_b64, "violations": vio_list, "count": len(vio_list)})


@app.route("/detect/video", methods=["POST"])
def detect_video():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file       = request.files["file"]
    conf       = float(request.form.get("conf", 0.5))
    iou        = float(request.form.get("iou",  0.45))
    save       = request.form.get("save", "true").lower() == "true"
    frame_skip = int(request.form.get("frame_skip", 2))

    suffix   = Path(secure_filename(file.filename)).suffix or ".mp4"
    tmp      = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    file.save(tmp.name)
    tmp_path = tmp.name

    detector = get_detector(conf, iou, save)

    def generate():
        cap          = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        fid          = 0
        all_vio      = []
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                if fid % frame_skip == 0:
                    annotated, violations = detector.process_frame(frame, fid)
                    all_vio.extend(violations)
                    _, buf  = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    img_b64 = base64.b64encode(buf).decode("utf-8")
                    vio_list = [
                        {"plate": v.get("plate") or "NOT DETECTED",
                         "ocr_conf": round(float(v.get("ocr_conf", 0)), 4)}
                        for v in violations
                    ]
                    yield json.dumps({
                        "frame":        img_b64,
                        "violations":   vio_list,
                        "total_so_far": len(all_vio),
                        "progress":     min(fid / total_frames, 1.0),
                    }) + "\n"
                fid += 1
        finally:
            cap.release()
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
        yield json.dumps({"done": True, "total_violations": len(all_vio)}) + "\n"

    return Response(generate(), mimetype="application/x-ndjson")


@app.route("/log")
def violation_log():
    log_path = CONFIG.get("log_csv", "violations.csv")
    if not os.path.exists(log_path):
        return jsonify({"records": [], "columns": []})
    with open(log_path, newline="", encoding="utf-8") as f:
        reader  = csv.DictReader(f)
        records = list(reader)
        columns = list(reader.fieldnames or [])
    return jsonify({"records": records, "columns": columns})


@app.route("/log/image/<path:filename>")
def log_image(filename):
    directory = os.path.dirname(filename)
    basename  = os.path.basename(filename)
    return send_from_directory(directory or ".", basename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000, debug=False, threaded=True)