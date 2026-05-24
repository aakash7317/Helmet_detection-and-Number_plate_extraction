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

from detect import HelmetPlateDetector, CONFIG

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

_detector_cache = {}
_detector_lock  = threading.Lock()

def get_detector(conf=0.5, iou=0.45, save=True):
    key = (conf, iou, save)
    with _detector_lock:
        if key not in _detector_cache:
            cfg = {**CONFIG, "conf_threshold": conf, "iou_threshold": iou, "save_violations": save}
            _detector_cache[key] = HelmetPlateDetector(cfg)
        return _detector_cache[key]

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>VisionGuard — Helmet & Plate Detection</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500;700&family=Bebas+Neue&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#060810;
  --bg2:#0a0d16;
  --surface:#0f1320;
  --surface2:#141929;
  --border:#1e2535;
  --border2:#252d42;
  --cyan:#00e5ff;
  --cyan2:#00b4cc;
  --amber:#ffb300;
  --red:#ff3d57;
  --green:#00e676;
  --text:#e2e8f8;
  --text2:#8892aa;
  --text3:#4a5568;
  --font:'Space Grotesk',sans-serif;
  --mono:'JetBrains Mono',monospace;
  --display:'Bebas Neue',cursive;
  --r:8px;
}

html{scroll-behavior:smooth}
body{
  background:var(--bg);
  color:var(--text);
  font-family:var(--font);
  min-height:100vh;
  overflow-x:hidden;
}

/* ── Scanline overlay ── */
body::before{
  content:'';
  position:fixed;inset:0;
  background:repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,229,255,.012) 2px,rgba(0,229,255,.012) 4px);
  pointer-events:none;z-index:9999;
}

/* ── Grid bg ── */
body::after{
  content:'';
  position:fixed;inset:0;
  background-image:
    linear-gradient(rgba(0,229,255,.04) 1px,transparent 1px),
    linear-gradient(90deg,rgba(0,229,255,.04) 1px,transparent 1px);
  background-size:48px 48px;
  pointer-events:none;z-index:0;
}

.app{position:relative;z-index:1;display:flex;min-height:100vh}

/* ══════════════ SIDEBAR ══════════════ */
.sidebar{
  width:280px;min-width:280px;
  background:linear-gradient(180deg,var(--bg2) 0%,var(--surface) 100%);
  border-right:1px solid var(--border);
  display:flex;flex-direction:column;
  padding:0;
  position:sticky;top:0;height:100vh;overflow-y:auto;
}

.sidebar-brand{
  padding:28px 24px 24px;
  border-bottom:1px solid var(--border);
  position:relative;overflow:hidden;
}
.sidebar-brand::before{
  content:'';position:absolute;top:-40px;right:-40px;
  width:120px;height:120px;
  background:radial-gradient(circle,rgba(0,229,255,.15) 0%,transparent 70%);
}
.brand-badge{
  display:inline-flex;align-items:center;gap:6px;
  background:rgba(0,229,255,.08);border:1px solid rgba(0,229,255,.2);
  border-radius:4px;padding:4px 10px;
  font-size:10px;font-family:var(--mono);letter-spacing:2px;
  color:var(--cyan);text-transform:uppercase;margin-bottom:14px;
}
.brand-badge .dot{width:6px;height:6px;border-radius:50%;background:var(--cyan);
  box-shadow:0 0 8px var(--cyan);animation:pulse 2s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

.brand-title{font-family:var(--display);font-size:36px;letter-spacing:2px;line-height:1;
  background:linear-gradient(135deg,#fff 0%,var(--cyan) 100%);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}
.brand-sub{font-size:11px;color:var(--text2);letter-spacing:.5px;margin-top:6px;font-weight:300}

.sidebar-section{padding:20px 24px;border-bottom:1px solid var(--border)}
.section-label{
  font-size:9px;font-weight:700;letter-spacing:3px;text-transform:uppercase;
  color:var(--text3);margin-bottom:16px;display:flex;align-items:center;gap:8px;
}
.section-label::after{content:'';flex:1;height:1px;background:var(--border)}

/* Controls */
.ctrl-row{margin-bottom:18px}
.ctrl-label{
  display:flex;justify-content:space-between;align-items:center;
  font-size:11px;color:var(--text2);margin-bottom:10px;font-weight:500;
}
.ctrl-label .val{
  font-family:var(--mono);font-size:11px;color:var(--cyan);
  background:rgba(0,229,255,.08);padding:2px 8px;border-radius:4px;
}
input[type=range]{
  -webkit-appearance:none;width:100%;height:3px;
  background:linear-gradient(90deg,var(--cyan) 0%,var(--border2) 0%);
  border-radius:99px;outline:none;cursor:pointer;
}
input[type=range]::-webkit-slider-thumb{
  -webkit-appearance:none;width:16px;height:16px;border-radius:50%;
  background:var(--bg);border:2px solid var(--cyan);
  box-shadow:0 0 10px rgba(0,229,255,.5);cursor:pointer;
}

.toggle-row{
  display:flex;align-items:center;justify-content:space-between;
  font-size:12px;color:var(--text);
}
.toggle{position:relative;width:44px;height:24px;flex-shrink:0}
.toggle input{opacity:0;width:0;height:0}
.tslider{
  position:absolute;inset:0;
  background:var(--border2);border-radius:99px;cursor:pointer;transition:.25s;
  border:1px solid var(--border2);
}
.tslider::before{
  content:'';position:absolute;width:18px;height:18px;border-radius:50%;
  background:#fff;left:2px;top:2px;transition:.25s;
}
.toggle input:checked+.tslider{background:rgba(0,229,255,.2);border-color:var(--cyan)}
.toggle input:checked+.tslider::before{transform:translateX(20px);background:var(--cyan);box-shadow:0 0 8px var(--cyan)}

/* Stats */
.stat-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.stat-box{
  background:rgba(0,0,0,.3);border:1px solid var(--border);border-radius:var(--r);
  padding:12px 14px;
}
.stat-box .num{
  font-family:var(--display);font-size:28px;letter-spacing:1px;
  color:var(--cyan);line-height:1;
}
.stat-box .lbl{font-size:10px;color:var(--text3);margin-top:4px;font-weight:500;letter-spacing:.5px}

.sidebar-footer{
  margin-top:auto;padding:16px 24px;
  border-top:1px solid var(--border);
  font-size:10px;color:var(--text3);line-height:1.7;font-family:var(--mono);
}
.sidebar-footer span{color:var(--cyan)}

/* ══════════════ MAIN ══════════════ */
.main{flex:1;display:flex;flex-direction:column;min-width:0}

.topbar{
  border-bottom:1px solid var(--border);
  padding:0 40px;
  background:rgba(10,13,22,.8);
  backdrop-filter:blur(12px);
  position:sticky;top:0;z-index:100;
  display:flex;align-items:stretch;
}
.topbar-left{flex:1;padding:20px 0}
.topbar-left h2{
  font-family:var(--display);font-size:24px;letter-spacing:2px;color:var(--text);
}
.topbar-left p{font-size:12px;color:var(--text2);margin-top:2px;font-weight:300}
.topbar-right{
  display:flex;align-items:center;gap:8px;padding:16px 0;
}
.sys-badge{
  display:flex;align-items:center;gap:6px;padding:6px 12px;
  background:rgba(0,230,118,.06);border:1px solid rgba(0,230,118,.2);
  border-radius:4px;font-size:10px;font-family:var(--mono);color:var(--green);letter-spacing:1px;
}
.sys-badge .d{width:5px;height:5px;border-radius:50%;background:var(--green);
  box-shadow:0 0 6px var(--green);animation:pulse 1.5s infinite}

.tabs{display:flex;gap:0;border-left:1px solid var(--border)}
.tab-btn{
  padding:0 24px;font-family:var(--font);font-size:12px;font-weight:600;
  background:none;border:none;border-right:1px solid var(--border);
  color:var(--text2);cursor:pointer;
  display:flex;align-items:center;gap:8px;
  transition:.15s;letter-spacing:.3px;
  position:relative;
}
.tab-btn::after{
  content:'';position:absolute;bottom:0;left:0;right:0;height:2px;
  background:var(--cyan);transform:scaleX(0);transition:.2s;
}
.tab-btn.active{color:var(--text)}
.tab-btn.active::after{transform:scaleX(1)}
.tab-btn:hover:not(.active){color:var(--text);background:rgba(255,255,255,.02)}
.tab-icon{font-size:14px}

.content{padding:36px 40px;flex:1}
.tab-panel{display:none}
.tab-panel.active{display:block}

/* ── Upload zones ── */
.upload-zone{
  border:1px dashed var(--border2);border-radius:12px;
  padding:48px 32px;text-align:center;cursor:pointer;
  transition:.2s;position:relative;overflow:hidden;
  background:linear-gradient(135deg,var(--surface) 0%,var(--bg2) 100%);
}
.upload-zone::before{
  content:'';position:absolute;inset:0;
  background:radial-gradient(ellipse at 50% 100%,rgba(0,229,255,.06) 0%,transparent 70%);
}
.upload-zone:hover,.upload-zone.dragover{
  border-color:var(--cyan);
  background:linear-gradient(135deg,rgba(0,229,255,.05) 0%,var(--bg2) 100%);
}
.upload-zone input[type=file]{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.upload-icon{
  width:64px;height:64px;border-radius:16px;margin:0 auto 16px;
  background:rgba(0,229,255,.08);border:1px solid rgba(0,229,255,.15);
  display:grid;place-items:center;font-size:28px;
  position:relative;z-index:1;
}
.upload-zone h3{font-size:16px;font-weight:600;margin-bottom:6px;position:relative;z-index:1}
.upload-zone p{font-size:12px;color:var(--text2);position:relative;z-index:1}
.upload-zone .formats{
  display:inline-flex;gap:6px;margin-top:14px;position:relative;z-index:1;
}
.fmt-tag{
  font-size:10px;font-family:var(--mono);
  background:rgba(0,229,255,.08);border:1px solid rgba(0,229,255,.15);
  color:var(--cyan);padding:3px 8px;border-radius:4px;
}

/* ── Toolbar ── */
.toolbar{display:flex;align-items:center;gap:12px;margin-top:20px}
.btn{
  display:inline-flex;align-items:center;gap:8px;padding:10px 22px;
  border-radius:var(--r);font-family:var(--font);font-size:12px;font-weight:600;
  cursor:pointer;border:none;transition:.15s;letter-spacing:.3px;
}
.btn-primary{
  background:linear-gradient(135deg,var(--cyan) 0%,var(--cyan2) 100%);
  color:#000;
}
.btn-primary:hover{box-shadow:0 0 20px rgba(0,229,255,.4);transform:translateY(-1px)}
.btn-primary:disabled{opacity:.35;cursor:not-allowed;transform:none;box-shadow:none}
.btn-ghost{
  background:transparent;border:1px solid var(--border2);color:var(--text2);
}
.btn-ghost:hover{border-color:var(--cyan);color:var(--cyan)}
.file-chip{
  display:flex;align-items:center;gap:8px;
  background:rgba(0,229,255,.06);border:1px solid rgba(0,229,255,.15);
  border-radius:var(--r);padding:8px 14px;
  font-size:12px;font-family:var(--mono);color:var(--cyan);
}

/* ── Results ── */
.result-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:28px}
.result-pane{
  background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;
}
.result-pane-head{
  padding:12px 18px;border-bottom:1px solid var(--border);
  display:flex;align-items:center;justify-content:space-between;
}
.result-pane-head .label{
  font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase;color:var(--text3);
  display:flex;align-items:center;gap:8px;
}
.result-pane-head .label::before{content:'';width:6px;height:6px;border-radius:50%;background:var(--border2)}
.result-pane-head.active .label::before{background:var(--cyan);box-shadow:0 0 8px var(--cyan)}
.result-pane img{width:100%;height:auto;display:block}
.result-pane .placeholder{
  height:240px;display:grid;place-items:center;
  font-size:12px;color:var(--text3);font-family:var(--mono);
}

/* ── Alerts ── */
.alert{
  border-radius:var(--r);padding:14px 18px;font-size:13px;margin-top:16px;
  display:flex;align-items:flex-start;gap:12px;font-weight:500;
}
.alert-danger{
  background:rgba(255,61,87,.08);border:1px solid rgba(255,61,87,.25);color:#ff8096;
}
.alert-success{
  background:rgba(0,230,118,.08);border:1px solid rgba(0,230,118,.25);color:#69f0ae;
}

/* ── Violation cards ── */
.vio-list{margin-top:16px;display:flex;flex-direction:column;gap:10px}
.vio-card{
  background:var(--surface2);
  border:1px solid rgba(255,61,87,.2);border-left:3px solid var(--red);
  border-radius:var(--r);padding:16px 20px;
  display:flex;align-items:center;justify-content:space-between;
  animation:slideIn .3s ease;
}
@keyframes slideIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
.vio-card .vio-num{
  font-size:9px;color:var(--text3);font-family:var(--mono);letter-spacing:2px;margin-bottom:6px;
}
.vio-card .plate{
  font-family:var(--mono);font-size:20px;font-weight:700;letter-spacing:4px;
  color:var(--amber);text-shadow:0 0 20px rgba(255,179,0,.3);
}
.vio-card .conf-wrap{text-align:right}
.vio-card .conf-label{font-size:9px;color:var(--text3);font-family:var(--mono);letter-spacing:1px;margin-bottom:6px}
.conf-ring{
  width:48px;height:48px;border-radius:50%;
  background:conic-gradient(var(--cyan) 0%,var(--border) 0%);
  display:grid;place-items:center;
  position:relative;
}
.conf-ring::before{
  content:attr(data-v);
  position:absolute;font-size:10px;font-family:var(--mono);font-weight:700;color:var(--cyan);
}

/* ── Loading ── */
.loading-overlay{text-align:center;padding:60px 0;display:none}
.loader{
  width:48px;height:48px;border:2px solid var(--border);border-top-color:var(--cyan);
  border-radius:50%;animation:spin .8s linear infinite;margin:0 auto 16px;
}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-overlay p{font-size:12px;color:var(--text2);font-family:var(--mono)}

/* ── Video ── */
.video-stream{
  background:var(--surface);border:1px solid var(--border);border-radius:12px;
  overflow:hidden;margin-top:24px;
}
.video-stream img{width:100%;display:block}
.video-hud{
  padding:14px 20px;border-top:1px solid var(--border);
  display:flex;align-items:center;justify-content:space-between;
  background:rgba(0,0,0,.4);
}
.video-hud .hud-stat{font-size:11px;font-family:var(--mono);color:var(--text2)}
.video-hud .hud-stat span{color:var(--cyan);font-weight:700}
.prog-track{
  height:3px;background:var(--border);margin-top:14px;border-radius:99px;overflow:hidden;
}
.prog-fill{
  height:100%;
  background:linear-gradient(90deg,var(--cyan),var(--amber),var(--red));
  width:0%;transition:width .3s;
}

/* ── Table ── */
.table-wrap{
  overflow-x:auto;border:1px solid var(--border);border-radius:12px;margin-top:20px;
}
table{width:100%;border-collapse:collapse;font-size:12px}
thead tr{background:rgba(0,0,0,.4)}
th{
  padding:12px 16px;text-align:left;font-size:10px;font-weight:700;letter-spacing:2px;
  text-transform:uppercase;color:var(--text3);border-bottom:1px solid var(--border);
  font-family:var(--mono);
}
td{
  padding:12px 16px;border-bottom:1px solid rgba(30,37,53,.6);color:var(--text);vertical-align:middle;
  font-size:12px;
}
tr:last-child td{border-bottom:none}
tr:hover td{background:rgba(0,229,255,.025)}

/* ── Misc ── */
.mt-20{margin-top:20px}
.row{display:flex;align-items:center;gap:10px}
.badge{
  display:inline-flex;align-items:center;gap:6px;
  padding:4px 10px;border-radius:4px;font-size:10px;font-weight:700;
  font-family:var(--mono);letter-spacing:1px;
}
.badge-cyan{background:rgba(0,229,255,.1);color:var(--cyan);border:1px solid rgba(0,229,255,.2)}
.badge-red{background:rgba(255,61,87,.1);color:var(--red);border:1px solid rgba(255,61,87,.2)}

/* ── Hero scan line animation ── */
.scan-wrapper{position:relative;overflow:hidden}
.scan-line{
  position:absolute;left:0;right:0;height:2px;
  background:linear-gradient(90deg,transparent,var(--cyan),transparent);
  animation:scan 3s linear infinite;opacity:0.6;
  display:none;
}
@keyframes scan{from{top:-2px}to{top:100%}}
.scanning .scan-line{display:block}

@media(max-width:1024px){
  .result-grid{grid-template-columns:1fr}
  .sidebar{width:240px;min-width:240px}
  .content{padding:24px 24px}
  .topbar{padding:0 24px}
}
@media(max-width:720px){
  .app{flex-direction:column}
  .sidebar{width:100%;height:auto;position:relative}
  .tabs{overflow-x:auto}
  .tab-btn{padding:0 16px;font-size:11px}
}
</style>
</head>
<body>
<div class="app">

<!-- ════════════ SIDEBAR ════════════ -->
<aside class="sidebar">
  <div class="sidebar-brand">
    <div class="brand-badge"><span class="dot"></span>SYSTEM ONLINE</div>
    <div class="brand-title">VisionGuard</div>
    <div class="brand-sub">Helmet & Plate Detection System · YOLOv8 + EasyOCR</div>
  </div>

  <div class="sidebar-section">
    <div class="section-label">Model Config</div>
    <div class="ctrl-row">
      <div class="ctrl-label">Confidence Threshold <span class="val" id="conf-val">0.50</span></div>
      <input type="range" id="conf" min="0.1" max="1" step="0.05" value="0.5"
        oninput="this.style.backgroundSize=(this.value-0.1)/(1-0.1)*100+'% 100%';document.getElementById('conf-val').textContent=parseFloat(this.value).toFixed(2)"/>
    </div>
    <div class="ctrl-row">
      <div class="ctrl-label">IoU Threshold <span class="val" id="iou-val">0.45</span></div>
      <input type="range" id="iou" min="0.1" max="1" step="0.05" value="0.45"
        oninput="this.style.backgroundSize=(this.value-0.1)/(1-0.1)*100+'% 100%';document.getElementById('iou-val').textContent=parseFloat(this.value).toFixed(2)"/>
    </div>
    <div class="toggle-row">
      <span style="font-size:12px">Save Violations to Log</span>
      <label class="toggle">
        <input type="checkbox" id="save-vio" checked/>
        <span class="tslider"></span>
      </label>
    </div>
  </div>

  <div class="sidebar-section">
    <div class="section-label">Session Stats</div>
    <div class="stat-grid">
      <div class="stat-box">
        <div class="num" id="stat-scanned">0</div>
        <div class="lbl">SCANNED</div>
      </div>
      <div class="stat-box">
        <div class="num" id="stat-violations" style="color:var(--red)">0</div>
        <div class="lbl">VIOLATIONS</div>
      </div>
    </div>
  </div>

  <div class="sidebar-section">
    <div class="section-label">Stack</div>
    <div style="display:flex;flex-direction:column;gap:8px">
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:11px">
        <span style="color:var(--text2)">Detection</span>
        <span class="badge badge-cyan">YOLOv8</span>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:11px">
        <span style="color:var(--text2)">OCR Engine</span>
        <span class="badge badge-cyan">EasyOCR</span>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:11px">
        <span style="color:var(--text2)">Backend</span>
        <span class="badge badge-cyan">Flask</span>
      </div>
      <div style="display:flex;align-items:center;justify-content:space-between;font-size:11px">
        <span style="color:var(--text2)">Vision</span>
        <span class="badge badge-cyan">OpenCV</span>
      </div>
    </div>
  </div>

  <div class="sidebar-footer">
    Powered by <span>deep learning</span><br>
    Real-time traffic enforcement AI<br>
    <span>© VisionGuard 2025</span>
  </div>
</aside>

<!-- ════════════ MAIN ════════════ -->
<main class="main">

  <div class="topbar">
    <div class="topbar-left">
      <h2>TRAFFIC ENFORCEMENT CONSOLE</h2>
      <p>AI-powered helmet violation detection & number plate extraction</p>
    </div>
    <div class="topbar-right">
      <div class="sys-badge"><span class="d"></span>LIVE</div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="image"><span class="tab-icon">⬡</span> IMAGE</button>
      <button class="tab-btn" data-tab="video"><span class="tab-icon">◈</span> VIDEO</button>
      <button class="tab-btn" data-tab="log"><span class="tab-icon">≡</span> LOG</button>
    </div>
  </div>

  <div class="content">

    <!-- ══ IMAGE TAB ══ -->
    <div class="tab-panel active" id="tab-image">

      <div class="upload-zone scan-wrapper" id="img-dropzone">
        <div class="scan-line"></div>
        <input type="file" id="img-file" accept=".jpg,.jpeg,.png,.bmp"/>
        <div class="upload-icon">📷</div>
        <h3>Drop an image here</h3>
        <p>or click to browse from your device</p>
        <div class="formats">
          <span class="fmt-tag">JPG</span>
          <span class="fmt-tag">PNG</span>
          <span class="fmt-tag">BMP</span>
        </div>
      </div>

      <div class="toolbar">
        <button class="btn btn-primary" id="img-run-btn" disabled onclick="runImage()">
          ▶ RUN DETECTION
        </button>
        <button class="btn btn-ghost" onclick="resetImage()">↺ RESET</button>
        <div id="img-chip" style="display:none" class="file-chip">
          <span>📄</span><span id="img-filename"></span>
        </div>
      </div>

      <div class="loading-overlay" id="img-loading">
        <div class="loader"></div>
        <p>ANALYZING FRAME · PLEASE WAIT</p>
      </div>

      <div id="img-results" style="display:none">
        <div class="result-grid">
          <div class="result-pane">
            <div class="result-pane-head">
              <span class="label">ORIGINAL INPUT</span>
            </div>
            <img id="img-original" alt="original"/>
          </div>
          <div class="result-pane">
            <div class="result-pane-head active">
              <span class="label">DETECTION OUTPUT</span>
              <span id="img-detect-badge"></span>
            </div>
            <div id="img-annotated-wrap">
              <div class="placeholder">NO RESULT YET</div>
            </div>
          </div>
        </div>
        <div id="img-alert"></div>
        <div id="img-vio-list" class="vio-list"></div>
      </div>
    </div>

    <!-- ══ VIDEO TAB ══ -->
    <div class="tab-panel" id="tab-video">

      <div class="upload-zone scan-wrapper" id="vid-dropzone">
        <div class="scan-line"></div>
        <input type="file" id="vid-file" accept=".mp4,.avi,.mov,.mkv"/>
        <div class="upload-icon">🎞</div>
        <h3>Drop a video file here</h3>
        <p>Processed frame-by-frame with live preview</p>
        <div class="formats">
          <span class="fmt-tag">MP4</span>
          <span class="fmt-tag">AVI</span>
          <span class="fmt-tag">MOV</span>
          <span class="fmt-tag">MKV</span>
        </div>
      </div>

      <div class="ctrl-row mt-20" style="max-width:380px">
        <div class="ctrl-label">Process every <span class="val" id="skip-val">2</span> frames</div>
        <input type="range" id="frame-skip" min="1" max="10" step="1" value="2"
          oninput="this.style.backgroundSize=(this.value-1)/9*100+'% 100%';document.getElementById('skip-val').textContent=this.value"/>
      </div>

      <div class="toolbar">
        <button class="btn btn-primary" id="vid-run-btn" disabled onclick="runVideo()">▶ RUN DETECTION</button>
        <button class="btn btn-ghost" id="vid-stop-btn" style="display:none" onclick="stopVideo()">■ STOP</button>
        <div id="vid-chip" style="display:none" class="file-chip">
          <span>🎞</span><span id="vid-filename"></span>
        </div>
      </div>

      <div id="vid-progress-wrap" style="display:none;margin-top:20px">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
          <span id="vid-status" style="font-size:12px;font-family:var(--mono);color:var(--text2)">INITIALIZING…</span>
          <span id="vid-vio-count" class="badge badge-red">0 VIOLATIONS</span>
        </div>
        <div class="prog-track"><div class="prog-fill" id="vid-progress-bar"></div></div>
      </div>

      <div class="video-stream" id="vid-frame-wrap" style="display:none">
        <img id="vid-frame" alt="video frame"/>
        <div class="video-hud">
          <span class="hud-stat">FRAME <span id="hud-frame">—</span></span>
          <span class="hud-stat">VIOLATIONS <span id="hud-vio">0</span></span>
          <span class="hud-stat">PROGRESS <span id="hud-prog">0%</span></span>
        </div>
      </div>
    </div>

    <!-- ══ LOG TAB ══ -->
    <div class="tab-panel" id="tab-log">
      <div class="row" style="justify-content:space-between">
        <div>
          <h3 style="font-size:16px;font-weight:700;font-family:var(--display);letter-spacing:2px">VIOLATION LOG</h3>
          <p style="font-size:12px;color:var(--text2);margin-top:2px">All detected violations with number plates</p>
        </div>
        <button class="btn btn-ghost" onclick="loadLog()">↺ REFRESH</button>
      </div>
      <div class="loading-overlay" id="log-loading"><div class="loader"></div><p>LOADING LOG…</p></div>
      <div id="log-content">
        <div class="alert alert-success mt-20" style="margin-top:20px">
          System ready. Click <strong>REFRESH</strong> to load the violation log.
        </div>
      </div>
    </div>

  </div>
</main>
</div>

<script>
let sessionScanned = 0, sessionViolations = 0;

function updateStats(vioCount) {
  sessionScanned++;
  sessionViolations += vioCount;
  document.getElementById('stat-scanned').textContent = sessionScanned;
  document.getElementById('stat-violations').textContent = sessionViolations;
}

// Tabs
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

function dropzoneSetup(dz, input, btn, chip, nameEl) {
  input.addEventListener('change', () => {
    if (input.files[0]) {
      nameEl.textContent = input.files[0].name;
      btn.disabled = false;
      chip.style.display = 'flex';
      dz.classList.add('scanning');
    }
  });
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('dragover');
    const f = e.dataTransfer.files[0]; if (!f) return;
    const dt = new DataTransfer(); dt.items.add(f);
    input.files = dt.files; nameEl.textContent = f.name; btn.disabled = false;
    chip.style.display = 'flex'; dz.classList.add('scanning');
  });
}

dropzoneSetup(
  document.getElementById('img-dropzone'), document.getElementById('img-file'),
  document.getElementById('img-run-btn'), document.getElementById('img-chip'),
  document.getElementById('img-filename')
);
dropzoneSetup(
  document.getElementById('vid-dropzone'), document.getElementById('vid-file'),
  document.getElementById('vid-run-btn'), document.getElementById('vid-chip'),
  document.getElementById('vid-filename')
);

// Range slider fill
document.querySelectorAll('input[type=range]').forEach(r => {
  const pct = (r.value - r.min) / (r.max - r.min) * 100;
  r.style.backgroundSize = pct + '% 100%';
});

// Image Detection
function resetImage() {
  document.getElementById('img-results').style.display = 'none';
  document.getElementById('img-alert').innerHTML = '';
  document.getElementById('img-vio-list').innerHTML = '';
  document.getElementById('img-file').value = '';
  document.getElementById('img-filename').textContent = '';
  document.getElementById('img-chip').style.display = 'none';
  document.getElementById('img-run-btn').disabled = true;
  document.getElementById('img-dropzone').classList.remove('scanning');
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

    const wrap = document.getElementById('img-annotated-wrap');
    wrap.innerHTML = '';
    const img = document.createElement('img');
    img.src = 'data:image/jpeg;base64,' + data.image;
    img.alt = 'detection result';
    wrap.appendChild(img);

    const badge = document.getElementById('img-detect-badge');
    badge.innerHTML = data.count > 0
      ? `<span class="badge badge-red">${data.count} VIOLATION${data.count>1?'S':''}</span>`
      : `<span class="badge badge-cyan">CLEAR</span>`;

    const alertEl = document.getElementById('img-alert');
    const listEl  = document.getElementById('img-vio-list');
    listEl.innerHTML = '';

    if (data.count > 0) {
      alertEl.innerHTML = `<div class="alert alert-danger">🚨 <strong>${data.count} helmet violation(s)</strong> detected. Number plates extracted below.</div>`;
      data.violations.forEach((v, i) => {
        const pct = Math.round(v.ocr_conf * 100);
        const deg = Math.round(pct * 3.6);
        listEl.innerHTML += `
          <div class="vio-card">
            <div>
              <div class="vio-num">VIOLATION · #${String(i+1).padStart(3,'0')}</div>
              <div class="plate">${v.plate}</div>
            </div>
            <div class="conf-wrap">
              <div class="conf-label">OCR CONF</div>
              <div class="conf-ring" style="background:conic-gradient(var(--cyan) ${deg}deg,var(--border) ${deg}deg)" data-v="${pct}%"></div>
            </div>
          </div>`;
      });
    } else {
      alertEl.innerHTML = `<div class="alert alert-success">✅ <strong>No violations detected.</strong> All riders compliant.</div>`;
    }
    updateStats(data.count);
  } catch(e) {
    document.getElementById('img-loading').style.display = 'none';
    document.getElementById('img-alert').innerHTML = `<div class="alert alert-danger">⚠ Error: ${e.message}</div>`;
    document.getElementById('img-results').style.display = 'block';
  }
  document.getElementById('img-run-btn').disabled = false;
}

// Video Detection
let vidAbort = null;
let frameCount = 0;

function stopVideo() {
  if (vidAbort) { vidAbort.abort(); vidAbort = null; }
}

async function runVideo() {
  const file = document.getElementById('vid-file').files[0];
  if (!file) return;
  frameCount = 0;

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
  progBar.style.width = '0%'; countEl.textContent = '0 VIOLATIONS';
  statusEl.textContent = 'PROCESSING FRAMES…';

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
            statusEl.textContent = `COMPLETE · ${obj.total_violations} TOTAL VIOLATIONS`;
            progBar.style.width = '100%';
            countEl.textContent = obj.total_violations + ' VIOLATIONS';
            document.getElementById('hud-prog').textContent = '100%';
            updateStats(obj.total_violations);
          } else {
            frameCount++;
            frameImg.src = 'data:image/jpeg;base64,' + obj.frame;
            const pct = (obj.progress * 100).toFixed(1);
            progBar.style.width = pct + '%';
            countEl.textContent = obj.total_so_far + ' VIOLATIONS';
            document.getElementById('hud-frame').textContent = frameCount;
            document.getElementById('hud-vio').textContent = obj.total_so_far;
            document.getElementById('hud-prog').textContent = pct + '%';
          }
        } catch(_) {}
      }
    }
  } catch(e) {
    statusEl.textContent = e.name === 'AbortError' ? 'STOPPED BY USER' : 'ERROR: ' + e.message;
  }
  runBtn.disabled = false; stopBtn.style.display = 'none'; vidAbort = null;
}

// Log
async function loadLog() {
  const content = document.getElementById('log-content');
  const loading = document.getElementById('log-loading');
  loading.style.display = 'block'; content.innerHTML = '';
  try {
    const res  = await fetch('/log');
    const data = await res.json();
    loading.style.display = 'none';
    if (!data.records.length) {
      content.innerHTML = '<div class="alert alert-success mt-20" style="margin-top:20px">No violations logged yet. Run a detection first.</div>';
      return;
    }
    const thead = '<tr>' + data.columns.map(c => '<th>' + c + '</th>').join('') + '</tr>';
    const tbody = data.records.map(r =>
      '<tr>' + data.columns.map(c => {
        const val = r[c] || '—';
        if (c === 'saved_image' && r[c])
          return `<td><a href="/log/image/${encodeURIComponent(r[c])}" target="_blank" style="color:var(--cyan);text-decoration:none;font-family:var(--mono);font-size:11px">📷 VIEW</a></td>`;
        if (c.toLowerCase().includes('plate'))
          return `<td><span style="font-family:var(--mono);letter-spacing:2px;color:var(--amber);font-weight:700">${val}</span></td>`;
        return `<td>${val}</td>`;
      }).join('') + '</tr>'
    ).join('');
    content.innerHTML =
      `<div class="row mt-20" style="margin-top:16px">
        <span class="badge badge-cyan">${data.records.length} RECORDS</span>
      </div>
      <div class="table-wrap"><table><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>`;
  } catch(e) {
    loading.style.display = 'none';
    content.innerHTML = `<div class="alert alert-danger" style="margin-top:20px">Error loading log: ${e.message}</div>`;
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
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)