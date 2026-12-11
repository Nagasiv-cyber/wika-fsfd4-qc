---
title: WIKA FSFD 4 Guided Pure Segmentation QC
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# WIKA FSFD 4 · 30-Second 4-Stage Guided Pure Segmentation QC Station

Employee-facing quality-control station for the **WIKA FSFD 4 flow switch kit**. A webcam (or a recorded video) is checked by **YOLO11m-Seg v3** instance segmentation running on an RTX 3050 6 GB inside WSL2 (`Ubuntu-22.04` / `eagle-env`).

**Pure image segmentation only** — the UI, the proof cards and the CLIs render smooth translucent masks, glowing rounded quadratic-Bezier mask contours, and non-overlapping centroid pill badges. There are **no rectangular bounding boxes** anywhere (Guided QC, Free-Explore, photo tests, proof cards, CLI output).

## The 4-stage, 30.0-second guided flow + End-of-Check "What Is Missing" readout

The operator cannot hold all items at once, so the kit is shown **one item at a time, in order**:

| Stage | Item (class) | Rule & Missing Diagnostic |
| :--- | :--- | :--- |
| 1/4 | **Flow Detector** (`flow_detector`) | Locking (or clicking **⏭ Skip Missing Stage**) **starts the 30.0 s countdown**. Missing diagnostic: `"Flow Detector (not shown)"`. |
| 2/4 | **Allen Key in Cover** (`allen_key_in_cover`) | **Blocked** live if `empty_cover_only` or `loose_allen_key` is seen. Missing diagnostic remembers the defect: `"Allen Key in Cover (empty cover shown — Allen key missing inside!)"`, `"Allen Key in Cover (loose Allen key shown — not inside cover!)"`, or `"Allen Key in Cover (not shown)"`. |
| 3/4 | **WIKA Manual** (`manual`) | Show the operating-instructions booklet. Missing diagnostic: `"WIKA Manual (not shown)"`. |
| 4/4 | **Front Plate** (`front_plate`, silver rating plate) | Missing diagnostic remembers unplated housing: `"Front Plate (flow detector housing shown without silver front plate!)"` or `"Front Plate (not shown)"`. |

* **Ergonomics & Anti-Noise Stabilization:**
  * **Stage 1 Start Gate:** requires `flow_detector` at solid confidence (`≥ 58%`) and mask area (`≥ 2.5%` of frame) held steady for **≥ 4 consecutive frames (`≥ 0.55 s`)** before locking Stage 1 and starting the 30.0 s countdown — brief open-room motion or faint background blips never trigger a set. Stages 2–4 lock smoothly after ≥ 3 steady frames (`≥ 0.45 s`).
  * **No Unattended Auto-Looping (`🔁 Auto-Advance Sets: OFF` by default):** when a set finishes (`APPROVED` or `REJECTED`), the UI holds the Final Result cleanly without auto-starting a new timed set on its own until the operator clicks **`▶ Start Next Set`** (or presses **`Space` / `Enter`**, or clicks **`👁️ View Feed (Hold Result)`**). Even if **`🔁 Auto-Advance Sets: ON`** is enabled, the camera view must clear for **≥ 4 consecutive empty frames** before Stage 1 re-arms so an item left on the desk never re-triggers a duplicate set.
  * **Guided Focus Filter (`🎯 Guided Focus Filter: ON` by default):** in 4-Stage Guided Mode, renders ONLY the active stage's target mask (plus Stage-2 / Stage-4 defect masks such as `empty_cover_only`, `loose_allen_key`, or `flow_detector` on Stage 4) and suppresses unrelated secondary classes (e.g. `cable_tie_tag`). All 7 classes render simultaneously in **Free-Explore** mode or when toggled `OFF`.
  * **60 FPS Smooth Quadratic-Bezier Canvas + Temporal Stabilization:** server-side high-resolution `retina_masks` + morphological smoothing + `TemporalMaskStabilizer` pair with monotonic `frame_seq` serialization, `reset_stream=1` stabilizer sync, closed midpoint `quadraticCurveTo` spline rendering, and 60 FPS `requestAnimationFrame` contour/centroid interpolation (with stationary deadband) for zero shaking and zero jagged corners.
  * **Debounced Banners & Locked HUD Heights:** Stage-2 / Stage-4 warning banners require **≥ 3 consecutive frames** to show and **2 clean frames** to clear, and all HUD/alert/operator bars have fixed container heights so appearing text never shifts the video canvas vertically.
* **Operator Missing-Item Controls:**
  * **`⏭ Skip Missing Stage`** — marks the current stage `MISSING` (preserving any defect mask frame & reason seen on that stage) and advances to inspect the remaining stages within the 30.0 s window (starts the 30.0 s timer if Stage 1 itself is skipped).
  * **`🏁 Finish & Report Missing`** — ends the current set immediately and produces the full missing-items verdict for all unverified stages.
* **End-of-Check Visual & Spoken Verdict ("At Last"):**
  * Triggered automatically when Stage 4 finishes, when the **30.0 s timer expires**, when an **uploaded video ends** mid-check, or when **Finish / Skip** concludes the set.
  * **0 missing items:** displays `✅ SET APPROVED (X.Xs / 30.0s) — ALL 4 ITEMS VERIFIED (NOTHING MISSING)` and announces aloud `"Set approved. Nothing missing."`
  * **1+ missing items:** displays a bold red **`❌ SET REJECTED — MISSING (<N> OF 4): ...`** banner + 4-row checklist (`✅ Verified` in green, `❌ MISSING: <Item> — <specific reason>` in red, held cleanly for 6.5 s during live camera streaming with a **`▶ Start Next Set`** button), marks missing bottom stage cards **`❌ MISSING`**, and speaks aloud via Web Speech API (`window.speechSynthesis`, controlled by **`🔊 Voice Announce: ON`**): e.g. `"Check complete. Missing: Allen Key in Cover — empty cover only, and Front Plate."`
  * The exact spoken sentence is also rendered on screen (`🔊 Announced: "..."`) for noisy shop floors and audit clarity.

### Audit proof logging (`/api/log_guided_set`)
On every finished set (`APPROVED`, `REJECTED`, or `TIMEOUT_REJECTED`) the UI posts to `/api/log_guided_set`, which:

* stitches a **4-panel composite pure-segmentation proof card** into `outputs/live_qc_logs/guided_set_proofs/` — green `VERIFIED` mask panels for verified stages, and dark-red `MISSING: <STAGE NAME>` diagnostic panels (with captured defect mask frame + reason, or diagnostic card) for missing stages, topped by `SET-XXX · REJECTED — MISSING: <short list> (<elapsed>s / 30.0s)` on rejected sets,
* appends a row to `outputs/live_qc_logs/qc_guided_sets.csv` including `missing_count`, `missing_items`, `final_summary`, `stage{1-4}_status`, `stage{1-4}_split_sec`, and `stage{1-4}_mask_conf` (auto-migrating older CSV headers in place).

Download the CSV from the UI (**⬇ Download qc_guided_sets.csv**) or `GET /api/download_sets_csv`.

## Segmentation classes (v3, 7 classes)

`flow_detector`, `allen_key_in_cover`, `empty_cover_only` (reject), `loose_allen_key` (reject), `manual`, `front_plate`, `cable_tie_tag`.
Default weights: `checkpoints/wika_yolo11m_seg_v3/best.pt` (falls back gracefully to `checkpoints/wika_yolo11m_seg_v2/best.pt`; metrics in `checkpoints/wika_yolo11m_seg_v3/metrics.json`).

## Quick usage

### 1. Launch the guided station (Windows PowerShell / CMD)
```powershell
C:\Users\Administrator\.gemini\antigravity\scratch\locateanything-inspector\start_webui.bat
```
Open **http://localhost:7860** (health check: `GET /api/health`).

* **🎥 Live Camera** → *Start Live QC Set Camera*, then show Flow Detector → Allen key in cover → Manual → Front plate (or use **⏭ Skip Missing Stage** / **🏁 Finish & Report Missing**).
* **🎞️ Video File** → pick a recorded `.mp4/.mov/.webm`; the 30 s clock follows *video time* (pause/seek aware) and automatically finalizes & announces any missing items when the video ends.
* **📷 Test Photo** → upload a photo or click a sample for a single-frame mask test.
* **🔊 Voice Announce: ON** → toggle end-of-set spoken missing-items readout on/off.

Endpoints: `POST /api/segment_frame` (alias `/api/detect_stream`, supports `frame_seq` & `reset_stream=1`); `POST /api/reset_stream`; `POST /api/inspect_photo`; `POST /api/log_guided_set`; `GET /api/meta`; `GET /api/health`.

### 2. CLI – segment photos (`detect_parts`)
```powershell
.\detect_parts.bat --input "C:\Users\Administrator\Downloads\photos\front plate.jpeg"
.\detect_parts.bat --input "C:\Users\Administrator\Downloads\photos" --output-dir outputs\cli_run
```
Or in WSL: `/home/adminstrator/eagle-env/bin/python detect_parts.py --input <img|dir> [--weights ...] [--conf 0.44]`.
Writes mask-only annotated images, `results.json`, `kit_completeness_summary.json`, and `results.csv`, and prints `=== FINAL KIT COMPLETENESS SUMMARY ===` reporting which of the 4 required stages were verified and **what is missing** (plus defect warnings).

### 3. CLI – replay a recorded video through the 30 s flow (`detect_video`)
```powershell
.\detect_video.bat --input "C:\path\to\kit_check.mp4"
```
Runs the 4-stage state machine on video time, finalizes any incomplete set at video end or 30.0 s timeout, writes `<video>_annotated.mp4`, `<video>_timeline.csv`, 4-panel proof cards (`APPROVED` and `REJECTED`) in `guided_set_proofs/`, `qc_guided_sets.csv`, and prints `=== FINAL CHECK SUMMARY ===` listing `MISSING ITEMS` (or `NOTHING MISSING — ALL 4 ITEMS VERIFIED`) and the spoken announcement string.

## Cloud Web App & Installable PWA Deployment

`web_app.py` is cloud-portable (CUDA GPU auto-detected with automatic CPU fallback, dynamic `$PORT`, bundled `sample_photos/` for cloud testing, and full PWA support at `/manifest.webmanifest`, `/sw.js`, `/icon-192.png`, and `/icon-512.png` with an **📲 INSTALL APP** button).

1. **Hugging Face Spaces (Docker SDK, free/GPU 24/7 public HTTPS):**
   Run `.\deploy_hf_space.ps1 -RepoId "<your-hf-username>/wika-fsfd4-qc"` (requires `hf auth login` once), or push this folder to a Docker Space (`app_port: 7860`).
2. **Railway / Render / Cloud Run:**
   Connect this folder (`railway.toml` and `render.yaml` are included; uses `Dockerfile`, reads `$PORT`, healthcheck `/api/health`).
3. **Local / Shop-Floor Docker:**
   ```powershell
   docker compose up --build
   ```

## Project layout
```text
locateanything-inspector/
├── Dockerfile               # Cloud production container (UID 1000, HF Spaces + Railway + Render)
├── docker-compose.yml       # Local / shop-floor Docker deployment
├── railway.toml / render.yaml
├── requirements.docker.txt  # Lean inference-only dependencies
├── sample_photos/           # 7 sample photos bundled for cloud Test Photo checks
├── deploy_hf_space.ps1      # 1-command Hugging Face Docker Space uploader
├── seg_runtime.py           # YOLO11m-Seg engine + pure mask rendering (CUDA/CPU auto)
├── guided_flow.py           # 4-stage / 30 s rules + missing-item diagnostics & voice text
├── web_app.py               # FastAPI guided station UI + PWA manifest/SW + voice readout
├── start_webui.bat          # Windows launcher for the local GPU web station
├── detect_parts.py/.bat     # photo / folder segmentation CLI + FINAL KIT COMPLETENESS SUMMARY
├── detect_video.py/.bat     # video replay of the guided flow + FINAL CHECK SUMMARY
├── checkpoints/wika_yolo11m_seg_v3/best.pt
├── outputs/live_qc_logs/    # guided_set_proofs/ + qc_guided_sets.csv
└── scripts/                 # dataset build + training scripts
```
`la_runtime.py` (LocateAnything-3B box detector) is kept only for the legacy `detect_parts.py --engine vlm` path and is not part of the segmentation station.
