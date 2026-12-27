# ATM-Footage-Analyzer-Colab — Setup Guide

This project copy keeps **SQLite, Milvus Lite, `data/`, FastAPI, and the frontend on your local PC** (no GPU required on the PC) and offloads **GPU processing** (`coarse` tracking + `index` dense face extraction, scoring, AdaFace embeddings) to **Google Colab**.

---

## What Was Added vs. the Original Project

| File | Purpose |
|---|---|
| `src/atmcctv/api/routers/worker_bridge.py` | Token-protected `/internal/worker/*` API on your PC (`claim`, `video` download, `progress`, `complete` ZIP ingest, `fail`). |
| `src/atmcctv/api/main.py` | Mounts `worker_bridge.router` at `/internal/worker`. |
| `scripts/colab_worker.py` | Remote GPU worker loop run on Colab. Uses the exact same `atmcctv.core` pipeline modules (`coarse_pass`, `dense_pass`, `prefilter`, `score_faces`, `select_best`, `embed.embed`, `embed.template`). |
| `colab_worker.ipynb` | Ready-to-run 5-cell Colab launcher notebook. |
| `start_local_pc.bat` | Starts Milvus Lite, FastAPI (with worker bridge), and Vite frontend on your PC **without** a local GPU worker. |

The core ML pipeline (`src/atmcctv/core/*`) and database schema (`src/atmcctv/db/*`) remain unchanged.

---

## Part 1 — Setup on Your Local PC

1. **Create `.venv` and install backend dependencies** (if not already done):
   ```powershell
   cd "C:\Coding Files\Rajasthan-Police\ATM-Footage-Analyzer-Colab"
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -e .
   .venv\Scripts\python.exe -m pip install requests
   ```
   *(You do **not** need CUDA / `onnxruntime-gpu` / model weights on your PC.)*

2. **Install frontend dependencies:**
   ```powershell
   cd frontend
   npm install
   cd ..
   ```

3. **Start the PC stack:**
   Run `start_local_pc.bat`. It automatically:
   - Generates `ATMCCTV_SECRET` and `WORKER_SECRET` in `.env` on first run and prints `WORKER_SECRET`.
   - Starts **Milvus Lite** (`127.0.0.1:19530`).
   - Starts **FastAPI** (`127.0.0.1:8000`) with `/internal/worker/*` enabled.
   - Starts **Vite frontend** (`http://127.0.0.1:5173`).

4. **Expose port `8000` over HTTPS** (in a separate terminal):
   - **Cloudflare Tunnel (recommended):**
     ```powershell
     cloudflared tunnel --url http://127.0.0.1:8000
     ```
     Copy the printed `https://<random>.trycloudflare.com` URL.
   - *(Alternatives: `ngrok http 8000`, or Tailscale private VPN.)*

---

## Part 2 — Setup on Google Colab (GPU)

1. Upload `colab_worker.ipynb` to **Google Colab** (or open it directly from GitHub).
2. Set **Runtime → Change runtime type → Hardware accelerator: GPU** (T4 / L4 / A100).
3. Run the 5 cells in order:
   - **Cell 1:** Checks `nvidia-smi` and mounts Google Drive.
   - **Cell 2:** Clones/opens `ATM-Footage-Analyzer-Colab` and installs GPU dependencies (`ultralytics`, `onnxruntime-gpu`, `uniface`, `av`, `opencv-python`, `scipy`, `rapidocr`, `huggingface_hub`, `requests`, `pyyaml`).
   - **Cell 3:** Sets:
     - `ATMCCTV_MODELS_DIR = /content/drive/MyDrive/atmcctv_models`
     - `PC_API_URL = https://<your-tunnel-url>`
     - `WORKER_SECRET = <exact secret printed by start_local_pc.bat>` (recommended: save inside **Colab Secrets**).
   - **Cell 4:** Downloads model weights once into Google Drive using `scripts/download_models.py --skip-appearance`. *(Optional: uncomment the `convert_onnx_fp16.py` lines once to convert ONNX weights to FP16 for faster inference & lower VRAM.)*
   - **Cell 5:** Runs `!python scripts/colab_worker.py`. It verifies connectivity against `/internal/worker/health` and waits for jobs.

---

## Part 3 — End-to-End Flow

1. Open `http://127.0.0.1:5173` on your PC, create a case, and upload an ATM video.
2. When a `coarse` job is queued:
   - Colab claims it, downloads the clip to `/content/tmp/`, runs `coarse_pass(focus=None)`, uploads `tracks.npz` + `tracks.json`, and caches tracks locally on Colab SSD.
   - Your PC saves the tracks to SQLite + `data/` and automatically enqueues the `index` job (journal-free default).
3. When the `index` job is claimed:
   - Colab runs `dense_pass` (`320×320` SCRFD) → `prefilter` → `score_faces` → `select_best` → `AdaFace` (with flip TTA) → `template` (with outlier rejection).
   - Colab uploads a single compact ZIP (`manifest.json`, `embeddings.npz`, selected face PNG/JPGs).
   - Your PC extracts images to `data/`, writes `FaceRow` / `Template` + SHA-256 hashes + BLOB embeddings to **local SQLite**, and upserts vectors into **local Milvus Lite**.
4. Browse extracted faces, quality grades/flags, and similarity search results directly from your local PC frontend (or build a lightweight Streamlit UI reading `data/atmcctv.db` and `data/milvus/`).

---

## Security & Notes

- **Never** expose Milvus port `19530` directly — only expose FastAPI `8000` behind your tunnel, where `/internal/worker/*` enforces `Authorization: Bearer <WORKER_SECRET>`.
- Close the `cloudflared`/`ngrok` tunnel when you finish processing.
- `scripts/colab_worker.py` deletes each clip and result ZIP from `/content/tmp/` immediately after upload so Colab disk stays clean.
- Note: `describe` (Qwen3-VL/SigLIP 2) and `reconstruct` (3D face recon) are currently kept optional on the worker bridge; `coarse` and `index` run automatically end to end.
