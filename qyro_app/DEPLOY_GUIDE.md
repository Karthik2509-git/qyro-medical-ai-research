# QYRO Medical AI — Deployment Guide (Render / Railway)

This prototype packages all 3 trained vision models in lightweight **ONNX** format (~77 MB total) so it runs smoothly inside **Render** (even on the 512 MB Free tier), **Railway**, or any Docker host without needing a GPU or a multi-gigabyte PyTorch image.

---

## 1. Local Quick Test (Windows / Mac / Linux)

1. Optional LLM key (recommended for natural personalized explanations & visual observation):
   - Copy `qyro_app/.env.example` to `qyro_app/.env`
   - Paste **one** key:
     - **Gemini** (supports multimodal photo observation + structured guidance): `GEMINI_API_KEY=...`
     - **Groq**: `GROQ_API_KEY=...`
2. Run locally:
   ```bash
   uvicorn qyro_app.main:app --host 0.0.0.0 --port 8080 --env-file qyro_app/.env
   ```
   Open http://localhost:8080 (note: browser live camera works on `localhost` and over `https://` in production).

---

## 2. Deploy to Render (Recommended — Free Tier Ready)

The repository already includes `Dockerfile` and `render.yaml`.

1. Commit and push the repository (including `models/production/*.onnx`, `Dockerfile`, `render.yaml`) to GitHub.
2. Go to [dashboard.render.com](https://dashboard.render.com) -> **New +** -> **Blueprint** (or **Web Service** -> connect your GitHub repo).
3. Render automatically reads `render.yaml` (`runtime: docker`, health check `/api/health`).
4. In Render **Environment Variables**, add your LLM key:
   - `GEMINI_API_KEY` (recommended) **or** `GROQ_API_KEY`
5. Click **Deploy**. Render will give you an `https://...onrender.com` URL that works with **mobile & desktop live cameras** for the doctor!

---

## 3. Deploy to Railway

The repository already includes `Dockerfile` and `railway.json`.

1. Push the repo to GitHub.
2. Go to [railway.app](https://railway.app) -> **New Project** -> **Deploy from GitHub repo**.
3. Railway detects `Dockerfile` and `railway.json` automatically.
4. Under **Variables**, add `GEMINI_API_KEY` (or `GROQ_API_KEY`) and `QYRO_VISION_BACKEND=onnx`.
5. Under **Settings -> Networking**, click **Generate Domain** to get your `https://...up.railway.app` link for doctor testing.

---

## Note on Vercel

Vercel Python Serverless Functions have a 250 MB unzipped bundle limit and short timeouts, which cannot host 3 vision models + OpenCV + ONNX Runtime comfortably. **Render** or **Railway** (using the included `Dockerfile`) is the right fit here and gives you a public `https://` URL for live camera + doctor testing.
