# LinguaVoice

Audio translation and voice-profile matching powered entirely by your **Gemini API key** — runs 100% client-side in the browser with no backend server required.

## Features
- **Full-length audio translation:** Automatically splits long recordings (e.g. 8+ minutes) into 45-second 16 kHz mono WAV chunks so nothing is skipped or summarized.
- **Voice-matched speech synthesis:** Picks the closest voice from Gemini's 30 multilingual studio voices (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`), synthesizes sentence-by-sentence, and stitches everything into one downloadable WAV file.
- **Automatic retry & model fallback:** Retries transient `503`/`429` errors with backoff across `gemini-3.5-flash-lite` → `gemini-4-hydrogen` → `gemini-3.1-flash-lite` → `gemini-3.6-flash`.
- **Browser-local keys:** Your Gemini API key is stored only in `localStorage` and sent directly to Google's Gemini API.

## Run Locally
```bash
cd linguavoice
python3 -m http.server 8000
```
Open `http://localhost:8000` in Chrome or Edge.

## Deploy on Render (Static Site)
1. Push this folder to a GitHub repository.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New + → Blueprint** (or **New + → Static Site**).
3. Connect your GitHub repo:
   - If using **Blueprint**, Render reads `render.yaml` automatically — just click **Apply**.
   - If using **Static Site** manually:
     - **Build Command:** *(leave blank)*
     - **Publish Directory:** `.`
4. Open your live `https://<your-service>.onrender.com` URL (HTTPS enables microphone recording automatically), click **API Settings**, and enter your Gemini API key.
