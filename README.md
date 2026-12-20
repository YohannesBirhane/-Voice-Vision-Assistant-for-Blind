<div align="center">

# Voice & Vision Assistant for Blind 

### A Bilingual (Amharic & English) Real-Time Voice & Vision AI Assistant for Blind and Visually Impaired Users

</div>

---

## Table of Contents

- [Overview](#overview)
- [How It Works (Runtime Architecture)](#how-it-works-runtime-architecture)
- [Entry Points](#entry-points)
- [Project Structure & File Responsibilities](#project-structure--file-responsibilities)
  - [Root Files](#root-files)
  - [Core Package (`src/`)](#core-package-src)
  - [Tools Directory (`src/tools/`)](#tools-directory-srctools)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [1. Create Virtual Environment & Install Dependencies](#1-create-virtual-environment--install-dependencies)
  - [2. Configure `.env`](#2-configure-env)
  - [3. Download Runtime Assets (First Time Only)](#3-download-runtime-assets-first-time-only)
  - [4. Run the Assistant & Local Web UI](#4-run-the-assistant--local-web-ui)
- [Sample Voice Prompts](#sample-voice-prompts)
- [Troubleshooting](#troubleshooting)

---

## Overview

**Blen (ብሌን)** is a real-time, voice-first AI assistant designed for blind and visually impaired users. It connects a user's microphone and camera over LiveKit WebRTC to a Python AI agent that can:

* **Listen and speak bilingually** in **Amharic (`am-ET`)** and **English (`en-US`)**
* **See through the camera** and describe surroundings, objects, text, or people concisely for blind users
* **Search the web and news** in real time via DuckDuckGo
* **Run with a lightweight local web UI** ([index.html](index.html) + [server.py](server.py)) or LiveKit's hosted Agents Playground / CLI console

---

## How It Works (Runtime Architecture)

```mermaid
flowchart LR
    User["User (Browser: index.html)"] <-->|"WebRTC Mic + Camera + Audio"| LK["LiveKit Room"]
    User -->|"GET /api/token"| Server["server.py (aiohttp + JWT)"]
    LK <-->|"Worker Audio/Video + Data"| Agent["app.py -> src/main.py"]
    Agent -->|"Speech Audio"| VAD["Silero VAD + GeminiBilingualSTT"]
    VAD -->|"Amharic / English Text"| LLM["BlenVisionAgent (Gemini)"]
    LLM -->|"Camera Query"| Vision["VisualProcessor.capture_frame -> Gemini Vision"]
    LLM -->|"Web Query"| Search["InternetSearch (DuckDuckGo / ddgs)"]
    Vision --> LLM
    Search --> LLM
    LLM -->|"Reply Text"| TTS["EdgeBilingualTTS (am-ET / en-US)"]
    TTS -->|"Spoken Audio"| LK
```

1. **Browser UI & Token Minting ([index.html](index.html), [server.py](server.py)):**
   * The user opens `http://localhost:8000` and clicks **Connect**.
   * [index.html](index.html) calls `GET /api/token` on [server.py](server.py), which signs a short-lived LiveKit room JWT using `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` from `.env`.
   * The browser joins the LiveKit room and enables the microphone and webcam.
2. **Agent Connection & Camera Signal ([app.py](app.py), [src/main.py](src/main.py), [src/tools/visual.py](src/tools/visual.py)):**
   * LiveKit dispatches `entrypoint(ctx)` from [src/main.py](src/main.py) into the room.
   * `VisualProcessor.enable_camera()` sends a `"camera_enable"` data message on topic `"camera"`, and `BlenVisionAgent.on_enter()` greets the user in both English and Amharic.
3. **Bilingual Voice Pipeline ([src/bilingual.py](src/bilingual.py), [src/main.py](src/main.py)):**
   * **VAD + STT:** `silero.VAD` detects speech boundaries and `stt.StreamAdapter` passes each spoken segment to `GeminiBilingualSTT`, which transcribes Amharic (Ethiopic script) or English using `gemini-3.5-flash-lite`.
   * **LLM & Tools:** `BlenVisionAgent` (powered by `google.LLM` / `gemini-3.5-flash-lite`) answers directly or calls `analyze_vision` (captures the latest LiveKit `RemoteVideoTrack` frame and sends it to Gemini) or `search_internet` (DuckDuckGo web + news search).
   * **TTS:** `EdgeBilingualTTS` checks whether the reply contains Ethiopic characters (`U+1200–U+137F`) and automatically speaks with `am-ET-MekdesNeural` for Amharic or `en-US-JennyNeural` for English.

---

## Entry Points

| Entry Point | Command | Purpose |
| :--- | :--- | :--- |
| **AI Agent Worker** | `python app.py dev` *(or `start` / `console`)* | Main LiveKit agent entrypoint. Loads `.env` via `src/__init__.py` and runs `entrypoint` from `src/main.py`. |
| **Local Web UI & Token Server** | `python server.py` | Serves `index.html` at `http://localhost:8000` and exposes `GET /api/token` for browser room tokens. |

---

## Project Structure & File Responsibilities

### Root Files

| File | Role |
| :--- | :--- |
| [app.py](app.py) | Main CLI entry point for the LiveKit agent (`dev`, `start`, `console`, `download-files`). Imports `src` first to load `.env`, configures logging, and runs `cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))`. |
| [server.py](server.py) | Lightweight `aiohttp` web server (`http://localhost:8000`) serving `index.html` and generating LiveKit room tokens at `/api/token` via `livekit.api.AccessToken`. |
| [index.html](index.html) | Single-file accessible browser UI using `livekit-client` CDN. Provides high-contrast **Connect**, **Mic (`M`)**, and **Camera (`C`)** controls, `aria-live` status announcements, live camera preview, remote agent audio playback, and `"camera_enable"` data-channel handling. |
| [requirements.txt](requirements.txt) | Python dependencies (`livekit-agents`, `livekit-plugins-google`, `livekit-plugins-silero`, `edge-tts`, `duckduckgo-search`, `opencv-python`, `python-dotenv`, etc.). |
| [.env.example](.env.example) | Template showing required and optional environment variables. |
| [.env](.env) | Local environment variables and API keys (ignored by git). |
| [.gitignore](.gitignore) | Git ignore rules for `venv/`, `.env`, OAuth tokens (`credentials.json`, `token.json`), logs, and caches. |
| [README.md](README.md) | Project documentation. |

### Core Package (`src/`)

| File | Role |
| :--- | :--- |
| [src/__init__.py](src/__init__.py) | Runs `load_dotenv()` at package import time so environment variables are loaded before any module initializes. |
| [src/main.py](src/main.py) | Defines `UserData`, `_build_gemini_llm()`, `BlenVisionAgent` (with `analyze_vision` and `search_internet` function tools), and `entrypoint(ctx)` which wires Silero VAD, `GeminiBilingualSTT`, Gemini LLM, and `EdgeBilingualTTS`. |
| [src/bilingual.py](src/bilingual.py) | Implements `GeminiBilingualSTT` (audio-to-text via Gemini `generateContent` for Amharic + English) and `EdgeBilingualTTS` (automatic voice switching between `am-ET-MekdesNeural` and `en-US-JennyNeural` via `edge-tts`). |
| [src/config.py](src/config.py) | Configuration dictionary (`CONFIG`) for legacy/optional tools (Groq vision, Google Places API key, Tavus avatar flags). |
| [src/utils.py](src/utils.py) | Helper functions (`get_current_date_time`, `get_credentials`) for Google OAuth2 (`credentials.json` / `token.json`) used by the optional Google Workspace tools. |

### Tools Directory (`src/tools/`)

| File | Status | Role |
| :--- | :--- | :--- |
| [src/tools/visual.py](src/tools/visual.py) | **Active** | `VisualProcessor` sends the `"camera_enable"` signal, subscribes to the remote participant's `RemoteVideoTrack`, and captures frames for `analyze_vision`. |
| [src/tools/internet_search.py](src/tools/internet_search.py) | **Active** | `InternetSearch` wraps DuckDuckGo general, structured, and news search (`DuckDuckGoSearchRun` / `DuckDuckGoSearchResults`, requires `ddgs`). |
| [src/tools/groq_handler.py](src/tools/groq_handler.py) | Optional / Inactive | `GroqHandler` converts `VideoFrame` buffers to optimized JPEG base64 and classifies scenes for people/faces using Groq Llama-4-Scout. Not wired in the simplified `src/main.py`. |
| [src/tools/google_places.py](src/tools/google_places.py) | Optional / Inactive | `PlacesSearch` wraps `GooglePlacesTool` for nearby place searches. Not wired in `src/main.py` (with `langchain-community>=0.4`, import `GooglePlacesTool` from `langchain_google_community.places_api`). |
| [src/tools/calendar.py](src/tools/calendar.py) | Optional / Inactive | `CalendarTool` adds and reads Google Calendar events using `src/utils.py` OAuth credentials. Not wired in `src/main.py`. |
| [src/tools/communication.py](src/tools/communication.py) | Optional / Inactive | `CommunicationTool` searches Google Contacts (People API), reads Gmail messages (Gmail API), and sends emails via Gmail SMTP. Not wired in `src/main.py`. |

---

## Getting Started

### Prerequisites

* **Python 3.10+** (tested with Python 3.13)
* **LiveKit Cloud** project (`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`)
* **Google Gemini API key** (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) from [Google AI Studio](https://aistudio.google.com/apikey)

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
pip install -U ddgs
```

*(On Linux/macOS: `source venv/bin/activate`.)*

### 2. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials:

```env
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret

GEMINI_API_KEY=your_gemini_api_key
# Optional overrides:
# GEMINI_MODEL=gemini-3.5-flash-lite
# AMHARIC_TTS_VOICE=am-ET-MekdesNeural
# ENGLISH_TTS_VOICE=en-US-JennyNeural
# UI_PORT=8000
```

### 3. Download Runtime Assets (First Time Only)

```powershell
.\venv\Scripts\python.exe app.py download-files
```

### 4. Run the Assistant & Local Web UI

Open **two terminals** in the project root:

* **Terminal 1 — Start the LiveKit AI Agent:**
  ```powershell
  .\venv\Scripts\python.exe app.py dev
  ```

* **Terminal 2 — Start the Web UI Server:**
  ```powershell
  .\venv\Scripts\python.exe server.py
  ```

Then open **http://localhost:8000** in Chrome or Edge, click **Connect**, allow **Microphone** and **Camera** permissions, and start speaking.

*(Alternative modes: run `.\venv\Scripts\python.exe app.py console` for terminal voice-only testing, or connect via the [LiveKit Agents Playground](https://agents-playground.livekit.io/).)*

---

## Sample Voice Prompts

* **Vision (English):** *"What is in front of me?"*, *"What am I holding?"*, *"Read the text on this paper."*
* **Vision (Amharic):** *"ከፊቴ ምን ይታያል?"*, *"እጄ ላይ የያዝኩት ምንድን ነው?"*
* **Web Search:** *"Search the internet for today's weather in Addis Ababa."*
* **General Conversation:** Ask any question in Amharic or English and Blen will respond in the same language.

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| `ModuleNotFoundError: No module named 'dotenv'` | Run with the virtual environment Python (`.\venv\Scripts\python.exe ...` or activate `venv` first). |
| `Connection failed: ... invalid token` (`401`) | Verify `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` in `.env` belong to the same LiveKit Cloud project, then restart both `app.py dev` and `server.py`. |
| `Connection failed: Failed to fetch` in browser | Ensure `server.py` is running and open `http://localhost:8000` (not `file:///...`). |
| `Could not import ddgs python package` | Run `pip install -U ddgs` inside `venv`. |
| Camera preview or capture fails | Allow browser camera permissions and check that no other app is locking the webcam. |
