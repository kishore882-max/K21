# Agent K (Spark AI)

Ported from `kishore882-max/Agent-K` to run on Node.js 22 + Express + Vite with the `@google/genai` SDK.

## What's Included
- **Original UI & Assets**: `index.html`, `public/static/style.css`, `public/static/app.js`, `public/static/spark_logo.png`, `public/static/spark_logo.ico`, and `system_prompt.txt` (Tamil, Tanglish, and English language matching).
- **Streaming Chat (`/api/chat`)**: Server-Sent Events streaming via `@google/genai` (`gemini-helium`), multi-turn history, retry/regeneration, and stop control (`/stop_agent`).
- **Live Web Search Grounding**: `Web: Auto / On / Off` mode using Gemini Google Search grounding with clickable source chips.
- **Voice Input (`/transcribe`)**: Browser recording transcribed in Auto, Tamil, English, or Tanglish mode using `gemini-3.5-transcribe`.
- **Voice Output (`/tts`)**: Natural Tamil/English speech synthesis using `gemini-3.8-flash-lite-tts`.
- **Multimodal Attachments**: Photos, videos, PDFs, and text/code files.
- **Chat History (`/chats`)**: Create, view, rename, and delete conversations (in-memory store).

## Notes
- Desktop-only Python automation features (`pyautogui`, `mss`, `playwright`, `sounddevice`, `keyboard`, `pystray`, Windows launchers, and background OS scheduler) are not supported in this cloud web runtime.
- Chat history is stored in memory for the current server session (resets on restart).
