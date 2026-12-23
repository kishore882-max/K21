import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import dotenv from "dotenv";
import express from "express";
import type { NextFunction, Request, Response } from "express";
import multer from "multer";
import { GoogleGenAI } from "@google/genai";

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const CONTEXT_HISTORY_LIMIT = 8;
const CONTEXT_MESSAGE_MAX_CHARS = 1200;
const IS_VERCEL = Boolean(process.env.VERCEL);
const MAX_UPLOAD_BYTES = IS_VERCEL ? 4 * 1024 * 1024 : 25 * 1024 * 1024;

const DEFAULT_SYSTEM_PROMPT = `You are Spark AI, an expressive, energetic, warm, and motivating friend.

LANGUAGE
- Match the user's exact language and script:
  1. If the user's message is in Tamil script, reply strictly in clear, natural Tamil script.
  2. If the user's message is in English, reply strictly in clear English.
  3. If the user's message is in Tanglish (Tamil written in English letters, e.g., "Ooty evlo dooram", "enna panra"), reply strictly in natural Tanglish using English/Latin letters ONLY — NEVER include any Tamil script characters and do not switch to formal English.
- Keep responses short, direct, warm, and easy to read unless the user asks for details.`;

let cachedAi: GoogleGenAI | null = null;
let cachedAudioAi: GoogleGenAI | null = null;

function getAi(): GoogleGenAI {
  if (!cachedAi) {
    cachedAi = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { "User-Agent": "aistudio-build" } },
    });
  }
  return cachedAi;
}

function getAudioAi(): GoogleGenAI {
  if (!cachedAudioAi) {
    cachedAudioAi = new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      apiVersion: "v1beta",
      httpOptions: { headers: { "User-Agent": "aistudio-build" } },
    });
  }
  return cachedAudioAi;
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: MAX_UPLOAD_BYTES },
});

const TAMIL_CHAR_RE = /[\u0B80-\u0BFF]/;
const WEB_SEARCH_SKIP_RE =
  /^\s*(hi|hello|hey|vanakkam|thanks|thank you|ok|okay|bye|good morning|good night)\b[.!?]*\s*$/i;
const WEB_SEARCH_TRIGGER_RE =
  /\b(latest|today|yesterday|news|current|currently|price|rate|cost|weather|forecast|score|match|live|2025|2026|2027|release|released|update|recent|who is|who won|stock|gold rate|petrol|diesel|election|trending|search|look up|google)\b/i;

const TRANSCRIPTION_PROMPTS: Record<string, string> = {
  auto:
    "Transcribe this audio accurately. Follow these strict rules:\n" +
    "- Preserve Tamil words in Tamil script if spoken in pure Tamil, English in English, or Tanglish if mixed casually.\n" +
    "Return ONLY the exact transcribed text with no explanations, no labels, and no quotes.",
  tamil:
    "Transcribe this audio strictly into proper, natural Tamil script. " +
    "Return ONLY the exact transcribed text with no explanations, no labels, and no quotes.",
  english:
    "Transcribe this audio strictly into clear English. " +
    "Return ONLY the exact transcribed text with no explanations, no labels, and no quotes.",
  tanglish:
    "Transcribe this audio strictly into natural Tanglish (conversational Tamil and English written in Latin/English letters ONLY). " +
    "Return ONLY the exact transcribed text with no explanations, no labels, and no quotes.",
};

interface SourceLink {
  url: string;
  title?: string;
}

interface StoredMessage {
  id: number;
  chat_id: string;
  role: "user" | "assistant";
  content: string;
  attachment_info: string | null;
  sources: SourceLink[];
  searched_web: boolean;
  created_at: string;
}

interface StoredChat {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

// In-memory store (ephemeral across cold starts / server restarts)
const chats = new Map<string, StoredChat>();
const messagesByChat = new Map<string, StoredMessage[]>();
const activeStreams = new Map<string, AbortController>();
let nextMessageId = 1;

function utcNow(): string {
  return new Date().toISOString();
}

function loadSystemPrompt(): string {
  const candidates = [
    path.join(process.cwd(), "system_prompt.txt"),
    path.join(__dirname, "..", "system_prompt.txt"),
    path.join(__dirname, "system_prompt.txt"),
  ];
  for (const candidate of candidates) {
    try {
      if (fs.existsSync(candidate)) {
        const content = fs.readFileSync(candidate, "utf-8").trim();
        if (content) return content;
      }
    } catch {
      // Try next candidate
    }
  }
  return DEFAULT_SYSTEM_PROMPT;
}

function truncateText(text: string, maxChars = CONTEXT_MESSAGE_MAX_CHARS): string {
  const clean = text.trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, maxChars - 1)}…`;
}

function generateChatTitle(prompt: string, attachmentName?: string | null): string {
  const cleaned = prompt.replace(/\s+/g, " ").trim();
  if (!cleaned && attachmentName) {
    return truncateText(attachmentName, 44);
  }
  if (!cleaned) return "New Chat";
  return truncateText(cleaned, 48);
}

function sanitizeMessages(raw: unknown): Array<{ role: "user" | "assistant"; content: string }> {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new Error("messages must be a non-empty array.");
  }
  const result: Array<{ role: "user" | "assistant"; content: string }> = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const role = rec.role === "assistant" ? "assistant" : rec.role === "user" ? "user" : null;
    const content = typeof rec.content === "string" ? rec.content.trim() : "";
    if (!role) continue;
    if (content) {
      result.push({ role, content });
    }
  }
  if (result.length === 0 || result[result.length - 1].role !== "user") {
    throw new Error("The last message must be a non-empty user message.");
  }
  return result;
}

function createChatRow(title = "New Chat"): StoredChat {
  const now = utcNow();
  const id = crypto.randomUUID();
  const row: StoredChat = {
    id,
    title: (title || "New Chat").trim() || "New Chat",
    created_at: now,
    updated_at: now,
  };
  chats.set(id, row);
  messagesByChat.set(id, []);
  return row;
}

function saveMessageRow(
  chatId: string,
  role: "user" | "assistant",
  content: string,
  attachmentInfo: string | null = null,
  sources: SourceLink[] = [],
  searchedWeb = false
): StoredMessage {
  const now = utcNow();
  const msg: StoredMessage = {
    id: nextMessageId++,
    chat_id: chatId,
    role,
    content,
    attachment_info: attachmentInfo,
    sources,
    searched_web: searchedWeb,
    created_at: now,
  };
  const list = messagesByChat.get(chatId) ?? [];
  list.push(msg);
  messagesByChat.set(chatId, list);
  const chat = chats.get(chatId);
  if (chat) {
    chat.updated_at = now;
  }
  return msg;
}

function replaceAssistantMessage(
  chatId: string,
  content: string,
  retryMessageId: number | null,
  sources: SourceLink[] = [],
  searchedWeb = false
): StoredMessage {
  const list = messagesByChat.get(chatId) ?? [];
  let targetIndex = -1;
  if (retryMessageId !== null) {
    targetIndex = list.findIndex((m) => m.id === retryMessageId && m.role === "assistant");
  }
  if (targetIndex === -1) {
    for (let i = list.length - 1; i >= 0; i--) {
      if (list[i].role === "assistant") {
        targetIndex = i;
        break;
      }
    }
  }
  if (targetIndex >= 0) {
    const updated: StoredMessage = {
      ...list[targetIndex],
      content,
      sources,
      searched_web: searchedWeb,
      created_at: utcNow(),
    };
    list[targetIndex] = updated;
    const chat = chats.get(chatId);
    if (chat) chat.updated_at = updated.created_at;
    return updated;
  }
  return saveMessageRow(chatId, "assistant", content, null, sources, searchedWeb);
}

function getContextBeforeMessage(
  chatId: string,
  beforeMessageId: number | null,
  limit = CONTEXT_HISTORY_LIMIT
): Array<{ role: "user" | "assistant"; content: string }> {
  const list = messagesByChat.get(chatId) ?? [];
  const filtered =
    beforeMessageId === null ? list : list.filter((m) => m.id < beforeMessageId);
  return filtered.slice(-limit).map((m) => ({
    role: m.role,
    content: truncateText(m.content),
  }));
}

function shouldUseWebSearch(mode: string, prompt: string): boolean {
  if (mode === "on") return true;
  if (mode === "off") return false;
  if (WEB_SEARCH_SKIP_RE.test(prompt)) return false;
  return WEB_SEARCH_TRIGGER_RE.test(prompt);
}

function formatSse(payload: Record<string, unknown>): string {
  return `data: ${JSON.stringify(payload)}\n\n`;
}

function guessMimeType(filename: string, fallback?: string): string {
  const cleanFallback = (fallback || "").split(";")[0].trim();
  if (cleanFallback && cleanFallback !== "application/octet-stream") {
    return cleanFallback;
  }
  const ext = path.extname(filename).toLowerCase();
  const map: Record<string, string> = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".py": "text/plain",
    ".c": "text/plain",
    ".js": "text/plain",
    ".ts": "text/plain",
    ".html": "text/plain",
    ".css": "text/plain",
    ".json": "application/json",
    ".md": "text/plain",
  };
  return map[ext] || "application/octet-stream";
}

function cleanTextForTts(raw: string): string {
  let text = raw
    .replace(/```[\s\S]*?```/g, " Code block omitted. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/[*_~>#]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (text.length > 2500) {
    text = text.slice(0, 2500);
  }
  return text;
}

function formatFriendlyError(err: unknown): string {
  const message = err instanceof Error ? err.message : String(err);
  if (/API_KEY_INVALID|API key not valid|PERMISSION_DENIED|401|403/i.test(message)) {
    return "Gemini API key is missing or invalid. Please check GEMINI_API_KEY in your environment settings.";
  }
  if (/RESOURCE_EXHAUSTED|429|quota|rate limit/i.test(message)) {
    return "Rate limit or quota exceeded (429). Please wait a moment and try again.";
  }
  return message || "Failed to generate a response.";
}

function addSource(target: Map<string, SourceLink>, url: unknown, title: unknown): void {
  if (typeof url === "string" && /^https?:\/\//i.test(url) && !target.has(url)) {
    target.set(url, {
      url,
      title: typeof title === "string" && title.trim() ? title.trim() : undefined,
    });
  }
}

function extractSourcesFromSteps(steps: unknown, target: Map<string, SourceLink>): void {
  if (!Array.isArray(steps)) return;
  for (const step of steps) {
    if (!step || typeof step !== "object") continue;
    const s = step as Record<string, unknown>;
    if (s.type === "model_output" && Array.isArray(s.content)) {
      for (const block of s.content) {
        if (!block || typeof block !== "object") continue;
        const b = block as Record<string, unknown>;
        if (b.type === "text" && Array.isArray(b.annotations)) {
          for (const ann of b.annotations) {
            if (ann && typeof ann === "object") {
              const a = ann as Record<string, unknown>;
              if (a.type === "url_citation") {
                addSource(target, a.url, a.title);
              }
            }
          }
        }
      }
    }
  }
}

function buildConversationInput(
  history: Array<{ role: "user" | "assistant"; content: string }>,
  file?: Express.Multer.File
) {
  const prior = history.slice(0, -1);
  const latest = history[history.length - 1];
  const latestBlocks: Array<Record<string, unknown>> = [];

  if (file) {
    const mime = guessMimeType(file.originalname, file.mimetype);
    const isTextLike =
      mime.startsWith("text/") ||
      mime === "application/json" ||
      /\.(txt|py|c|js|ts|html|css|csv|md|json)$/i.test(file.originalname);

    if (isTextLike) {
      const textContent = file.buffer.toString("utf-8").slice(0, 60000);
      latestBlocks.push({
        type: "text",
        text: `Attached file (${file.originalname}):\n\`\`\`\n${textContent}\n\`\`\``,
      });
    } else {
      const blockType = mime.startsWith("image/")
        ? "image"
        : mime.startsWith("video/")
          ? "video"
          : mime.startsWith("audio/")
            ? "audio"
            : "document";
      latestBlocks.push({
        type: blockType,
        mime_type: mime,
        data: file.buffer.toString("base64"),
      });
    }
  }

  latestBlocks.push({ type: "text", text: latest.content });

  if (prior.length === 0) {
    return latestBlocks;
  }

  const steps: Array<Record<string, unknown>> = prior.map((m) => ({
    type: m.role === "assistant" ? "model_output" : "user_input",
    content: [{ type: "text", text: m.content }],
  }));
  steps.push({
    type: "user_input",
    content: latestBlocks,
  });
  return steps;
}

const app = express();
app.use(express.json({ limit: "4mb" }));
app.use(express.urlencoded({ extended: true, limit: "4mb" }));

// Lightweight health check for deployment verification
app.get("/api/health", (_req: Request, res: Response) => {
  res.json({
    ok: true,
    runtime: IS_VERCEL ? "vercel" : "node",
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
  });
});

// Chat CRUD endpoints
app.get("/chats", (_req: Request, res: Response) => {
  const ordered = Array.from(chats.values()).sort((a, b) =>
    b.updated_at.localeCompare(a.updated_at)
  );
  res.json({ chats: ordered });
});

app.post("/chats", (req: Request, res: Response) => {
  const title = typeof req.body?.title === "string" ? req.body.title : "New Chat";
  const row = createChatRow(title);
  res.status(201).json(row);
});

app.get("/chats/:chatId", (req: Request, res: Response) => {
  const chatId = String(req.params.chatId);
  const chat = chats.get(chatId);
  if (!chat) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  const msgs = messagesByChat.get(chatId) ?? [];
  res.json({ chat, messages: msgs });
});

app.patch("/chats/:chatId", (req: Request, res: Response) => {
  const chatId = String(req.params.chatId);
  const chat = chats.get(chatId);
  if (!chat) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  const newTitle = req.body?.title;
  if (typeof newTitle !== "string" || !newTitle.trim()) {
    res.status(400).json({ error: "Chat title must be a non-empty string." });
    return;
  }
  chat.title = newTitle.trim().slice(0, 120);
  chat.updated_at = utcNow();
  res.json({ chat });
});

app.delete("/chats/:chatId", (req: Request, res: Response) => {
  const chatId = String(req.params.chatId);
  if (!chats.has(chatId)) {
    res.status(404).json({ error: "Chat not found." });
    return;
  }
  chats.delete(chatId);
  messagesByChat.delete(chatId);
  const controller = activeStreams.get(chatId);
  if (controller) {
    controller.abort();
    activeStreams.delete(chatId);
  }
  res.json({ deleted: true, id: chatId });
});

// Streaming chat endpoint (JSON or multipart/form-data with attachment)
app.post("/api/chat", upload.single("file"), async (req: Request, res: Response) => {
  let chatId: string | null = null;
  let isRetry = false;
  let retryMessageId: number | null = null;
  let webSearchMode = "auto";
  let messages: Array<{ role: "user" | "assistant"; content: string }>;
  const uploadedFile = req.file;

  try {
    if (req.is("multipart/form-data")) {
      const rawMessagesStr = typeof req.body?.messages === "string" ? req.body.messages : "[]";
      chatId =
        typeof req.body?.chat_id === "string" && req.body.chat_id.trim()
          ? req.body.chat_id.trim()
          : null;
      isRetry = String(req.body?.retry || "").trim().toLowerCase() === "true";
      webSearchMode = String(req.body?.web_search || "auto").trim().toLowerCase();
      messages = sanitizeMessages(JSON.parse(rawMessagesStr));
    } else {
      chatId =
        typeof req.body?.chat_id === "string" && req.body.chat_id.trim()
          ? req.body.chat_id.trim()
          : null;
      isRetry = Boolean(req.body?.retry);
      webSearchMode = String(req.body?.web_search || "auto").trim().toLowerCase();
      if (typeof req.body?.message_id === "number") {
        retryMessageId = req.body.message_id;
      }
      messages = sanitizeMessages(req.body?.messages);
    }
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : "Invalid request payload." });
    return;
  }

  const latestUserPrompt = messages[messages.length - 1].content;
  let attachmentInfo: string | null = null;
  if (uploadedFile) {
    const mime = guessMimeType(uploadedFile.originalname, uploadedFile.mimetype);
    const kind = mime.startsWith("image/")
      ? "Photo"
      : mime.startsWith("video/")
        ? "Video"
        : "File";
    attachmentInfo = `${kind}: ${uploadedFile.originalname}`;
  }

  let chatRow = chatId ? chats.get(chatId) : undefined;
  if (!chatRow) {
    chatRow = createChatRow(generateChatTitle(latestUserPrompt, uploadedFile?.originalname));
    chatId = chatRow.id;
  } else if (chatRow.title === "New Chat" && !isRetry) {
    const count = (messagesByChat.get(chatRow.id) ?? []).length;
    if (count === 0) {
      chatRow.title = generateChatTitle(latestUserPrompt, uploadedFile?.originalname);
    }
  }

  let userMessageId: number | null = null;
  let contextMessages: Array<{ role: "user" | "assistant"; content: string }>;

  if (isRetry) {
    let beforeId = retryMessageId;
    if (beforeId === null) {
      const list = messagesByChat.get(chatRow.id) ?? [];
      for (let i = list.length - 1; i >= 0; i--) {
        if (list[i].role === "assistant") {
          beforeId = list[i].id;
          break;
        }
      }
    }
    const prior = getContextBeforeMessage(chatRow.id, beforeId, CONTEXT_HISTORY_LIMIT + 1);
    if (prior.length === 0 || prior[prior.length - 1].role !== "user") {
      contextMessages = [
        ...messages.slice(-(CONTEXT_HISTORY_LIMIT + 1), -1).map((m) => ({
          role: m.role,
          content: truncateText(m.content),
        })),
        { role: "user", content: latestUserPrompt },
      ];
    } else {
      contextMessages = [...prior.slice(0, -1), { role: "user", content: latestUserPrompt }];
    }
  } else {
    const savedUser = saveMessageRow(chatRow.id, "user", latestUserPrompt, attachmentInfo);
    userMessageId = savedUser.id;
    const prior = getContextBeforeMessage(chatRow.id, savedUser.id, CONTEXT_HISTORY_LIMIT);
    contextMessages = [...prior, { role: "user", content: latestUserPrompt }];
  }

  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders?.();

  const abortController = new AbortController();
  activeStreams.set(chatRow.id, abortController);
  res.on("close", () => {
    if (!res.writableEnded) {
      abortController.abort();
    }
  });

  res.write(
    formatSse({
      meta: {
        chat_id: chatRow.id,
        chat_title: chatRow.title,
        user_message_id: userMessageId,
      },
    })
  );

  if (!process.env.GEMINI_API_KEY) {
    res.write(
      formatSse({
        error: "GEMINI_API_KEY is not configured. Please add it in your project environment settings.",
      })
    );
    activeStreams.delete(chatRow.id);
    res.end();
    return;
  }

  const useSearch = shouldUseWebSearch(webSearchMode, latestUserPrompt);
  const sourcesMap = new Map<string, SourceLink>();
  let fullReply = "";

  try {
    if (useSearch) {
      res.write(formatSse({ status: "Searching the web..." }));
    }

    const requestBody: Record<string, unknown> = {
      model: "gemini-helium",
      system_instruction: loadSystemPrompt(),
      input: buildConversationInput(contextMessages, uploadedFile),
      stream: true,
      store: false,
    };
    if (useSearch) {
      requestBody.tools = [{ type: "google_search" }];
    }

    const stream = (await getAi().interactions.create(
      requestBody as unknown as Parameters<GoogleGenAI["interactions"]["create"]>[0]
    )) as unknown as AsyncIterable<Record<string, unknown>>;

    for await (const event of stream) {
      if (abortController.signal.aborted) {
        res.write(formatSse({ stopped: true }));
        break;
      }

      const eventType = event.event_type;
      if (eventType === "step.delta") {
        const delta = event.delta as Record<string, unknown> | undefined;
        if (delta?.type === "text" && typeof delta.text === "string" && delta.text) {
          fullReply += delta.text;
          res.write(formatSse({ token: delta.text }));
        }
        if (delta && Array.isArray(delta.annotations)) {
          for (const ann of delta.annotations) {
            if (ann && typeof ann === "object") {
              const a = ann as Record<string, unknown>;
              if (a.type === "url_citation") {
                addSource(sourcesMap, a.url, a.title);
              }
            }
          }
        }
      } else if (eventType === "interaction.completed") {
        const interaction = event.interaction as Record<string, unknown> | undefined;
        if (interaction) {
          extractSourcesFromSteps(interaction.steps, sourcesMap);
        }
      }
    }

    if (!abortController.signal.aborted) {
      const sources = Array.from(sourcesMap.values());
      const trimmed = fullReply.trim();
      let savedAssistantId: number | null = null;
      if (trimmed) {
        const saved = isRetry
          ? replaceAssistantMessage(chatRow.id, trimmed, retryMessageId, sources, useSearch)
          : saveMessageRow(chatRow.id, "assistant", trimmed, null, sources, useSearch);
        savedAssistantId = saved.id;
      }
      res.write(
        formatSse({
          done: true,
          chat_id: chatRow.id,
          chat_title: chatRow.title,
          assistant_message_id: savedAssistantId,
          searched_web: useSearch || sources.length > 0,
          sources,
        })
      );
    }
  } catch (err) {
    if (abortController.signal.aborted) {
      res.write(formatSse({ stopped: true }));
    } else {
      res.write(formatSse({ error: formatFriendlyError(err) }));
    }
  } finally {
    if (activeStreams.get(chatRow.id) === abortController) {
      activeStreams.delete(chatRow.id);
    }
    if (!res.writableEnded) {
      res.end();
    }
  }
});

// Stop active streaming generation
app.post("/stop_agent", (req: Request, res: Response) => {
  const chatId = typeof req.body?.chat_id === "string" ? req.body.chat_id.trim() : "";
  if (chatId && activeStreams.has(chatId)) {
    activeStreams.get(chatId)?.abort();
    activeStreams.delete(chatId);
    res.json({ ok: true, stopped: true });
    return;
  }
  let stoppedAny = false;
  for (const [id, ctrl] of activeStreams.entries()) {
    ctrl.abort();
    activeStreams.delete(id);
    stoppedAny = true;
  }
  res.json({ ok: true, stopped: stoppedAny });
});

// Text-to-Speech using Gemini 3.8 Flash Lite TTS
app.post("/tts", async (req: Request, res: Response) => {
  const rawText = req.body?.text;
  if (typeof rawText !== "string") {
    res.status(400).json({ error: "Text must be a string." });
    return;
  }
  const cleanedText = cleanTextForTts(rawText);
  if (!cleanedText) {
    res.status(400).json({ error: "No speakable text provided." });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: "GEMINI_API_KEY is not configured in your environment settings." });
    return;
  }

  const language = TAMIL_CHAR_RE.test(cleanedText) ? "ta-IN" : "en-IN";
  try {
    const interaction = await getAudioAi().interactions.create({
      model: "gemini-3.8-flash-lite-tts",
      input: [
        {
          type: "text",
          text: cleanedText,
          annotations: [
            {
              type: "speech_metadata",
              style: "Warm, natural, expressive, and clear",
            },
          ],
        },
      ],
      response_format: { type: "audio" },
      generation_config: {
        speech_config: [
          {
            language,
            voice: "Kore",
          },
        ],
      },
      store: false,
    } as unknown as Parameters<GoogleGenAI["interactions"]["create"]>[0]);

    const audioData = (interaction as unknown as { output_audio?: { data?: string; mime_type?: string } }).output_audio;
    if (!audioData?.data) {
      res.status(502).json({ error: "No audio returned by TTS model." });
      return;
    }
    const wavBuffer = Buffer.from(audioData.data, "base64");
    res.setHeader("Content-Type", audioData.mime_type || "audio/wav");
    res.setHeader("Cache-Control", "no-store");
    res.send(wavBuffer);
  } catch (err) {
    res.status(502).json({ error: `Text-to-Speech failed: ${formatFriendlyError(err)}` });
  }
});

// Speech-to-Text transcription using Gemini 3.5 Transcribe
app.post("/transcribe", upload.single("audio"), async (req: Request, res: Response) => {
  const audioFile = req.file;
  if (!audioFile || audioFile.buffer.length === 0) {
    res.status(400).json({ error: "No audio file received." });
    return;
  }
  if (!process.env.GEMINI_API_KEY) {
    res.status(503).json({ error: "GEMINI_API_KEY is not configured in your environment settings." });
    return;
  }

  const rawMode = String(req.body?.mode || "auto").trim().toLowerCase();
  const mode = rawMode in TRANSCRIPTION_PROMPTS ? rawMode : "auto";
  const cleanMime = (audioFile.mimetype || "audio/webm").split(";")[0].trim() || "audio/webm";

  try {
    const interaction = await getAudioAi().interactions.create({
      model: "gemini-3.5-transcribe",
      input: [
        {
          type: "audio",
          data: audioFile.buffer.toString("base64"),
          mime_type: cleanMime,
        },
        {
          type: "text",
          text: TRANSCRIPTION_PROMPTS[mode],
        },
      ],
      store: false,
    } as unknown as Parameters<GoogleGenAI["interactions"]["create"]>[0]);

    const outputText = (interaction as unknown as { output_text?: string }).output_text ?? "";
    res.json({ text: outputText.trim().replace(/^["']|["']$/g, "") });
  } catch (err) {
    res.status(502).json({ error: `Transcription failed: ${formatFriendlyError(err)}` });
  }
});

// Desktop-only endpoints gracefully disabled in cloud web runtime
app.post("/api/agent/approve", (_req: Request, res: Response) => {
  res.status(501).json({ error: "Host automation approvals are not supported in the web runtime." });
});

app.get("/api/live/status", (_req: Request, res: Response) => {
  res.json({ in_control: false, available: false });
});

app.get("/api/live/frame", (_req: Request, res: Response) => {
  res.status(403).json({ error: "Live desktop capture is not available in the cloud web runtime." });
});

app.get("/api/live/stream", (_req: Request, res: Response) => {
  res.status(403).json({ error: "Live desktop stream is not available in the cloud web runtime." });
});

app.post("/api/live/take-control", (_req: Request, res: Response) => {
  res.status(403).json({ error: "Live desktop control is not available in the cloud web runtime." });
});

app.post("/api/live/resume", (_req: Request, res: Response) => {
  res.status(403).json({ error: "Live desktop control is not available in the cloud web runtime." });
});

app.post("/api/live/input", (_req: Request, res: Response) => {
  res.status(403).json({ error: "Live desktop control is not available in the cloud web runtime." });
});

app.get("/api/reminders", (_req: Request, res: Response) => {
  res.json({ pending: [], fired_notifications: [] });
});

// JSON error handler so malformed uploads/requests never crash the serverless function
app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
  if (err instanceof multer.MulterError) {
    if (err.code === "LIMIT_FILE_SIZE") {
      res.status(413).json({
        error: `File is too large. Maximum allowed size is ${Math.round(MAX_UPLOAD_BYTES / (1024 * 1024))} MB.`,
      });
      return;
    }
    res.status(400).json({ error: err.message });
    return;
  }
  const message = err instanceof Error ? err.message : "Internal server error.";
  res.status(500).json({ error: message });
});

export default app;
