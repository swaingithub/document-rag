"""Lightweight Document Q&A (RAG) app — modern dark theme, live streaming, zero model downloads.

Stack:
- Streamlit           UI
- NumPy BM25          local retrieval (no GPU, no torch, no model downloads)
- OpenRouter          free LLM for grounded answer generation + query rewriting

Run:  streamlit run app.py
"""

from __future__ import annotations

import difflib
import html
import io
import ipaddress
import json
import os
import re
import socket
import time
import urllib.request
import urllib.robotparser
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from datetime import datetime
from urllib.parse import urldefrag, urljoin, urlparse

import numpy as np
import streamlit as st
from docx import Document
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"

# Any OpenAI-compatible endpoint works: cloud or local.
PROVIDERS: dict[str, dict] = {
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free",
        "env": "OPENROUTER_API_KEY",
        "local": False,
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env": "OPENAI_API_KEY",
        "local": False,
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "env": "GROQ_API_KEY",
        "local": False,
    },
    "Together AI": {
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "env": "TOGETHER_API_KEY",
        "local": False,
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "env": "DEEPSEEK_API_KEY",
        "local": False,
    },
    "Mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest",
        "env": "MISTRAL_API_KEY",
        "local": False,
    },
    "Ollama (local)": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "env": "OLLAMA_API_KEY",
        "local": True,
    },
    "LM Studio (local)": {
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
        "env": "LMSTUDIO_API_KEY",
        "local": True,
    },
    "Custom": {
        "base_url": "",
        "model": "",
        "env": "OPENAI_API_KEY",
        "local": False,
    },
}
CHUNK_WORDS = 350
CHUNK_OVERLAP_WORDS = 60
TOP_K = 4
BM25_TOP_K = 8
RRF_K = 60
FUSED_TOP_K = 4
MAX_CONTEXT_CHARS = 1600
MAX_ANSWER_TOKENS = 1500
REWRITE_HISTORY_CHARS = 400
BM25_K1 = 1.5
BM25_B = 0.75

# Local persistence (gitignored). No API keys are ever written here.
STORE_PATH = Path("./rag_store.json")

# Web documentation ingestion
FETCH_TIMEOUT = 10
MAX_PAGE_BYTES = 2_000_000
MAX_CRAWL_PAGES = 30
MAX_SITEMAP_URLS = 300
WEB_CHUNK_WORDS = 220
WEB_CHUNK_OVERLAP = 40
CRAWL_DELAY = 0.15
USER_AGENT = "DocumentQA/1.0 (+local RAG app)"

FALLBACK_ANSWER = "I could not find the answer to that in the uploaded documents."
MISSING_KEY_ERROR = "Missing API key. Add it in the sidebar or set the provider's API key environment variable."

SYSTEM_PROMPT = f"""You are a document question-answering assistant. Answer strictly from the CONTEXT supplied by the user.

Rules:
1. Use ONLY the CONTEXT. Do not use outside knowledge and do not guess.
2. After every claim, add an inline citation in the exact format [Filename, Page X], taking the filename and page number from the context headers.
3. If the CONTEXT does not contain the answer, reply only with: {FALLBACK_ANSWER}
4. If sources disagree, say so and cite both.

Answer style (clean and scannable):
- Start directly with the answer in the first sentence. Never restate the question or add filler.
- Use clean bullet points with **bold lead-ins** for key concepts, steps, or comparisons.
- Use short, natural paragraphs (2-3 sentences max) and Markdown tables when comparing multiple items.
- Use at most 2-3 clear ### headings for longer multi-part answers.
- Write clearly in your own words; use brief quotes only when exact phrasing matters."""

REWRITE_SYSTEM_PROMPT = """You are a query intelligence assistant. Given a conversation history and a new user question, produce a JSON object with:
1. "standalone_query": a typo-corrected, self-contained search query that resolves pronouns and follow-ups (e.g., "explain the second one" -> "explain Experienced Artist in the music analogy").
2. "intent": one of "metadata", "summary", or "qa".
   - "metadata": questions about document inventory, page counts, file names, total chunks.
   - "summary": requests to summarize, overview, or key topics of the documents.
   - "qa": standard analytical questions about document content.
3. "query_variants": 2-3 concise keyword/synonym variations of standalone_query to improve keyword recall.

Respond ONLY with valid JSON, no markdown fences, no extra text."""

# ---------------------------------------------------------------------------
# CSS — clean modern dark theme (Streamlit renders LaTeX with KaTeX)
# ---------------------------------------------------------------------------
ANIMATION_CSS = """
<style>
/* ============================================================
   Clean dark theme + crisp sans-serif prose
   ============================================================ */
.stApp {
  background: #131314;
  color: #E3E3E3;
}

/* Hide Streamlit chrome */
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
#MainMenu,
footer,
.stDecoration {
  display: none !important;
}

/* Layout */
.main .block-container {
  max-width: 780px;
  margin: 0 auto;
  padding-top: 1.6rem;
  padding-bottom: 5.5rem;
}

/* Typography */
html, body, [class*="css"] {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

.app-header {
  display: flex;
  align-items: center;
  gap: 10px;
  margin: 0 0 4px 0;
}
.app-title {
  font-size: 1.55rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  margin: 0;
  color: #F0F4F9;
}
.app-subtitle {
  font-size: 0.85rem;
  color: #9AA0A6;
  margin: 0 0 16px 0;
}
.empty-state {
  text-align: center;
  color: #E3E3E3;
  font-size: 1.45rem;
  font-weight: 500;
  letter-spacing: -0.02em;
  margin: 8vh 0 1.25rem 0;
}

/* KPI line */
.kpi-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.72rem;
  color: #8E918F;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 0 0 16px 0;
}
.kpi-row b { color: #C4C7C5; font-weight: 500; }
.kpi-sep { color: #444746; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #1E1F20 !important;
  border-right: 1px solid #2D2E30;
}
[data-testid="stSidebar"] * { color: #E3E3E3; }
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-size: 0.72rem !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #9AA0A6 !important;
  font-weight: 600 !important;
}
[data-testid="stSidebar"] .stButton { margin-bottom: 4px; }

/* Buttons */
.stButton > button {
  border-radius: 10px !important;
  border: 1px solid #3C4043 !important;
  background: transparent !important;
  color: #E3E3E3 !important;
  font-size: 0.84rem !important;
  padding: 0.44rem 0.95rem !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}
.stButton > button:hover {
  background: #282A2C !important;
  border-color: #5F6368 !important;
}
.stButton > button[kind="primary"] {
  background: #1E2530 !important;
  border-color: #32445C !important;
  color: #A8C7FA !important;
  font-weight: 500 !important;
}
.stButton > button[kind="primary"]:hover {
  background: #26303F !important;
  border-color: #A8C7FA !important;
}

/* Inputs: one clean border, no focus ring */
.stTextInput input, .stTextArea textarea {
  background: transparent !important;
  border: none !important;
  color: #E3E3E3 !important;
  box-shadow: none !important;
  outline: none !important;
}
.stTextInput div[data-baseweb="input"],
.stTextArea div[data-baseweb="textarea"] {
  background: #131314 !important;
  border: 1px solid #3C4043 !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  outline: none !important;
}
.stTextInput div[data-baseweb="base-input"],
.stTextArea div[data-baseweb="base-input"] {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  outline: none !important;
}
.stTextInput div[data-baseweb="input"]:focus,
.stTextInput div[data-baseweb="input"]:focus-within,
.stTextInput div[data-baseweb="base-input"]:focus-within,
.stTextArea div[data-baseweb="textarea"]:focus,
.stTextArea div[data-baseweb="textarea"]:focus-within,
.stTextInput input:focus,
.stTextArea textarea:focus {
  border-color: #3C4043 !important;
  box-shadow: none !important;
  outline: none !important;
}
.stTextInput button {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: #9AA0A6 !important;
}
/* Streamlit 1.68 react-aria input root (the element that actually draws the border) */
[data-testid="stTextInputRootElement"],
[data-testid="stTextAreaRootElement"] {
  background: #131314 !important;
  border: 1px solid #3C4043 !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  outline: none !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within {
  border-color: #3C4043 !important;
  box-shadow: none !important;
}
[data-testid="stTextInputField"],
[data-testid="stTextAreaField"] {
  border: none !important;
  outline: none !important;
  box-shadow: none !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
  background: #131314 !important;
  border: 1px dashed #3C4043 !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: #A8C7FA !important;
}
/* File chips: drop the light icon tile */
[data-testid="stFileChip"] > div:first-child {
  background: transparent !important;
  color: #9AA0A6 !important;
}

/* Alerts */
.stAlert, .stSuccess, .stWarning, .stError {
  border-radius: 12px !important;
  border: 1px solid #3C4043 !important;
  background: #1E1F20 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
  background: transparent !important;
  border: none !important;
  padding: 0.15rem 0 0.45rem 0 !important;
}
[data-testid^="stChatMessageAvatar"] { display: none !important; }

/* Assistant prose: clean sans-serif */
[data-testid="stChatMessage"] .stMarkdown p,
[data-testid="stChatMessage"] .stMarkdown li,
[data-testid="stChatMessage"] .stMarkdown h1,
[data-testid="stChatMessage"] .stMarkdown h2,
[data-testid="stChatMessage"] .stMarkdown h3 {
  font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: #E3E3E3;
  line-height: 1.65;
}
[data-testid="stChatMessage"] .stMarkdown p {
  font-size: 0.96rem;
  margin: 0.35rem 0;
}
[data-testid="stChatMessage"] .stMarkdown strong {
  color: #F8F9FA;
  font-weight: 600;
}
[data-testid="stChatMessage"] .stMarkdown h1 {
  font-size: 1.24rem;
  font-weight: 600;
  margin: 0.7rem 0 0.25rem 0;
}
[data-testid="stChatMessage"] .stMarkdown h2 {
  font-size: 1.1rem;
  font-weight: 600;
  margin: 0.6rem 0 0.22rem 0;
}
[data-testid="stChatMessage"] .stMarkdown h3 {
  font-size: 0.98rem;
  font-weight: 600;
  margin: 0.5rem 0 0.18rem 0;
  color: #A8C7FA;
}
[data-testid="stChatMessage"] .stMarkdown ul,
[data-testid="stChatMessage"] .stMarkdown ol {
  margin: 0.25rem 0 0.45rem 0;
  padding-left: 1.3rem;
}
[data-testid="stChatMessage"] .stMarkdown li {
  font-size: 0.95rem;
  margin: 0.16rem 0;
}
[data-testid="stChatMessage"] .stMarkdown table {
  margin: 0.45rem 0;
  font-size: 0.86rem;
  border-collapse: collapse;
}
[data-testid="stChatMessage"] .stMarkdown th,
[data-testid="stChatMessage"] .stMarkdown td {
  padding: 6px 10px;
  border: 1px solid #333537;
}
[data-testid="stChatMessage"] .stMarkdown code {
  font-size: 0.84em;
  background: #1E1F20;
  padding: 1px 5px;
  border-radius: 5px;
}
[data-testid="stChatMessage"] .stMarkdown hr { margin: 0.6rem 0; border-color: #2D2E30; }

/* User bubble */
.user-bubble {
  background: #282A2C;
  border: 1px solid #3C4043;
  border-radius: 18px 18px 4px 18px;
  padding: 9px 15px;
  margin-left: auto;
  width: fit-content;
  max-width: 85%;
  font-size: 0.94rem;
  line-height: 1.5;
  color: #F0F4F9;
}

/* Timestamps */
.ts-caption {
  font-size: 0.66rem;
  color: #747775;
  margin: 2px 0 0 0;
  line-height: 1.2;
}
.ts-caption.user-ts {
  text-align: right;
  padding-right: 2px;
}

/* Expanders: slim pill header instead of a full-width box */
[data-testid="stExpander"] {
  border: none !important;
  background: transparent !important;
  margin: 0 !important;
}
[data-testid="stExpander"] details,
[data-testid="stExpanderDetails"] {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}
[data-testid="stExpander"] summary {
  width: fit-content !important;
  border: 1px solid #2D2E30 !important;
  border-radius: 999px !important;
  background: #1A1B1C !important;
  padding: 3px 12px !important;
  font-size: 0.75rem !important;
  color: #9AA0A6 !important;
  transition: all 0.15s ease !important;
}
[data-testid="stExpander"] summary:hover {
  color: #E3E3E3 !important;
  border-color: #5F6368 !important;
}
[data-testid="stExpander"] summary p {
  font-size: 0.75rem !important;
  margin: 0 !important;
}
[data-testid="stExpander"] summary svg {
  width: 14px !important;
  height: 14px !important;
}

/* Source cards */
.source-card {
  background: #141516;
  border: 1px solid #26282B;
  border-radius: 8px;
  padding: 10px 12px;
  margin: 6px 0;
  transition: border-color 0.15s ease, background 0.15s ease;
}
.source-card:hover {
  border-color: #5F6368;
  background: #17181A;
}
.source-head {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  font-size: 0.78rem;
  color: #E3E3E3;
}
.source-name { font-weight: 500; }
.source-score {
  margin-left: auto;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.66rem;
  color: #747775;
}
.source-text {
  margin-top: 6px;
  font-size: 0.78rem;
  color: #9AA0A6;
  white-space: pre-wrap;
  line-height: 1.55;
  max-height: 7.5rem;
  overflow-y: auto;
  padding-right: 4px;
}
.source-text::-webkit-scrollbar { width: 6px; }
.source-text::-webkit-scrollbar-thumb {
  background: #2D2E30;
  border-radius: 3px;
}
.source-url {
  margin-top: 3px;
  font-size: 0.68rem;
  color: #747775;
  word-break: break-all;
}
.page-badge {
  background: #131314;
  border: 1px solid #3C4043;
  color: #A8C7FA;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 0.66rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  white-space: nowrap;
}

/* Citation pills */
.cite-pill {
  display: inline-block;
  background: #1E2530;
  border: 1px solid #32445C;
  color: #A8C7FA;
  border-radius: 6px;
  padding: 0 6px;
  font-size: 0.71rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 0 2px;
  vertical-align: baseline;
  white-space: nowrap;
}

/* Minimal activity line */
.activity {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 2px 0 8px 0;
  font-size: 0.82rem;
  color: #9AA0A6;
}
.activity-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #A8C7FA;
  animation: activityPulse 1.2s ease-in-out infinite;
}
@keyframes activityPulse {
  0%, 100% { opacity: 0.35; transform: scale(0.85); }
  50%      { opacity: 1; transform: scale(1); }
}
.activity-detail {
  color: #747775;
  font-size: 0.72rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin-left: 2px;
}

/* Chat composer */
[data-testid="stChatInput"] {
  background: #1E1F20 !important;
  border: 1px solid #3C4043 !important;
  border-radius: 24px !important;
  padding: 3px 6px !important;
  box-shadow: none !important;
  outline: none !important;
}
[data-testid="stChatInput"] *,
[data-testid="stChatInput"] *:focus,
[data-testid="stChatInput"] *:focus-visible {
  border: none !important;
  outline: none !important;
  box-shadow: none !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: #3C4043 !important;
}
/* Inner wrappers draw a warmer rounded background that looks like a 2nd ring.
   Only divs are cleared, so the submit button keeps its accent. */
[data-testid="stChatInput"] div {
  background: transparent !important;
}
[data-testid="stChatInput"] textarea {
  background: transparent !important;
  color: #E3E3E3 !important;
  font-size: 0.94rem !important;
}
[data-testid="stChatInputSubmitButton"] {
  background: #A8C7FA !important;
  color: #062E6F !important;
  border: none !important;
  border-radius: 50% !important;
}
[data-testid="stChatInputSubmitButton"]:hover {
  background: #C2D7FC !important;
}

/* Action row */
[class*="st-key-actions_"] {
  gap: 0 !important;
  align-items: center !important;
  min-height: 0 !important;
}
[class*="st-key-actions_"] [data-testid="stElementContainer"] {
  margin: 0 !important;
  padding: 0 !important;
  min-height: 0 !important;
}
.action-btn {
  background: transparent;
  border: 1px solid transparent;
  color: #C4C7C5;
  width: 24px;
  height: 24px;
  padding: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  cursor: pointer;
  opacity: 0.85;
  transition: all 0.15s ease;
}
.action-btn:hover {
  opacity: 1;
  color: #FFFFFF;
  background: #282A2C;
}

/* Streaming caret */
@keyframes caretBlink {
  0%, 49% { opacity: 1; }
  50%, 100% { opacity: 0; }
}
.stream-caret {
  display: inline-block;
  width: 2px;
  height: 1.05em;
  background: #A8C7FA;
  margin-left: 2px;
  vertical-align: -2px;
  animation: caretBlink 1s step-end infinite;
}

/* Sidebar document list */
.doc-item {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 0;
  font-size: 0.78rem;
  color: #E3E3E3;
  border-bottom: 1px solid #2D2E30;
}
.doc-item:last-child { border-bottom: none; }
.doc-count {
  color: #8E918F;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
}

/* KaTeX */
.katex { font-size: 1.02em; }
.katex-display {
  overflow-x: auto;
  overflow-y: hidden;
  padding: 4px 0;
  margin: 0.6rem 0 !important;
  text-align: left !important;
}

/* Rhythm */
.main [data-testid="stVerticalBlock"] { gap: 0.24rem !important; }
.element-container:empty { display: none !important; }
.stDivider > div { border-color: #2D2E30 !important; margin: 0.4rem 0 !important; }

/* Remove focus rings everywhere */
*:focus,
*:focus-visible,
*:focus-within {
  outline: none !important;
  box-shadow: none !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus,
[data-testid="stChatInput"]:focus-within,
[data-testid="stFileUploaderDropzone"]:focus,
[data-testid="stFileUploaderDropzone"]:focus-within {
  border-color: #3C4043 !important;
}

/* Sources scroll area */
[class*="st-key-sources_scroll_"] {
  border: none !important;
}

/* Sources toggle pill */
[class*="st-key-sources_toggle_"] .stButton > button {
  width: fit-content !important;
  border-radius: 999px !important;
  padding: 3px 12px !important;
  font-size: 0.75rem !important;
  background: #1A1B1C !important;
  border: 1px solid #2D2E30 !important;
  color: #9AA0A6 !important;
}
[class*="st-key-sources_toggle_"] .stButton > button:hover {
  border-color: #5F6368 !important;
  color: #E3E3E3 !important;
}

/* Professional code blocks */
[data-testid="stChatMessage"] .stMarkdown pre {
  background: #0F1113 !important;
  border: 1px solid #2A2D35 !important;
  border-radius: 10px !important;
  padding: 12px 14px !important;
  overflow-x: auto !important;
  font-size: 0.82rem !important;
  line-height: 1.5 !important;
}
[data-testid="stChatMessage"] .stMarkdown pre code {
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  font-size: 0.82rem !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Light theme overrides
# ---------------------------------------------------------------------------
LIGHT_CSS = """
<style>
/* ============================================================
   Light theme overrides
   ============================================================ */
.stApp { background: #F7F7F5 !important; color: #000000 !important; }
.app-title { color: #000000 !important; }
.app-subtitle { color: #6B7280 !important; }
.empty-state { color: #000000 !important; }

[data-testid="stSidebar"] {
  background: #F0EFEA !important;
  border-right: 1px solid #E5E3DE !important;
}
[data-testid="stSidebar"] * { color: #000000 !important; }
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #6B7280 !important; }

.stButton > button {
  background: #FFFFFF !important;
  border: 1px solid #D1D5DB !important;
  color: #000000 !important;
}
.stButton > button:hover {
  background: #F3F4F6 !important;
  border-color: #9CA3AF !important;
  color: #000000 !important;
}
.stButton > button[kind="primary"] {
  background: #2563EB !important;
  border-color: #2563EB !important;
  color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:hover {
  background: #1D4ED8 !important;
  border-color: #1D4ED8 !important;
}

/* Primary buttons keep their own foreground; the sidebar color reset must not
   turn their icons dark. Disabled primaries get a quiet neutral surface. */
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"],
.stButton > button[kind="primary"]:hover {
  background: #2563EB !important;
  border-color: #2563EB !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] *,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover *,
.stButton > button[kind="primary"] *,
.stButton > button[kind="primary"]:hover * {
  color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
  background: #1D4ED8 !important;
  border-color: #1D4ED8 !important;
}
[data-testid="stBaseButton-primary"]:disabled,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:disabled {
  background: #F3F4F6 !important;
  border-color: #E5E7EB !important;
  color: #000000 !important;
}
[data-testid="stBaseButton-primary"]:disabled *,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:disabled * {
  color: #000000 !important;
}

[data-testid="stTextInputRootElement"],
[data-testid="stTextAreaRootElement"] {
  background: #FFFFFF !important;
  border: 1px solid #D1D5DB !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within {
  border-color: #2563EB !important;
}
.stTextInput input, .stTextArea textarea { color: #000000 !important; }
.stTextInput input::placeholder,
.stTextArea textarea::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
  color: #9CA3AF !important;
  opacity: 1 !important;
}
hr { border-color: #E5E7EB !important; }
[data-testid="stAlert"] {
  background: #FFFFFF !important;
  color: #000000 !important;
  border: 1px solid #E5E7EB !important;
}
[data-testid="stAlertContainer"] {
  background: #FFFFFF !important;
  color: #000000 !important;
  border: 1px solid #E5E7EB !important;
}
[data-testid="stAlertContainer"] *,
[data-testid^="stAlertContent"] * {
  color: #000000 !important;
}

[data-testid="stFileUploaderDropzone"] {
  background: #FFFFFF !important;
  border: 1px dashed #D1D5DB !important;
}
[data-testid="stFileChip"] > div:first-child { color: #6B7280 !important; }

.stAlert, .stSuccess, .stWarning, .stError {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}

[data-testid="stChatMessage"] .stMarkdown p,
[data-testid="stChatMessage"] .stMarkdown li,
[data-testid="stChatMessage"] .stMarkdown h1,
[data-testid="stChatMessage"] .stMarkdown h2,
[data-testid="stChatMessage"] .stMarkdown h3 { color: #000000 !important; }
[data-testid="stChatMessage"] .stMarkdown h3 { color: #1D4ED8 !important; }
[data-testid="stChatMessage"] .stMarkdown strong { color: #000000 !important; }
[data-testid="stChatMessage"] .stMarkdown th,
[data-testid="stChatMessage"] .stMarkdown td { border-color: #E5E7EB !important; }

.user-bubble {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}

.stApp .ts-caption, .stApp .ts-caption:hover { color: #6B7280 !important; }

[data-testid="stExpander"] summary { color: #6B7280 !important; }
[data-testid="stExpander"] summary:hover { color: #000000 !important; }

.source-card {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
}
.source-card:hover { border-color: #BFDBFE !important; background: #FAFAF9 !important; }
.source-head { color: #000000 !important; }
.source-score, .source-url { color: #9CA3AF !important; }
.source-text { color: #000000 !important; }
.page-badge {
  background: #F3F4F6 !important;
  border: 1px solid #E5E7EB !important;
  color: #2563EB !important;
}

.cite-pill {
  background: #EFF6FF !important;
  border: 1px solid #BFDBFE !important;
  color: #1D4ED8 !important;
}

.activity { color: #6B7280 !important; }
.stApp .activity-dot { background: #2563EB !important; }
.activity-detail { color: #9CA3AF !important; }

[data-testid="stChatInput"] {
  background: #FFFFFF !important;
  border: 1px solid #D1D5DB !important;
}
[data-testid="stChatInput"]:focus-within { border-color: #2563EB !important; }
[data-testid="stChatInput"] textarea { color: #000000 !important; }
[data-testid="stChatInputSubmitButton"] {
  background: #2563EB !important;
  color: #FFFFFF !important;
}

.action-btn { color: #6B7280 !important; }
.action-btn:hover { color: #000000 !important; background: #F3F4F6 !important; }

.doc-item { color: #000000 !important; border-bottom: 1px solid #E5E7EB !important; }
.doc-count { color: #9CA3AF !important; }

.stDivider > div { border-color: #E5E7EB !important; }

.kpi-row { color: #6B7280 !important; }
.kpi-row b { color: #000000 !important; }
.kpi-sep { color: #D1D5DB !important; }

[class*="st-key-sources_toggle_"] .stButton > button {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}
[class*="st-key-sources_toggle_"] .stButton > button:hover {
  background: #F3F4F6 !important;
  border-color: #9CA3AF !important;
  color: #000000 !important;
}

/* Keep code blocks dark for contrast; just soften the frame */
[data-testid="stChatMessage"] .stMarkdown pre {
  border-color: #E5E7EB !important;
}

/* Native light color scheme for browser-drawn widgets */
.stApp, .stApp * { color-scheme: light; }

/* Buttons rendered outside .stButton wrappers */
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-minimal"],
[data-testid="stBaseButton-headerNoPadding"],
[data-testid="stBaseButton-tertiary"] {
  background: #FFFFFF !important;
  border-color: #D1D5DB !important;
  color: #000000 !important;
}
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stBaseButton-minimal"]:hover,
[data-testid="stBaseButton-headerNoPadding"]:hover,
[data-testid="stBaseButton-tertiary"]:hover {
  background: #F3F4F6 !important;
  border-color: #9CA3AF !important;
}

/* Selectboxes and their dropdown menus */
[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectbox"] [role="combobox"] {
  background: #FFFFFF !important;
  border: 1px solid #D1D5DB !important;
  color: #000000 !important;
}
[data-testid="stSelectbox"] [role="group"]:focus-within {
  border-color: #2563EB !important;
}
[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] [role="combobox"] {
  color: #000000 !important;
}
[role="listbox"] {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}
[role="option"] {
  background: #FFFFFF !important;
  color: #000000 !important;
}
[role="option"]:hover,
[role="option"][aria-selected="true"] {
  background: #F3F4F6 !important;
  color: #000000 !important;
}

/* Tooltips */
[role="tooltip"] {
  background: #FFFFFF !important;
  color: #000000 !important;
  border: 1px solid #E5E7EB !important;
}

/* Loading spinner: dark on the light theme */
[data-testid="stSpinner"],
[data-testid="stSpinnerIcon"] {
  color: #000000 !important;
}
[data-testid="stSpinnerIcon"],
[data-testid="stSpinnerIcon"] * {
  stroke: #000000 !important;
  fill: #000000 !important;
  border-color: #000000 !important;
}

/* Chat composer bar */
[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"] {
  background: #F7F7F5 !important;
}

/* Sources / expander pill */
.stApp [data-testid="stExpander"] summary {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}
.stApp [data-testid="stExpander"] summary * {
  color: #000000 !important;
  fill: #000000 !important;
}
.stApp [data-testid="stExpander"] summary:hover {
  background: #F3F4F6 !important;
  border-color: #9CA3AF !important;
}

/* Selected file chips: light surface, no white ring around remove */
[data-testid="stFileChip"] {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  color: #000000 !important;
}
[data-testid="stFileChip"] * { color: #000000 !important; }
[data-testid="stFileChip"] > div:first-child { color: #6B7280 !important; }
[data-testid="stFileChipDeleteBtn"] button,
[data-testid="stFileChipDeleteBtn"] svg {
  background: transparent !important;
  border: none !important;
  color: #6B7280 !important;
  fill: #6B7280 !important;
}
</style>
"""

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    filename: str
    page: int
    chunk_id: int = 0
    url: str = ""
    section: str = ""


@dataclass
class BM25Index:
    chunks: list[Chunk]
    doc_tokens: list[list[str]]
    doc_freqs: list[dict[str, int]]
    idf: dict[str, float]
    avg_len: float
    k1: float = BM25_K1
    b: float = BM25_B

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = BM25_K1, b: float = BM25_B) -> "BM25Index":
        doc_tokens = [tokenize(chunk.text) for chunk in chunks]
        doc_freqs = [term_frequencies(tokens) for tokens in doc_tokens]

        n_docs = len(doc_tokens)
        doc_frequency: dict[str, int] = {}
        for freqs in doc_freqs:
            for term in freqs:
                doc_frequency[term] = doc_frequency.get(term, 0) + 1
        idf = {
            term: float(np.log(1 + (n_docs - df + 0.5) / (df + 0.5)))
            for term, df in doc_frequency.items()
        }
        avg_len = (
            float(np.mean([len(tokens) for tokens in doc_tokens])) if doc_tokens else 0.0
        )
        return cls(chunks, doc_tokens, doc_freqs, idf, avg_len, k1, b)

    def scores(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)
        result = np.zeros(len(self.chunks), dtype=np.float32)
        if not query_terms or not self.chunks or self.avg_len == 0:
            return result

        for i, freqs in enumerate(self.doc_freqs):
            length = len(self.doc_tokens[i])
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += idf * (tf * (self.k1 + 1)) / denominator
            result[i] = score
        return result

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        ranked = np.argsort(-scores)[:top_k]
        return [
            (self.chunks[i], float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


# ---------------------------------------------------------------------------
# Tokenization (BM25)
# ---------------------------------------------------------------------------
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be but by do does for from had has have he her his how i if
    in into is it its of on or she so than that the their them then there these they
    this to was we were what when where which who why will with you your""".split()
)

CITATION_RE = re.compile(r"\[\s*([^\[\]]+?)\s*,\s*Page\s*(\d+)\s*\]")


def _stem(token: str) -> str:
    """Light plural normalization so 'meals' matches 'meal' and 'policies' 'policy'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(token)
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS
    ]


def term_frequencies(tokens: list[str]) -> dict[str, int]:
    freqs: dict[str, int] = {}
    for token in tokens:
        freqs[token] = freqs.get(token, 0) + 1
    return freqs


def normalize_math(text: str) -> str:
    """Convert the LaTeX variants models emit into $...$ / $$...$$ for KaTeX.

    Existing math segments and TeX line-break spacing are protected first, so
    they are never re-wrapped or corrupted.
    """
    protected: list[str] = []

    def _protect(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"\x00P{len(protected) - 1}\x00"

    # TeX line-break spacing such as \\[2pt] must survive delimiter conversion.
    text = re.sub(
        r"\\\\\[\s*\d*\.?\d+\s*(?:pt|mm|cm|em|ex|in)\s*\]", _protect, text
    )

    # Standard delimiters.
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: f"$$\n{m.group(1).strip()}\n$$",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )

    # Protect already-valid math so the bare-delimiter rules cannot touch it.
    text = re.sub(r"\$\$.*?\$\$", _protect, text, flags=re.DOTALL)
    text = re.sub(r"\$[^$\n]+?\$", _protect, text)

    # Bare environments, e.g. \begin{aligned} ... \end{aligned}.
    text = re.sub(
        r"(\\begin\{[a-zA-Z*]+\}.*?\\end\{[a-zA-Z*]+\})",
        lambda m: f"\n$$\n{m.group(1)}\n$$\n",
        text,
        flags=re.DOTALL,
    )

    # Bare [ ... ] LaTeX (skip anything holding a protected segment).
    def _bracket(match: re.Match) -> str:
        body = match.group(1).strip()
        if body.startswith("$"):
            # Already math (e.g. an environment wrapped just above): drop the
            # surrounding brackets instead of nesting delimiters.
            return body
        if "\x00" in body:
            return match.group(0)
        display = "\\begin" in body or "\n" in body or len(body) > 100
        return f"$$\n{body}\n$$" if display else f"${body}$"

    text = re.sub(
        r"\[\s*([^\[\]]*?(?:\\|[_^])[^\[\]]*?)\s*\](?!\s*\()",
        _bracket,
        text,
        flags=re.DOTALL,
    )

    # Bare ( ... ) inline LaTeX with a clear math signal.
    def _paren(match: re.Match) -> str:
        body = match.group(1).strip()
        if "\x00" in body:
            return match.group(0)
        return f"${body}$"

    text = re.sub(
        r"\(\s*([^()\n]*?(?:\\|_(?=[^()\n]*[=^+]))[^()\n]*?)\s*\)",
        _paren,
        text,
    )

    for i, value in enumerate(protected):
        text = text.replace(f"\x00P{i}\x00", value)
    return text


def format_citations(text: str) -> str:
    """Style [Filename, Page X] citations and normalize LaTeX for KaTeX."""
    citations: list[str] = []

    def _keep(match: re.Match) -> str:
        citations.append(
            f'<span class="cite-pill">'
            f'[{match.group(1).strip()}, Page {match.group(2)}]</span>'
        )
        return f"\x00C{len(citations) - 1}\x00"

    # Protect citations so math normalization cannot mistake them for math.
    text = CITATION_RE.sub(_keep, text)
    text = re.sub(r"\](\s+)([,.\!?;:])", r"]\2", text)
    text = normalize_math(text)
    for i, span in enumerate(citations):
        text = text.replace(f"\x00C{i}\x00", span)
    # Tighten punctuation after the restored citation spans:
    # "[file.pdf, Page 9] ." -> "[file.pdf, Page 9]."
    text = re.sub(r"(</span>)\s+([,.\!?;:])", r"\1\2", text)
    return text


REFUSAL_PREFIXES = (
    "i could not",
    "i couldn't",
    "i cannot",
    "i can't",
    "the context does not",
    "the provided context does not",
)


def normalize_answer(text: str) -> str:
    """Force the exact fallback sentence when the model refuses in its own words."""
    stripped = text.strip()
    if not stripped or CITATION_RE.search(stripped) or len(stripped) > 320:
        return stripped
    if stripped.lower().startswith(REFUSAL_PREFIXES):
        return FALLBACK_ANSWER
    return stripped


# ---------------------------------------------------------------------------
# Document extraction and chunking
# ---------------------------------------------------------------------------
def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs for a PDF, DOCX or TXT file."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]

    if suffix == ".docx":
        document = Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return [(1, "\n".join(parts))]

    if suffix == ".txt":
        return [(1, data.decode("utf-8", errors="replace"))]

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    step = max(1, size - overlap)
    return [words[start : start + size] for start in range(0, len(words), step) if words[start : start + size]]


def chunk_pages(
    pages: list[tuple[int, str]],
    filename: str,
    size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_number, text in pages:
        words = text.split()
        if not words:
            continue
        for idx, piece in enumerate(chunk_words(words, size, overlap)):
            body = " ".join(piece).strip()
            if body:
                chunks.append(
                    Chunk(text=body, filename=filename, page=page_number, chunk_id=idx)
                )
    return chunks


# ---------------------------------------------------------------------------
# Web documentation ingestion (stdlib only)
# ---------------------------------------------------------------------------
SKIP_TAGS = {
    "script", "style", "noscript", "nav", "header", "footer", "aside",
    "form", "svg", "button", "select", "option", "iframe",
}
BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "li", "ul", "ol", "br", "pre",
    "table", "tr", "td", "th", "blockquote", "dd", "dt", "figure", "figcaption",
}


class DocsHTMLParser(HTMLParser):
    """Extract a title, readable sections and links from documentation HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.links: list[str] = []
        self.sections: list[tuple[str, str]] = []
        self._skip = 0
        self._in_title = False
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._heading = ""
        self._body: list[str] = []

    def _flush(self) -> None:
        body = re.sub(r"\s+", " ", " ".join(self._body)).strip()
        if body:
            self.sections.append((self._heading or "Introduction", body))
        self._body = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3", "h4"):
            self._flush()
            self._heading_tag = tag
            self._heading_parts = []
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        elif tag in BLOCK_TAGS:
            self._body.append(" ")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = False
        elif tag == self._heading_tag:
            self._heading = re.sub(r"\s+", " ", " ".join(self._heading_parts)).strip()
            self._heading_tag = None
        elif tag in BLOCK_TAGS:
            self._body.append(" ")

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            self.title += data
        elif self._heading_tag:
            self._heading_parts.append(data)
        else:
            self._body.append(data)

    def close(self):
        super().close()
        self._flush()
        self.title = re.sub(r"\s+", " ", self.title).strip()


def is_public_url(url: str) -> bool:
    """Block localhost, private and link-local targets (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
        )
    except (socket.gaierror, OSError):
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_public_url(newurl):
            raise ValueError("Redirect to a non-public URL blocked.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_url(url: str, allow_private: bool = False) -> tuple[str, str, bytes]:
    """Fetch a URL with size/time limits. Returns (final_url, content_type, data)."""
    if not allow_private and not is_public_url(url):
        raise ValueError("Only public http/https URLs are allowed.")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(
        *([] if allow_private else [_SafeRedirectHandler()])
    )
    with opener.open(request, timeout=FETCH_TIMEOUT) as response:
        final_url = response.geturl()
        content_type = (response.headers.get("Content-Type") or "").lower()
        data = response.read(MAX_PAGE_BYTES + 1)[:MAX_PAGE_BYTES]
    return final_url, content_type, data


_ROBOTS_CACHE: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def robots_allowed(url: str) -> bool:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in _ROBOTS_CACHE:
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        try:
            parser.read()
        except Exception:
            parser = None
        _ROBOTS_CACHE[origin] = parser
    parser = _ROBOTS_CACHE[origin]
    return True if parser is None else parser.can_fetch(USER_AGENT, url)


def source_label(url: str, title: str) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    if title and len(title) <= 60:
        return title
    parsed = urlparse(url)
    return f"{parsed.netloc}{parsed.path.rstrip('/') or '/'}"[:60]


def _store_chunk(state: "AppState", known: set, chunk: Chunk) -> int:
    key = (chunk.url or chunk.filename, chunk.page, chunk.text)
    if key in known:
        return 0
    state.chunks.append(chunk)
    known.add(key)
    return 1


def discover_sitemap_urls(
    origin: str, prefix: str, allow_private: bool = False
) -> list[str]:
    """Find docs pages under a path using /sitemap.xml (one index level)."""
    found: list[str] = []
    pending = [f"{origin}/sitemap.xml"]
    seen_maps: set[str] = set()

    while pending and len(seen_maps) < 4 and len(found) < MAX_SITEMAP_URLS:
        sitemap_url = pending.pop(0)
        if sitemap_url in seen_maps:
            continue
        seen_maps.add(sitemap_url)
        try:
            _, _ctype, data = fetch_url(sitemap_url, allow_private=allow_private)
            root = ET.fromstring(data.decode("utf-8", errors="replace"))
        except Exception:
            continue
        locs = [
            el.text.strip()
            for el in root.iter()
            if el.tag.endswith("loc") and el.text
        ]
        if root.tag.endswith("sitemapindex"):
            pending.extend(locs[:3])
        else:
            for loc in locs:
                if urlparse(loc).path.startswith(prefix):
                    found.append(loc)
                if len(found) >= MAX_SITEMAP_URLS:
                    break
    return found


def index_urls(
    urls: list[str],
    max_pages: int = MAX_CRAWL_PAGES,
    allow_private: bool = False,
) -> tuple[int, list[str]]:
    """Fetch documentation URLs, crawl their docs scope, and index sections.

    Coverage comes from the seed page, its sitemap and same-scope links.
    Web chunks are smaller than file chunks to keep prompt tokens low.
    """
    state = get_state()
    known = {(c.url or c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []
    queue: list[str] = []
    scopes: list[tuple[str, str, str]] = []  # scheme, netloc, path prefix

    for raw in urls:
        url = raw.strip()
        if not url:
            continue
        if not url.startswith(("http://", "https://")):
            errors.append(f"{url}: only http/https URLs are supported")
            continue
        parsed = urlparse(url)
        segments = [s for s in parsed.path.split("/") if s]
        if parsed.path.endswith("/"):
            prefix = parsed.path
        elif len(segments) >= 2:
            # /3/library/json.html -> /3/ ; /docs/guide/intro -> /docs/
            prefix = f"/{segments[0]}/"
        else:
            prefix = "/"
        scopes.append((parsed.scheme, parsed.netloc, prefix))
        queue.append(url)

    # Sitemaps widen coverage without blindly following every link.
    for scheme, netloc, prefix in scopes:
        for page in discover_sitemap_urls(
            f"{scheme}://{netloc}", prefix, allow_private=allow_private
        ):
            if page not in queue:
                queue.append(page)

    visited: set[str] = set()
    while queue and len(visited) < max_pages:
        url = urldefrag(queue.pop(0))[0]
        if url in visited:
            continue
        visited.add(url)
        if not allow_private and not is_public_url(url):
            errors.append(f"{url}: only public URLs are allowed")
            continue
        if not robots_allowed(url):
            errors.append(f"{url}: blocked by robots.txt")
            continue
        time.sleep(CRAWL_DELAY)  # be polite to the docs server
        try:
            final_url, content_type, data = fetch_url(url, allow_private=allow_private)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue

        suffix = Path(urlparse(final_url).path).suffix.lower()
        is_html = "html" in content_type or (
            not content_type and suffix in ("", ".html", ".htm")
        )

        if is_html:
            charset_match = re.search(r"charset=([\w-]+)", content_type)
            charset = charset_match.group(1) if charset_match else "utf-8"
            parser = DocsHTMLParser()
            parser.feed(data.decode(charset, errors="replace"))
            parser.close()
            label = source_label(final_url, parser.title)

            for section_idx, (heading, body) in enumerate(parser.sections, start=1):
                if len(body.split()) < 5:
                    continue  # skip nav / stub sections
                for chunk in chunk_pages(
                    [(section_idx, f"{heading}\n{body}")],
                    label,
                    size=WEB_CHUNK_WORDS,
                    overlap=WEB_CHUNK_OVERLAP,
                ):
                    chunk.url = final_url
                    chunk.section = heading
                    added += _store_chunk(state, known, chunk)

            if len(visited) < max_pages:
                for href in parser.links:
                    link = urldefrag(urljoin(final_url, href))[0]
                    if link in visited or link in queue:
                        continue
                    parsed_link = urlparse(link)
                    if parsed_link.scheme not in ("http", "https") or parsed_link.query:
                        continue
                    if any(
                        parsed_link.scheme == scheme
                        and parsed_link.netloc == netloc
                        and parsed_link.path.startswith(prefix)
                        for scheme, netloc, prefix in scopes
                    ):
                        queue.append(link)

        elif suffix == ".pdf" or "pdf" in content_type:
            name = urlparse(final_url).path.rsplit("/", 1)[-1] or "document.pdf"
            for page_number, page_text in extract_pages(name, data):
                for chunk in chunk_pages([(page_number, page_text)], name):
                    chunk.url = final_url
                    added += _store_chunk(state, known, chunk)

        elif "text/plain" in content_type or suffix in (".txt", ".md", ".rst", ".text"):
            name = urlparse(final_url).path.rsplit("/", 1)[-1] or final_url
            text = data.decode("utf-8", errors="replace")
            for chunk in chunk_pages([(1, text)], name):
                chunk.url = final_url
                added += _store_chunk(state, known, chunk)

        else:
            errors.append(
                f"{url}: skipped unsupported content type ({content_type or 'unknown'})"
            )

    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
@dataclass
class AppState:
    chunks: list[Chunk] = field(default_factory=list)
    index: BM25Index | None = None
    messages: list[dict] = field(default_factory=list)


def _chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "filename": chunk.filename,
        "page": chunk.page,
        "chunk_id": chunk.chunk_id,
        "url": chunk.url,
        "section": chunk.section,
    }


def _chunk_from_dict(data: dict) -> Chunk:
    return Chunk(
        text=data.get("text", ""),
        filename=data.get("filename", ""),
        page=int(data.get("page", 1)),
        chunk_id=int(data.get("chunk_id", 0)),
        url=data.get("url", ""),
        section=data.get("section", ""),
    )


def _message_to_dict(message: dict) -> dict:
    data = {
        "role": message.get("role", "assistant"),
        "content": message.get("content", ""),
        "ts": message.get("ts", ""),
    }
    if message.get("sources"):
        data["sources"] = [
            {"chunk": _chunk_to_dict(chunk), "score": float(score)}
            for chunk, score in message["sources"]
        ]
    if message.get("sources_expanded"):
        data["sources_expanded"] = True
    if message.get("is_error"):
        data["is_error"] = True
    return data


def _message_from_dict(data: dict) -> dict:
    message = {
        "role": data.get("role", "assistant"),
        "content": data.get("content", ""),
        "ts": data.get("ts", ""),
    }
    sources = data.get("sources") or []
    if sources:
        message["sources"] = [
            (_chunk_from_dict(item["chunk"]), float(item.get("score", 0.0)))
            for item in sources
            if item.get("chunk")
        ]
    if data.get("sources_expanded"):
        message["sources_expanded"] = True
    if data.get("is_error"):
        message["is_error"] = True
    return message


def save_state(state: AppState, theme: str = "Dark", path: Path = STORE_PATH) -> None:
    """Atomically persist chunks + chat history (never credentials)."""
    payload = {
        "version": 1,
        "theme": theme,
        "chunks": [_chunk_to_dict(c) for c in state.chunks],
        "messages": [_message_to_dict(m) for m in state.messages],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_state(path: Path = STORE_PATH) -> tuple[AppState, str] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [_chunk_from_dict(c) for c in payload.get("chunks", [])]
        messages = [_message_from_dict(m) for m in payload.get("messages", [])]
        state = AppState(chunks=chunks, messages=messages)
        if chunks:
            state.index = BM25Index.build(chunks)
        return state, payload.get("theme", "Dark")
    except Exception:
        return None


def get_state() -> AppState:
    if "rag_state" not in st.session_state:
        loaded = load_state()
        if loaded is None:
            st.session_state.rag_state = AppState()
        else:
            loaded_state, theme = loaded
            st.session_state.rag_state = loaded_state
            if "theme" not in st.session_state:
                st.session_state["theme"] = theme
    state = st.session_state.rag_state
    # Repair empty assistant turns persisted by earlier app versions.
    for message in state.messages:
        if message.get("role") == "assistant" and not message.get("content", "").strip():
            message["content"] = FALLBACK_ANSWER
    return state


def persist_state() -> None:
    save_state(get_state(), st.session_state.get("theme", "Dark"))


def add_message(state: AppState, message: dict) -> None:
    state.messages.append(message)
    persist_state()


def add_documents(files) -> tuple[int, list[str]]:
    state = get_state()
    known = {(c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []

    for file in files:
        try:
            pages = extract_pages(file.name, file.getvalue())
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
            continue
        for chunk in chunk_pages(pages, file.name):
            key = (chunk.filename, chunk.page, chunk.text)
            if key not in known:
                state.chunks.append(chunk)
                known.add(key)
                added += 1

    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


def reset_documents() -> None:
    state = get_state()
    state.chunks = []
    state.index = None
    state.messages = []


# ---------------------------------------------------------------------------
# LLM (OpenRouter, OpenAI-compatible)
# ---------------------------------------------------------------------------
def get_api_key(sidebar_value: str | None, env_name: str = "OPENROUTER_API_KEY") -> str | None:
    key = (sidebar_value or "").strip() or os.environ.get(env_name, "").strip()
    return key or None


def stream_answer(
    api_key: str,
    model: str,
    messages: list[dict],
    base_url: str = OPENROUTER_BASE_URL,
):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=MAX_ANSWER_TOKENS,
        stream=True,
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|those|these|that one|this one|the (first|second|third|last) one|above|previous|earlier)\b",
    re.IGNORECASE,
)
SUMMARY_WORDS = ("summarize", "summary", "overview", "tldr")
METADATA_WORDS = ("page", "pages", "file", "files", "chunk", "chunks", "document", "documents")
METADATA_CUES = ("how many", "count", "total", "indexed", "uploaded", "which file")


def heuristic_intent(question: str) -> str:
    """Cheap intent detection with typo tolerance (used to skip an LLM call)."""
    q = question.lower()
    words = re.findall(r"[a-z]+", q)

    def has(word: str) -> bool:
        return word in words or bool(
            difflib.get_close_matches(word, words, n=1, cutoff=0.82)
        )

    if (
        any(has(word) for word in SUMMARY_WORDS)
        or "what is this about" in q
        or "key topics" in q
        or "main topics" in q
    ):
        return "summary"
    if any(word in q for word in METADATA_WORDS) and any(cue in q for cue in METADATA_CUES):
        return "metadata"
    return "qa"


def cheap_query_variants(question: str) -> list[str]:
    """Two BM25 queries for RRF without paying for an LLM rewrite."""
    variants = [question.strip()]
    keywords = " ".join(tokenize(question))
    if keywords and keywords.lower() != question.strip().lower():
        variants.append(keywords)
    return variants


def plan_query(
    question: str, history: list[dict], index: BM25Index
) -> dict | None:
    """Return a rewrite-free plan when the question is already self-contained."""
    if history:
        return None

    intent = heuristic_intent(question)
    if intent != "qa":
        # Summary/metadata branches don't use the search query.
        return {"standalone_query": question, "intent": intent, "query_variants": [question]}

    if len(question.split()) < 5 or FOLLOWUP_RE.search(question):
        return None

    # Many unknown terms usually means a typo: let the LLM normalize them.
    terms = tokenize(question)
    unknown = sum(1 for term in terms if term not in index.idf)
    if terms and unknown / len(terms) > 0.3:
        return None

    return {
        "standalone_query": question,
        "intent": "qa",
        "query_variants": cheap_query_variants(question),
    }


def rewrite_question(
    question: str,
    history: list[dict],
    api_key: str | None,
    model: str,
    base_url: str = OPENROUTER_BASE_URL,
) -> dict:
    """Use the LLM to rewrite the question into a standalone query, detect intent,
    and generate keyword variants. Falls back to raw QA on failure or missing key."""
    if not api_key or not api_key.strip():
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    context_lines = []
    for m in history[-4:]:
        role = m["role"]
        content = (m.get("content") or "")[:REWRITE_HISTORY_CHARS]
        context_lines.append(f"{role.upper()}: {content}")
    conversation = "\n".join(context_lines)

    user = f"CONVERSATION HISTORY:\n{conversation}\n\nNEW QUESTION: {question}"

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
        )
        text = resp.choices[0].message.content or "{}"
        result = json.loads(text)
        return {
            "standalone_query": result.get("standalone_query", question),
            "intent": result.get("intent", "qa"),
            "query_variants": result.get("query_variants", [question]),
        }
    except Exception:
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }


def build_meta_header(chunks: list[Chunk]) -> str:
    """One-line file inventory so the LLM can answer document-level questions."""
    file_pages: dict[str, int] = {}
    for c in chunks:
        file_pages[c.filename] = max(file_pages.get(c.filename, 0), c.page)
    items = list(file_pages.items())
    files = ", ".join(f"{name} ({pages} pages)" for name, pages in items[:10])
    if len(items) > 10:
        files += f", and {len(items) - 10} more sources"
    return f"Indexed sources: {files}.\n\n"


def _clip_context(text: str) -> str:
    if len(text) <= MAX_CONTEXT_CHARS:
        return text
    return text[:MAX_CONTEXT_CHARS].rsplit(" ", 1)[0] + " …"


def build_messages(question: str, retrieved: list[tuple[Chunk, float]], all_chunks: list[Chunk]) -> list[dict]:
    meta = build_meta_header(all_chunks)
    context = "\n\n".join(
        f"[{chunk.filename}, Page {chunk.page}]\n{_clip_context(chunk.text)}"
        for chunk, _score in retrieved
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{meta}CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]


def select_summary_chunks(all_chunks: list[Chunk]) -> list[Chunk]:
    """First 3 chunks of each file + up to 4 evenly spaced from the remainder."""
    file_chunks: dict[str, list[Chunk]] = {}
    for c in all_chunks:
        file_chunks.setdefault(c.filename, []).append(c)

    summary_chunks: list[Chunk] = []
    remaining: list[Chunk] = []
    for filename, chunks in file_chunks.items():
        summary_chunks.extend(chunks[:3])
        remaining.extend(chunks[3:])

    if remaining and len(remaining) > 4:
        indices = np.linspace(0, len(remaining) - 1, 4).astype(int)
        evenly_spaced = [remaining[i] for i in sorted(set(int(i) for i in indices.tolist()))]
    else:
        evenly_spaced = remaining[:4]

    all_selected = summary_chunks + evenly_spaced
    seen = set()
    deduped: list[Chunk] = []
    for c in all_selected:
        key = (c.filename, c.page, c.chunk_id)
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    deduped.sort(key=lambda c: (c.filename, c.page, c.chunk_id))
    return deduped


def rrf_fusion(
    index: BM25Index,
    standalone_query: str,
    query_variants: list[str],
    top_k_per_query: int = BM25_TOP_K,
    rrf_k: int = RRF_K,
    fused_top_k: int = FUSED_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Run BM25 on the standalone query and each variant, fuse with Reciprocal Rank Fusion."""
    queries = [standalone_query] + [v for v in query_variants if v and v != standalone_query]
    chunk_scores: dict[tuple[str, int, int], tuple[Chunk, float]] = {}

    for q in queries:
        results = index.search(q, top_k=top_k_per_query)
        for rank, (chunk, _score) in enumerate(results, start=1):
            key = (chunk.filename, chunk.page, chunk.chunk_id)
            rrf = 1.0 / (rrf_k + rank)
            if key not in chunk_scores:
                chunk_scores[key] = (chunk, rrf)
            else:
                _, existing = chunk_scores[key]
                chunk_scores[key] = (chunk, existing + rrf)

    fused = sorted(chunk_scores.values(), key=lambda x: x[1], reverse=True)
    return fused[:fused_top_k]


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def render_kpi_strip(state) -> None:
    if not state.chunks:
        return
    unique_files = len({c.filename for c in state.chunks})
    file_word = "file" if unique_files == 1 else "files"
    st.markdown(
        f'<div class="kpi-row">'
        f'<span><b>{unique_files}</b> {file_word}</span>'
        f'<span class="kpi-sep">·</span>'
        f'<span><b>{len(state.chunks)}</b> chunks</span>'
        f'<span class="kpi-sep">·</span>'
        f'<span>BM25 · NumPy</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_source_card(chunk: Chunk, score: float) -> None:
    score_html = (
        f'<span class="source-score">{score:.3f}</span>'
        if abs(score - 1.0) > 1e-9
        else ""
    )
    url_html = ""
    if chunk.url:
        section = f"{html.escape(chunk.section)} · " if chunk.section else ""
        url_html = f'<div class="source-url">{section}{html.escape(chunk.url)}</div>'
    st.markdown(
        f'<div class="source-card">'
        f'<div class="source-head">'
        f'<span class="source-name">{html.escape(chunk.filename)}</span>'
        f'<span class="page-badge">Page {chunk.page}</span>'
        f'{score_html}'
        f'</div>'
        f'{url_html}'
        f'<div class="source-text">{html.escape(chunk.text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sources_panel(
    retrieved: list[tuple[Chunk, float]],
    expanded: bool = False,
    key_prefix: str = "misc",
) -> None:
    """Collapsible sources list; the pill toggles it open and closed."""
    # Fingerprint the sources so one message's open/closed state cannot leak
    # into another message that reuses the same render index.
    fingerprint = abs(
        hash(tuple((c.filename, c.page, c.chunk_id) for c, _ in retrieved))
    ) % 10_000_000
    open_key = f"sources_open_{key_prefix}_{fingerprint}"
    is_open = st.session_state.get(open_key, expanded)

    with st.container(key=f"sources_toggle_{key_prefix}"):
        if st.button(
            f"Sources ({len(retrieved)})",
            key=f"sources_toggle_btn_{key_prefix}",
            icon=(
                ":material/keyboard_arrow_up:"
                if is_open
                else ":material/keyboard_arrow_down:"
            ),
        ):
            st.session_state[open_key] = not is_open
            st.rerun()

    if not is_open:
        return

    with st.container(height=360, key=f"sources_scroll_{key_prefix}"):
        for chunk, score in retrieved:
            render_source_card(chunk, score)


COPY_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>'
    '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>'
)
CHECK_SVG = (
    '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#A8C7FA" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<polyline points="20 6 9 17 4 12"></polyline></svg>'
)
SPARKLE_SVG = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none">'
    '<path d="M12 2L14.5 9.5L22 12L14.5 14.5L12 22L9.5 14.5L2 12L9.5 9.5L12 2Z" '
    'fill="#A8C7FA"/></svg>'
)


def render_copy_button(text: str) -> None:
    """Clipboard button whose script runs in the main document.

    st.html(unsafe_allow_javascript=True) executes the handler in the app's
    own page, so the Clipboard API works with a real user gesture and has an
    execCommand fallback for restricted contexts.
    """
    text_js = json.dumps(text).replace("<", "\\u003c")
    check_js = json.dumps(CHECK_SVG).replace("<", "\\u003c")
    uid = f"copy-{uuid.uuid4().hex[:8]}"
    st.html(
        f"""
        <button id="{uid}" class="action-btn" title="Copy answer">{COPY_SVG}</button>
        <script>
          const btn = document.getElementById('{uid}');
          const text = {text_js};
          const check = {check_js};
          btn.addEventListener('click', async () => {{
            let copied = false;
            try {{
              await navigator.clipboard.writeText(text);
              copied = true;
            }} catch (err) {{
              const area = document.createElement('textarea');
              area.value = text;
              area.style.position = 'fixed';
              area.style.opacity = '0';
              document.body.appendChild(area);
              area.select();
              try {{ copied = document.execCommand('copy'); }} catch (e) {{}}
              area.remove();
            }}
            if (copied) {{
              btn.innerHTML = check;
              btn.title = 'Copied';
            }}
          }});
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_message_actions(text: str, key_prefix: str) -> None:
    with st.container(
        key=f"actions_{key_prefix}",
        horizontal=True,
        gap="small",
        vertical_alignment="center",
    ):
        render_copy_button(text)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon=":material/description:", layout="wide")
    state = get_state()
    st.session_state.setdefault("theme", "Dark")
    st.markdown(ANIMATION_CSS, unsafe_allow_html=True)
    if st.session_state["theme"] == "Light":
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)

    # ---- Header ----
    st.markdown(
        f'<div class="app-header">{SPARKLE_SVG}<h1 class="app-title">Document Q&A</h1></div>'
        '<p class="app-subtitle">Ask questions across your PDF, DOCX and TXT files. '
        'Retrieval runs locally with BM25; answers are written by a free OpenRouter model.</p>',
        unsafe_allow_html=True,
    )

    # ---- KPI strip ----
    render_kpi_strip(state)

    with st.sidebar:
        st.header("Documents")
        files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Text-based PDFs only - scanned PDFs need OCR first.",
        )
        if st.button(
            "Index documents",
            type="primary",
            icon=":material/upload_file:",
            disabled=not files,
        ):
            added, errors = add_documents(files)
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} new chunks.")

        st.divider()
        st.subheader("Documentation URL")
        url_input = st.text_area(
            "URLs (one per line)",
            placeholder="https://docs.python.org/3/library/json.html",
            height=80,
            label_visibility="collapsed",
        )
        max_pages = st.selectbox(
            "Max pages per URL",
            [10, 25, 50, 100],
            index=1,
            help="Crawls the docs scope discovered from the seed URL, sitemap and links.",
        )
        if st.button(
            "Index URLs",
            icon=":material/link:",
            disabled=not url_input.strip(),
        ):
            with st.spinner("Fetching documentation ..."):
                added, errors = index_urls(
                    url_input.splitlines(), max_pages=max_pages
                )
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} chunks from URLs.")
        st.caption(
            "Uses the docs sitemap and same-scope links, honours robots.txt, "
            "and indexes compact section chunks."
        )

        if state.chunks:
            file_counts: dict[str, int] = {}
            for c in state.chunks:
                file_counts[c.filename] = file_counts.get(c.filename, 0) + 1
            with st.expander(f"Indexed files ({len(file_counts)})", expanded=False):
                for name, count in sorted(file_counts.items()):
                    st.markdown(
                        f'<div class="doc-item"><span>{html.escape(name)}</span>'
                        f'<span class="doc-count">{count}</span></div>',
                        unsafe_allow_html=True,
                    )

        st.divider()
        if st.button(
            "Clear documents",
            icon=":material/delete_outline:",
            disabled=not state.chunks,
        ):
            reset_documents()
            persist_state()
            st.rerun()

        st.divider()
        st.subheader("Model")
        provider = st.selectbox("Provider", list(PROVIDERS.keys()))
        preset = PROVIDERS[provider]
        base_url = st.text_input(
            "Base URL",
            value=preset["base_url"],
            key=f"base_url_{provider}",
            help="Any OpenAI-compatible endpoint, cloud or local.",
        )
        model = st.text_input(
            "Model",
            value=preset["model"],
            key=f"model_{provider}",
        )
        api_key_input = st.text_input(
            "API key",
            type="password",
            key=f"api_key_{provider}",
            help=f"Optional if {preset['env']} is set in the environment.",
        )
        st.caption(
            "Works with any OpenAI-compatible API: OpenRouter, OpenAI, Groq, "
            "Together, DeepSeek, Mistral, Ollama, LM Studio, or a custom endpoint."
        )

        st.divider()
        is_light = st.session_state["theme"] == "Light"
        if st.button(
            "Dark mode" if is_light else "Light mode",
            icon=":material/dark_mode:" if is_light else ":material/light_mode:",
        ):
            st.session_state["theme"] = "Dark" if is_light else "Light"
            persist_state()
            st.rerun()

    if not state.chunks:
        st.info("Upload and index documents in the sidebar, then ask a question below.")
        return

    assert state.index is not None

    # Reserve the empty-state slot now, but fill it only after we know this
    # run has no submitted question (typed, retried, or suggested).
    empty_placeholder = st.empty()
    pending_question = st.session_state.pop("pending_question", None)

    # ---- Render chat history strictly once ----
    for idx, message in enumerate(state.messages):
        role = message["role"]
        raw_content = message["content"]
        content = format_citations(raw_content) if role == "assistant" else raw_content
        ts = message.get("ts", "")
        sources = message.get("sources")
        sources_expanded = message.get("sources_expanded", False)

        with st.chat_message(role):
            if role == "user":
                st.markdown(
                    f'<div class="user-bubble">{html.escape(raw_content)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(content, unsafe_allow_html=True)

            if sources:
                render_sources_panel(
                    sources,
                    expanded=sources_expanded,
                    key_prefix=f"hist_{idx}",
                )
            # Actions only on the most recent, non-empty assistant answer
            if (
                role == "assistant"
                and idx == len(state.messages) - 1
                and raw_content.strip()
                and not message.get("is_error")
            ):
                render_message_actions(raw_content, f"hist_{idx}")

            # Timestamp belongs to its own message, at the bottom.
            if ts:
                ts_class = "ts-caption user-ts" if role == "user" else "ts-caption"
                st.markdown(
                    f'<div class="{ts_class}">{ts}</div>',
                    unsafe_allow_html=True,
                )

    # ---- New query ----
    question = st.chat_input("Ask anything about your documents...")
    if not question:
        question = pending_question

    if not question:
        if not state.messages:
            with empty_placeholder.container():
                st.markdown(
                    '<div class="empty-state">What would you like to know?</div>',
                    unsafe_allow_html=True,
                )
                suggestions = (
                    "Summarize the documents",
                    "What are the key topics?",
                    "How many pages are indexed?",
                )
                for suggestion in suggestions:
                    if st.button(suggestion, key=f"suggest_{suggestion}"):
                        st.session_state["pending_question"] = suggestion
                        st.rerun()
        return

    # Append user message and render it once
    add_message(state, 
        {"role": "user", "content": question, "ts": datetime.now().strftime("%H:%M")}
    )
    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-bubble">{html.escape(question)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="ts-caption user-ts">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )

    api_key = get_api_key(api_key_input, preset["env"])
    # Local providers (Ollama, LM Studio) accept any non-empty key.
    effective_key = api_key or ("local" if preset["local"] else None)
    has_key = effective_key is not None

    # ---- Assistant turn ----
    with st.chat_message("assistant"):
        activity_placeholder = st.empty()
        answer_placeholder = st.empty()

        def set_activity(text: str, detail: str = "") -> None:
            detail_html = (
                f'<span class="activity-detail">{html.escape(detail)}</span>'
                if detail
                else ""
            )
            activity_placeholder.markdown(
                f'<div class="activity">'
                f'<span class="activity-dot"></span>'
                f'<span class="activity-text">{html.escape(text)}</span>'
                f'{detail_html}</div>',
                unsafe_allow_html=True,
            )

        full_answer = ""
        error = None
        retrieved: list[tuple[Chunk, float]] = []
        results_for_llm: list[tuple[Chunk, float]] = []
        results_ui: list[tuple[Chunk, float]] = []
        standalone_query = question
        intent = "qa"
        query_variants = [question]
        latency_ms = 0.0

        try:
            # ---- Step 1: query rewrite (skipped when already self-contained) ----
            planned = plan_query(question, state.messages[:-1], state.index)
            if planned is not None:
                rewrite = planned
                set_activity("Query ready", f"intent: {rewrite['intent']} · no rewrite needed")
            else:
                set_activity("Rewriting query", "resolving pronouns & typos")
                rewrite = rewrite_question(
                    question, state.messages[:-1], effective_key, model, base_url
                )
            standalone_query = rewrite["standalone_query"]
            intent = rewrite["intent"]
            query_variants = rewrite["query_variants"]

            # ---- Step 2: retrieve / route by intent ----
            set_activity("Searching chunks", f"intent: {intent}")
            t0 = time.time()
            messages: list[dict] | None = None

            if intent == "metadata":
                file_info: dict[str, dict] = {}
                for c in state.chunks:
                    if c.filename not in file_info:
                        file_info[c.filename] = {"max_page": c.page, "chunks": 0}
                    file_info[c.filename]["max_page"] = max(file_info[c.filename]["max_page"], c.page)
                    file_info[c.filename]["chunks"] += 1
                inventory_lines = [
                    f"- {name}: {info['chunks']} chunks, up to Page {info['max_page']}"
                    for name, info in file_info.items()
                ]
                results_ui = [
                    (Chunk(text=f"{info['chunks']} chunks · up to Page {info['max_page']}", filename=name, page=info["max_page"], chunk_id=0), 1.0)
                    for name, info in sorted(file_info.items())
                ]
                latency_ms = (time.time() - t0) * 1000
                context_text = "Uploaded files inventory:\n" + "\n".join(inventory_lines) + "\n\n"
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{context_text}QUESTION: Answer about the uploaded document inventory using only the facts above. Cite [Filename, Page 1] when referencing specific files."},
                ]
                results_for_llm = results_ui
                retrieved = results_ui
                set_activity("Reading file inventory", f"{len(file_info)} file(s) · {len(state.chunks)} chunks · {latency_ms:.0f} ms")

            elif intent == "summary":
                summary_chunks = select_summary_chunks(state.chunks)
                retrieved = [(c, 1.0) for c in summary_chunks]
                latency_ms = (time.time() - t0) * 1000
                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Selecting overview chunks", f"{len(summary_chunks)} chunks · {latency_ms:.0f} ms")

            else:
                # Always retrieve so sources can be shown even without an API key.
                fused = rrf_fusion(
                    state.index,
                    standalone_query,
                    query_variants,
                )
                retrieved = fused
                latency_ms = (time.time() - t0) * 1000

                if not has_key:
                    error = MISSING_KEY_ERROR

                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Fusing results with RRF", f"{len(retrieved)} chunk{'' if len(retrieved) == 1 else 's'} · {latency_ms:.0f} ms")

            if not error:
                # ---- Step 3: order context ----
                set_activity("Ordering context", "by document, page and chunk")
                # ---- Step 4: generate ----
                set_activity("Writing answer", model)

            if not retrieved:
                st.markdown(FALLBACK_ANSWER)
                answer = FALLBACK_ANSWER
            elif not has_key:
                error = MISSING_KEY_ERROR
            else:
                first_token = True
                llm_messages = messages or build_messages(
                    question, results_for_llm, state.chunks
                )
                for token in stream_answer(effective_key, model, llm_messages, base_url):
                    if first_token:
                        # The streaming text is the indicator now.
                        activity_placeholder.empty()
                        first_token = False
                    full_answer += token
                    answer_placeholder.markdown(
                        format_citations(full_answer)
                        + '<span class="stream-caret"></span>',
                        unsafe_allow_html=True,
                    )
                answer = normalize_answer(full_answer)
                # Final render without the streaming caret.
                answer_placeholder.markdown(
                    format_citations(answer),
                    unsafe_allow_html=True,
                )
                if not answer.strip():
                    error = "The model returned an empty answer. Try again or switch models."

            activity_placeholder.empty()

        except Exception as exc:
            error = str(exc)
            activity_placeholder.empty()

        # ---- Error handling ----
        if error:
            if error == MISSING_KEY_ERROR:
                st.warning(error)
                note = f"_{error} Retrieved sources are shown below._"
            else:
                st.warning(f"OpenRouter request failed: {error}")
                note = f"_The API request failed ({error}). Retrieved sources are shown below._"
            if results_ui:
                render_sources_panel(results_ui, expanded=True, key_prefix="error")
            add_message(state, 
                {
                    "role": "assistant",
                    "content": note,
                    "sources": results_ui,
                    "sources_expanded": True,
                    "is_error": True,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
                unsafe_allow_html=True,
            )
            return

        # ---- Sources panel ----
        sources_expanded = False
        if results_ui:
            # Auto-expand sources when the LLM couldn't find an answer,
            # so users can see what WAS retrieved even if the model refused.
            sources_expanded = answer.strip() == FALLBACK_ANSWER
            render_sources_panel(
                results_ui,
                expanded=sources_expanded,
                key_prefix="live",
            )

        # When LLM refused to answer but chunks were retrieved, show a note
        # with the retrieved chunk count so users know what was found.
        if results_ui and answer.strip() == FALLBACK_ANSWER:
            st.info(
                f"Retrieved {len(results_ui)} relevant chunk(s) from your documents, "
                "but the model couldn't synthesize an answer from them. "
                "Expand Sources below to see the retrieved passages."
            )

        # ---- Persist assistant message (raw text; citations formatted on render) ----
        add_message(state, 
            {
                "role": "assistant",
                "content": answer,
                "sources": results_ui,
                "sources_expanded": sources_expanded,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        render_message_actions(answer, "live")
        st.markdown(
            f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
