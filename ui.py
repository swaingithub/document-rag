"""Streamlit styling and reusable UI pieces."""

from __future__ import annotations

import html
import json
import uuid

import streamlit as st

from retrieval import Chunk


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

/* Keyboard-only focus ring + reduced motion */
*:focus-visible {
  outline: 2px solid #A8C7FA !important;
  outline-offset: 2px !important;
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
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
