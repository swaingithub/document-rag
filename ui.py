"""Streamlit styling and reusable UI pieces."""

from __future__ import annotations

import html
import json
import re
import uuid
from functools import wraps

import streamlit as st

from retrieval import Chunk


# Every colour in the app comes from these tokens; a theme is only a token set.
_TOKENS = {
    "Dark": """
  color-scheme: dark;
  --bg: #0F1115; --surface: #171A21; --raised: #1F232C;
  --line: #2A2F3A; --line-strong: #434B5A;
  --text: #E8EAF0; --muted: #A3ABBA; --faint: #8790A1;
  --accent: #8AB0FF; --accent-soft: #1A2640; --accent-line: #2F4677;
  --primary: #2F66E0; --primary-hover: #3F75EC;
  --danger: #FF9C94; --danger-soft: #331C1E; --danger-line: #6B3438;
  --warn: #F2C46D; --warn-soft: #2C2415; --warn-line: #5C4A22;
  --ok: #6FCF97; --code: #12151B;
""",
    "Light": """
  color-scheme: light;
  --bg: #F6F7F9; --surface: #FFFFFF; --raised: #EEF1F5;
  --line: #DFE3EA; --line-strong: #B9C1CE;
  --text: #171B23; --muted: #525C6D; --faint: #657084;
  --accent: #1D57CF; --accent-soft: #E9F0FE; --accent-line: #BFD2FA;
  --primary: #1D57CF; --primary-hover: #1747AB;
  --danger: #B3261E; --danger-soft: #FDECEA; --danger-line: #F2B8B5;
  --warn: #7A5200; --warn-soft: #FFF6E0; --warn-line: #EFD592;
  --ok: #1B7F4B; --code: #F3F5F8;
""",
}

_CSS = """
/* ---------- Page ---------- */
.stApp, [data-testid="stBottom"], [data-testid="stBottom"] > div {
  background: var(--bg) !important;
  color: var(--text);
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], footer { display: none !important; }
[data-testid="stMainBlockContainer"] {
  max-width: 820px;
  padding: 2.5rem 1.5rem 2rem;
}
[data-testid="stBottomBlockContainer"] {
  max-width: 820px;
  padding: 0.75rem 1.5rem 1.5rem;
}
.stApp :is(h1, h2, h3, h4, p, li, label, summary, td, th) { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  opacity: 1 !important;
  font-size: 0.8rem;
  line-height: 1.5;
}
.stApp a { color: var(--accent); }
:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

/* ---------- Top bar ---------- */
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 16px;
  margin-bottom: 1.5rem;
  padding-bottom: 14px;
  border-bottom: 1px solid var(--line);
}
.brand { display: flex; align-items: center; gap: 10px; }
.brand-mark {
  width: 28px; height: 28px; flex: none;
  border-radius: 8px;
  background: var(--primary);
  display: grid; place-items: center;
}
.brand-mark::before {
  content: "";
  width: 12px; height: 14px;
  border-radius: 2px;
  background: linear-gradient(#fff 0 0) 0 3px/8px 1.6px no-repeat,
              linear-gradient(#fff 0 0) 0 7px/12px 1.6px no-repeat,
              linear-gradient(#fff 0 0) 0 11px/10px 1.6px no-repeat;
}
.brand-name { font-size: 1.05rem; font-weight: 650; letter-spacing: -0.01em; color: var(--text); }
.chips { display: flex; flex-wrap: wrap; gap: 6px; min-width: 0; }
.chip {
  display: inline-flex; align-items: center; gap: 6px;
  max-width: 100%;
  padding: 3px 10px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface);
  color: var(--muted);
  font-size: 0.76rem;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.chip.warn { color: var(--warn); background: var(--warn-soft); border-color: var(--warn-line); }

/* ---------- Welcome and sign-in ---------- */
.welcome { margin: 7vh 0 1.1rem; }
.welcome h2 {
  margin: 0 0 6px; padding: 0;
  font-size: 1.6rem; font-weight: 650; letter-spacing: -0.02em; line-height: 1.25;
  text-wrap: balance;
}
.welcome p { margin: 0; color: var(--muted); font-size: 0.95rem; line-height: 1.55; max-width: 60ch; }
.st-key-gate { max-width: 440px; margin: 6vh auto 0; }
.st-key-gate .welcome { margin-top: 1.5rem; }
[data-testid="stForm"] {
  background: var(--surface);
  border: 1px solid var(--line) !important;
  border-radius: 14px;
  padding: 1.1rem;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] h2 {
  padding: 0 0 0.35rem;
  font-size: 0.92rem; font-weight: 650; letter-spacing: -0.005em;
}
[data-testid="stSidebar"] hr { margin: 0.5rem 0; }
.stApp hr { border-color: var(--line); }

/* ---------- Buttons ---------- */
.stApp button[data-testid^="stBaseButton-secondary"],
[role="dialog"] button[data-testid^="stBaseButton-secondary"] {
  background: var(--surface);
  border: 1px solid var(--line-strong);
  color: var(--text);
}
button[data-testid^="stBaseButton-"] { border-radius: 10px; font-weight: 550; }
button[data-testid^="stBaseButton-secondary"]:hover:not(:disabled) {
  background: var(--raised) !important;
  border-color: var(--accent) !important;
  color: var(--text) !important;
}
button[data-testid^="stBaseButton-primary"] {
  background: var(--primary) !important;
  border: 1px solid var(--primary) !important;
}
button[data-testid^="stBaseButton-primary"], button[data-testid^="stBaseButton-primary"] * { color: #FFF !important; }
button[data-testid^="stBaseButton-primary"]:hover:not(:disabled) {
  background: var(--primary-hover) !important;
  border-color: var(--primary-hover) !important;
}
button[data-testid^="stBaseButton-"]:disabled { opacity: 0.5; cursor: not-allowed; }
button[data-testid^="stBaseButton-header"], button[data-testid="stBaseButton-elementToolbar"],
[data-testid="stExpandSidebarButton"] { color: var(--muted) !important; background: transparent !important; }
button[data-testid^="stBaseButton-header"] *, button[data-testid="stBaseButton-elementToolbar"] *,
[data-testid="stExpandSidebarButton"] * { color: var(--muted) !important; }
[data-testid="stSidebarCollapseButton"] { visibility: visible !important; }
.st-key-confirm_danger button {
  background: var(--danger-soft) !important;
  border-color: var(--danger-line) !important;
}
.st-key-confirm_danger button, [role="dialog"] .st-key-confirm_danger button :is(p, span) { color: var(--danger) !important; }

/* Suggested questions */
.st-key-suggestions [data-testid="stButton"], .st-key-suggestions .stButton { width: 100%; }
.st-key-suggestions button {
  min-height: 48px;
  padding: 10px 14px;
}

/* ---------- Inputs ---------- */
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
[data-testid="stSelectbox"] [role="group"] {
  background: var(--bg) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within {
  border-color: var(--accent) !important;
  box-shadow: 0 0 0 1px var(--accent) !important;
}
[data-testid="stTextInputRootElement"] :is(input, button), [data-testid="stTextAreaRootElement"] textarea,
[data-testid="stSelectbox"] :is(input, button) {
  background: transparent !important;
  color: var(--text) !important;
  outline: none !important;
}
.stApp :is(input, textarea)::placeholder { color: var(--faint) !important; opacity: 1; }
[role="listbox"] { background: var(--surface) !important; border-color: var(--line) !important; }
[role="option"] { color: var(--text) !important; background: transparent !important; }
[role="option"] * { color: inherit !important; }
[role="option"]:is(:hover, [data-focused], [aria-selected="true"]) { background: var(--raised) !important; }
[data-testid="stTooltipIcon"] button, [data-testid="stTooltipIcon"] svg { color: var(--faint) !important; stroke: currentColor !important; }
[role="dialog"] button[aria-label="Close"], [data-testid="stToast"] button { color: var(--muted) !important; }
[role="tooltip"], [data-testid="stTooltipContent"] {
  background: var(--raised) !important;
  color: var(--text) !important;
}
[role="tooltip"] * { color: var(--text) !important; }
[data-testid="stFileUploaderDropzone"] {
  background: var(--bg) !important;
  border: 1px dashed var(--line-strong) !important;
  border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent) !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] button * { color: var(--text); }
[data-testid="stFileChip"] { background: var(--raised) !important; border-color: var(--line) !important; }
[data-testid="stFileChip"] * { color: var(--text) !important; background: transparent !important; }

/* ---------- Tabs, expanders, notices ---------- */
[data-testid="stTabs"] [role="tab"], [data-testid="stTabs"] [role="tab"] p { color: var(--muted); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--accent); font-weight: 600; }
[data-testid="stExpander"] details {
  background: transparent;
  border: 1px solid var(--line) !important;
  border-radius: 10px;
}
[data-testid="stExpander"] summary { background: transparent !important; color: var(--text); }
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] summary:hover * { color: var(--accent) !important; }
[data-testid="stAlertContainer"] {
  background: var(--accent-soft) !important;
  border: 1px solid var(--accent-line);
  border-radius: 12px;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background: var(--warn-soft) !important; border-color: var(--warn-line);
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: var(--danger-soft) !important; border-color: var(--danger-line);
}
[data-testid="stAlertContainer"] * { color: var(--text) !important; }
[data-testid="stToast"], [role="dialog"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  color: var(--text) !important;
}
[data-testid="stToast"] *, [role="dialog"] :is(h1, h2, h3, p) { color: var(--text) !important; }
[data-testid="stCode"] pre { background: var(--code) !important; border: 1px solid var(--line); border-radius: 10px; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] code * { color: var(--text) !important; }

/* ---------- Conversation ---------- */
[data-testid="stChatMessage"] { background: transparent !important; padding: 0.4rem 0 !important; }
[data-testid^="stChatMessageAvatar"] { display: none !important; }
[data-testid="stChatMessageContent"] { min-width: 0; }
.user-bubble {
  width: fit-content;
  max-width: min(85%, 60ch);
  margin-left: auto;
  padding: 10px 15px;
  background: var(--accent-soft);
  border: 1px solid var(--accent-line);
  border-radius: 16px 16px 4px 16px;
  color: var(--text);
  line-height: 1.5;
  overflow-wrap: anywhere;
  white-space: pre-wrap;
}
.ts-caption { font-size: 0.7rem; color: var(--faint); font-variant-numeric: tabular-nums; }
.ts-caption.user-ts { text-align: right; }
[data-testid="stChatMessage"] .stMarkdown :is(p, li) { line-height: 1.65; overflow-wrap: anywhere; }
[data-testid="stChatMessage"] .stMarkdown h1 { font-size: 1.25rem; }
[data-testid="stChatMessage"] .stMarkdown h2 { font-size: 1.12rem; }
[data-testid="stChatMessage"] .stMarkdown h3 { font-size: 1rem; }
[data-testid="stChatMessage"] .stMarkdown :is(h1, h2, h3) { font-weight: 650; padding: 0.6rem 0 0.2rem; }
[data-testid="stChatMessage"] .stMarkdown table { display: block; max-width: 100%; overflow-x: auto; font-size: 0.88rem; }
[data-testid="stChatMessage"] .stMarkdown :is(th, td) { padding: 6px 10px; border: 1px solid var(--line); }
.stApp .stMarkdown code { background: var(--raised); color: var(--text); border-radius: 5px; padding: 1px 5px; }
.stApp .stMarkdown pre { background: var(--code) !important; border: 1px solid var(--line); border-radius: 10px; overflow-x: auto; }
.stApp .stMarkdown pre code { background: transparent; padding: 0; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 4px 0; }
.cite-pill {
  display: inline;
  padding: 1px 6px;
  border-radius: 6px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 0.78em;
  box-decoration-break: clone;
  -webkit-box-decoration-break: clone;
  overflow-wrap: anywhere;
}
.activity { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 0.88rem; color: var(--muted); }
.activity-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: var(--accent);
  animation: pulse 1.2s ease-in-out infinite;
}
.activity-detail { color: var(--faint); font-size: 0.78rem; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
@keyframes pulse { 50% { opacity: 0.35; } }
.stream-caret {
  display: inline-block; width: 2px; height: 1.05em; margin-left: 2px;
  background: var(--accent); vertical-align: -2px;
  animation: pulse 1s step-end infinite;
}

/* Sources */
[data-testid="stChatMessage"] [data-testid="stExpanderDetails"] { max-height: 420px; overflow-y: auto; }
.source-card { padding: 10px 0; border-bottom: 1px solid var(--line); }
.source-card.last { border-bottom: 0; }
.source-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; font-size: 0.85rem; color: var(--text); }
.source-name { font-weight: 600; overflow-wrap: anywhere; min-width: 0; }
.page-badge { color: var(--accent); font-size: 0.76rem; white-space: nowrap; }
.source-score { margin-left: auto; color: var(--faint); font-size: 0.72rem; font-variant-numeric: tabular-nums; }
.source-url { margin-top: 2px; font-size: 0.74rem; color: var(--faint); overflow-wrap: anywhere; }
.source-text { margin-top: 4px; font-size: 0.82rem; line-height: 1.55; color: var(--muted); white-space: pre-wrap; overflow-wrap: anywhere; }

/* Copy button: icons are drawn in CSS because st.html strips inline SVG. */
.copy-btn {
  display: inline-flex; align-items: center; gap: 6px;
  min-height: 34px; padding: 4px 12px;
  background: transparent;
  border: 1px solid var(--line-strong); border-radius: 10px;
  color: var(--muted); font: inherit; font-size: 0.82rem;
  cursor: pointer;
}
.copy-btn.wide { width: 100%; justify-content: center; min-height: 44px; font-size: .95rem; color: var(--text); }
[data-testid="stCode"] code { overflow-wrap: anywhere; }
/* Streamlit's own copy icon is a trap: it is hidden until hovered, and does
   nothing when the browser blocks the clipboard. The app has its own buttons. */
[data-testid="stCode"] > div:has([data-testid="stElementToolbarButton"]) { display: none !important; }
.copy-btn:hover { color: var(--text); border-color: var(--accent); background: var(--raised); }
.copy-btn::before {
  content: ""; width: 14px; height: 14px; background: currentColor;
  -webkit-mask: var(--icon) center/contain no-repeat; mask: var(--icon) center/contain no-repeat;
  --icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2'%3E%3Crect x='9' y='9' width='12' height='12' rx='2'/%3E%3Cpath d='M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1'/%3E%3C/svg%3E");
}
.copy-btn.done { color: var(--ok); }
.copy-btn.done::before {
  --icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2.5'%3E%3Cpath d='M20 6 9 17l-5-5'/%3E%3C/svg%3E");
}

/* Question box */
[data-testid="stChatInput"] {
  background: var(--surface) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 16px !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent); }
[data-testid="stChatInput"] div { background: transparent !important; border-color: transparent !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; outline: none !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--primary) !important; color: #FFF !important; border-radius: 10px !important; }
[data-testid="stChatInputSubmitButton"]:disabled { opacity: 0.45; }

/* Chat and file rows: a name, then an icon-only delete button */
:is(.st-key-chat_rows, .st-key-file_rows) [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; }
.st-key-chat_rows, .st-key-file_rows { gap: 2px; }
:is(.st-key-chat_rows, .st-key-file_rows) button {
  min-height: 36px;
  background: transparent !important;
  border-color: transparent !important;
  color: var(--muted) !important;
}
:is(.st-key-chat_rows, .st-key-file_rows) button:hover { background: var(--raised) !important; }
[class*="st-key-open_chat_"] { min-width: 0; }
[class*="st-key-open_chat_"] button { justify-content: flex-start; padding: 6px 10px; }
[class*="st-key-open_chat_"] button > * { min-width: 0; justify-content: flex-start; }
[class*="st-key-open_chat_"] button p {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-size: 0.86rem; font-weight: 450;
}
[class*="st-key-row_open_"] [class*="st-key-open_chat_"] button { background: var(--accent-soft) !important; }
[class*="st-key-row_open_"] [class*="st-key-open_chat_"] button p { color: var(--accent); font-weight: 600; }
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button { width: 36px; padding: 0; }
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"]) button:hover * { color: var(--danger) !important; }
[class*="st-key-update_file_"] button:hover * { color: var(--accent) !important; }
/* The label stays available to screen readers. */
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button [data-testid="stMarkdownContainer"] {
  position: absolute; width: 1px; height: 1px;
  overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}

/* File filter */
[data-testid="stMultiSelect"] [role="group"]:not([aria-label="Selected values"]) {
  background: var(--surface) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 10px !important;
}
[data-testid="stMultiSelect"] [role="group"]:not([aria-label="Selected values"]):focus-within {
  border-color: var(--accent) !important;
}
[data-testid="stMultiSelect"] input {
  color: var(--text) !important; background: transparent !important;
  outline: none !important; border: 0 !important; box-shadow: none !important;
}
[data-testid="stMultiSelect"] svg { color: var(--muted) !important; }
[data-testid="stMultiSelect"] [data-tag] { background: var(--primary) !important; }
[data-testid="stMultiSelect"] [data-tag], [data-testid="stMultiSelect"] [data-tag] * { color: #FFF !important; }

/* File list */
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] :is(div, input, button) {
  background: var(--bg) !important; color: var(--text) !important; border-color: var(--line-strong);
}
[data-testid="stNumberInputContainer"] button:hover { background: var(--raised) !important; }
.doc-item a, .source-url a { color: var(--accent); text-decoration: none; }
.doc-item a:hover, .source-url a:hover { text-decoration: underline; }
.space-name { font-size: 1.05rem; font-weight: 650; color: var(--text); overflow-wrap: anywhere; }
.online { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: .84rem; }
.online span { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); flex: none; }
.event {
  display: flex; justify-content: space-between; gap: 16px; padding: 8px 0;
  border-bottom: 1px solid var(--line); color: var(--text); font-size: .9rem;
}
.event span { overflow-wrap: anywhere; min-width: 0; }
.event time { color: var(--faint); white-space: nowrap; font-size: .8rem; }
.doc-item {
  display: flex; justify-content: space-between; gap: 10px;
  padding: 6px 0;
  font-size: 0.82rem; color: var(--text);
}
.doc-item span:first-child { overflow-wrap: anywhere; min-width: 0; }
.doc-count { flex: none; color: var(--faint); font-variant-numeric: tabular-nums; }

/* ---------- Phones and touch ---------- */
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 3.5rem 1rem 1rem; }
  [data-testid="stBottomBlockContainer"] { padding: 0.5rem 1rem 1rem; }
  .welcome { margin-top: 1.75rem; }
  .welcome h2 { font-size: 1.35rem; }
  .user-bubble { max-width: 92%; }
  .st-key-gate { margin-top: 0; }
  /* 16px stops iPhones zooming the page when a field is tapped. */
  .stApp :is(input, textarea) { font-size: 16px !important; }
}
@media (pointer: coarse), (max-width: 640px) {
  .stApp button[data-testid^="stBaseButton-secondary"], button[data-testid^="stBaseButton-primary"],
  [role="dialog"] button[data-testid^="stBaseButton-secondary"], .copy-btn,
  [data-testid="stExpander"] summary { min-height: 44px; }
  :is(.st-key-chat_rows, .st-key-file_rows) button { min-height: 44px; }
  :is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button { width: 44px; }
  [data-testid="stChatInputSubmitButton"] { min-width: 44px; min-height: 44px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""


def apply_theme(theme: str = "Dark") -> None:
    tokens = _TOKENS.get(theme, _TOKENS["Dark"])
    st.html(f"<style>:root {{{tokens}}}\n{_CSS}</style>")


def _brand_html() -> str:
    return (
        '<div class="brand"><span class="brand-mark" aria-hidden="true"></span>'
        '<span class="brand-name">DocuAsk</span></div>'
    )


def render_brand() -> None:
    st.markdown(_brand_html(), unsafe_allow_html=True)


def render_top_bar(state, provider: str, model: str, ready: bool, ai_off: bool = False) -> None:
    files = len({c.filename for c in state.chunks})
    chips = f'<span class="chip">{files} file{"" if files == 1 else "s"}</span>' if files else ""
    if ai_off:
        chips += '<span class="chip">AI off</span>'
    elif ready:
        chips += f'<span class="chip">{html.escape(provider)} · {html.escape(model)}</span>'
    else:
        chips += '<span class="chip warn">API key needed</span>'
    st.markdown(
        f'<div class="topbar">{_brand_html()}<div class="chips">{chips}</div></div>',
        unsafe_allow_html=True,
    )


def render_welcome(title: str, text: str) -> None:
    st.markdown(
        f'<div class="welcome"><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


DRIVE = ("https://drive.google.com/", "https://docs.google.com/")


def _source_card(chunk: Chunk, score: float, is_last: bool) -> str:
    score_html = (
        f'<span class="source-score" title="Relevance score">{score:.3f}</span>'
        if abs(score - 1.0) > 1e-9
        else ""
    )
    url_html = ""
    if chunk.url:
        section = f"{html.escape(chunk.section)} · " if chunk.section else ""
        address = html.escape(chunk.url)
        # Only web addresses: a document must not be able to plant a script here.
        link = (f'<a href="{address}" target="_blank" rel="noopener noreferrer">Open original</a>'
                if chunk.url.startswith(("https://", "http://")) else address)
        shown = "" if chunk.url.startswith(DRIVE) else f" · {address}"
        url_html = f'<div class="source-url">{section}{link}{shown}</div>'
    return (
        f'<div class="source-card{" last" if is_last else ""}">'
        f'<div class="source-head">'
        f'<span class="source-name">{html.escape(chunk.filename)}</span>'
        f'<span class="page-badge">Page {chunk.page}</span>{score_html}</div>'
        f'{url_html}<div class="source-text">{html.escape(chunk.text)}</div></div>'
    )


def render_sources_panel(retrieved: list[tuple[Chunk, float]], expanded: bool = False) -> None:
    """Sources list. The browser opens and closes it, so it always responds."""
    with st.expander(f"Sources ({len(retrieved)})", expanded=expanded):
        # st.html, not Markdown: document text must never be read as Markdown.
        st.html("".join(
            _source_card(chunk, score, i == len(retrieved) - 1)
            for i, (chunk, score) in enumerate(retrieved)
        ))


def render_copy_button(text: str, label: str = "Copy", wide: bool = False) -> None:
    """Clipboard button whose script runs in the main document.

    st.html(unsafe_allow_javascript=True) executes the handler in the app's
    own page, so the Clipboard API works with a real user gesture and has an
    execCommand fallback for restricted contexts (such as plain http).
    """
    text_js = json.dumps(text).replace("<", "\\u003c")
    label_js = json.dumps(label)
    uid = f"copy-{uuid.uuid4().hex[:8]}"
    st.html(
        f"""
        <button id="{uid}" class="copy-btn{" wide" if wide else ""}" type="button">{html.escape(label)}</button>
        <script>
        (() => {{
          const btn = document.getElementById('{uid}');
          const text = {text_js};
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
              // Next to the button: a dialog takes the focus back from outside it.
              btn.parentElement.appendChild(area);
              area.select();
              try {{ copied = document.execCommand('copy'); }} catch (e) {{}}
              area.remove();
            }}
            btn.textContent = copied ? 'Copied' : 'Copy failed';
            btn.classList.toggle('done', copied);
            setTimeout(() => {{ btn.textContent = {label_js}; btn.classList.remove('done'); }}, 2000);
          }});
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def show_copyable(text: str, what: str) -> None:
    """A link or token in full, with a button to copy it that is always visible.

    The copy icon of ``st.code`` only appears under a mouse, so never on a
    phone, and fails without a word when the browser blocks the clipboard.
    """
    st.code(text, language=None, wrap_lines=True)
    render_copy_button(text, f"Copy {what}", wide=True)


def notify(message: str, *, error: bool = False, place: str = "sidebar") -> None:
    """Queue feedback that survives st.rerun()."""
    st.session_state.setdefault("_notices", []).append((message, error, place))


def show_notices(place: str) -> None:
    remaining = []
    for message, error, target in st.session_state.get("_notices", []):
        if not error:
            st.toast(message, icon=":material/check_circle:")
        elif target == place:
            st.error(message)
        else:
            remaining.append((message, error, target))
    st.session_state["_notices"] = remaining


def plain(text: str) -> str:
    """Escape Markdown, for user text in button labels and notices."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~:$])", r"\\\1", text)


def format_token(token: str) -> str:
    return "-".join(token[i : i + 5] for i in range(0, len(token), 5))


def dialog(title: str, **options):
    """``st.dialog`` for this app: live updates wait while one is open.

    A redraw of the page would close it, even in the middle of typing.
    Closing it draws the page again, with everything that changed meanwhile.
    """
    def wrap(body):
        @st.dialog(title, on_dismiss="rerun", **options)
        @wraps(body)
        def shown(*args, **kwargs):
            st.session_state["_dialog_open"] = True
            body(*args, **kwargs)
        return shown
    return wrap


def confirm(message: str, action: str, on_confirm) -> None:
    """Body of a confirmation dialog."""
    st.write(message)
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch", key="confirm_cancel"):
        st.rerun()
    with confirm.container(key="confirm_danger"):
        if st.button(action, width="stretch", key="confirm_action"):
            on_confirm()
