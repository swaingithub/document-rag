"""Streamlit styling and reusable UI pieces."""

from __future__ import annotations

import html
import json
import re
import uuid
from functools import lru_cache, wraps

import streamlit as st

from language import ASKING, words
from retrieval import Chunk, answering
from text_utils import clean_url, short_url


# The look: a printed page and a highlighter. Everything is ink on paper, and
# yellow is only ever used to mark where an answer comes from.
# Every colour in the app comes from these tokens; a theme is only a token set.
_TOKENS = {
    "Light": """
  color-scheme: light;
  --bg: #FFFFFF; --surface: #F4F5F4; --raised: #E8EAE8;
  --line: #DFE1DF; --line-strong: #A9AEA9;
  --text: #151715; --muted: #505650; --faint: #636963;
  --accent: #151715; --accent-soft: #E3E6E3; --accent-line: #A9AEA9;
  --primary: #151715; --primary-hover: #3A3F3A; --on-primary: #FFFFFF;
  --mark: #FFE85A; --on-mark: #151715;
  --danger: #A8201A; --danger-soft: #FCECEA; --danger-line: #E9B5B1;
  --warn: #6E4A00; --warn-soft: #FFF5DA; --warn-line: #E5CB86;
  --ok: #1B7F4B; --code: #F4F5F4; --check: #151715;
""",
    "Dark": """
  color-scheme: dark;
  --bg: #171917; --surface: #1F221F; --raised: #2D312D;
  --line: #333833; --line-strong: #5C635C;
  --text: #ECEEEC; --muted: #B0B6B0; --faint: #969D96;
  --accent: #ECEEEC; --accent-soft: #333833; --accent-line: #5C635C;
  --primary: #ECEEEC; --primary-hover: #FFFFFF; --on-primary: #171917;
  --mark: #F0D743; --on-mark: #171917;
  --danger: #FF9C94; --danger-soft: #331C1E; --danger-line: #6B3438;
  --warn: #F2C46D; --warn-soft: #2C2415; --warn-line: #5C4A22;
  --ok: #6FCF97; --code: #1F221F; --check: #6E776E;
""",
}

_CSS = """
/* ---------- Page ---------- */
/* Both typefaces come with Streamlit, so no browser has to ask another site. */
:root {
  --sans: "Source Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --serif: "Source Serif", "Iowan Old Style", Georgia, serif;
}
.stApp, .stApp :is(p, li, label, input, textarea, button, td, th, summary),
[role="dialog"], [data-testid="stPopoverBody"] { font-family: var(--sans); }
html, body { background: var(--bg) !important; }  /* seen when scrolling past the edge */
/* Streamlit fades from its own light colours to these, which flickers in dark mode. */
summary, [role="tab"], [role="option"], .stApp button, [role="dialog"] button { transition: none !important; }
.stApp, [data-testid="stBottom"], [data-testid="stBottom"] > div {
  background: var(--bg) !important;
  color: var(--text);
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], footer { display: none !important; }
[data-testid="stMainBlockContainer"] {
  max-width: 800px;
  padding: 0.4rem 1.5rem 2rem;
}
[data-testid="stBottomBlockContainer"] {
  max-width: 800px;
  padding: 0.75rem 1.5rem 1.1rem;
}
.stApp :is(h1, h2, h3, h4, p, li, label, summary, td, th) { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  opacity: 1 !important;
  font-size: 0.875rem;
  line-height: 1.45;
}
.stApp a, [role="dialog"] a { color: var(--accent); text-decoration: underline; text-underline-offset: 2px; }
:focus-visible {
  outline: 2px solid var(--accent) !important;
  outline-offset: 2px !important;
}

/* ---------- Top bar ---------- */
/* The empty header lies over the top bar: only its own buttons take clicks. */
[data-testid="stHeader"], [data-testid="stHeader"] * { pointer-events: none; }
[data-testid="stHeader"] button, [data-testid="stHeader"] button * { pointer-events: auto; }
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar) { position: sticky; top: 0; z-index: 99; }
.st-key-topbar {
  margin-bottom: 0.75rem;
  padding: 0.6rem 0;
  background: var(--bg);
  border-bottom: 1px solid var(--line);
}
.status { color: var(--muted); font-size: 0.9rem; line-height: 1.4; }
.status b { color: var(--warn); font-weight: 600; }
.brand { display: flex; align-items: center; gap: 9px; }
/* A page with one highlighted line. */
.brand-mark {
  width: 19px; height: 24px; flex: none;
  border: 1.6px solid var(--text);
  border-radius: 2px;
  background:
    linear-gradient(var(--text) 0 0) 3px 4px/10px 1.5px no-repeat,
    linear-gradient(var(--mark) 0 0) 1.5px 8px/13px 6px no-repeat,
    linear-gradient(var(--text) 0 0) 3px 16.5px/7px 1.5px no-repeat,
    var(--bg);
}
.brand-name { font-family: var(--serif); font-size: 1.2rem; font-weight: 600; letter-spacing: -0.01em; color: var(--text); }

/* ---------- Welcome and sign-in ---------- */
.welcome { margin: 9vh 0 1.4rem; }
.welcome h2 {
  margin: 0 0 8px; padding: 0;
  font-family: var(--serif);
  font-size: clamp(1.85rem, 4vw, 2.5rem); font-weight: 600; letter-spacing: -0.02em; line-height: 1.12;
  text-wrap: balance;
}
.welcome p { margin: 0; color: var(--muted); font-size: 1.06rem; line-height: 1.5; max-width: 56ch; }
.stApp :is(h1, h2, h3), [role="dialog"] :is(h1, h2, h3) { font-family: var(--serif); font-weight: 600; letter-spacing: -0.01em; }

/* The first page: the form beside a page with its answer marked. */
[data-testid="stMainBlockContainer"]:has(.st-key-gate) { max-width: none; padding: 0; }
.st-key-gate { min-height: 100vh; }
.st-key-gate > div > [data-testid="stHorizontalBlock"], .st-key-gate > [data-testid="stHorizontalBlock"] { gap: 0; min-height: 100vh; align-items: stretch; }
[class*="st-key-here_"] { position: absolute; }  /* nothing to see: it talks to the browser */
.st-key-gate_form { max-width: 440px; margin: 0 auto; padding: 5vh 24px 40px; }
.st-key-gate_form .welcome { margin: 9vh 0 1.2rem; }
.proof {
  position: sticky; top: 0; height: 100vh; overflow: hidden;
  background: var(--mark);
  display: grid; place-items: center;
}
.proof-page {
  width: min(400px, 78%); padding: 44px 40px 34px;
  background: #FFF; color: #151715;
  box-shadow: 0 1px 0 #0002, 0 22px 44px -18px #5a4a0070;
  font-family: var(--serif); font-size: 1.02rem; line-height: 1.72;
}
.proof-page h3, .proof-answer p { margin: 0; color: #151715 !important; }
.proof-page h3 { font-size: 1.3rem; padding: 0 0 10px; }
.proof-page p { margin: 0 0 14px; color: #505650 !important; font-family: var(--serif) !important; }
.proof-page mark { background: #FFE85A; color: #151715; padding: 2px 1px; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.proof-page small { display: block; text-align: center; color: #636963; font-size: 0.85rem; }
.proof-answer {
  width: min(330px, 70%); margin: -20px 0 0 24%; padding: 16px 20px 17px;
  background: #151715; box-shadow: 0 18px 34px -16px #5a4a0090;
  z-index: 1;
}
.proof-answer p { color: #FFF !important; font-size: 1.02rem; line-height: 1.45; }
.proof-answer p:first-child { color: #B0B6B0 !important; font-size: 0.92rem; margin-bottom: 4px; }
.proof-answer span { background: #FFE85A; color: #151715; padding: 0 5px; white-space: nowrap; }
[data-testid="stForm"] {
  background: transparent;
  border: 0 !important;
  border-radius: 0;
  padding: 0;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] h2 {
  padding: 0;
  font-family: var(--sans); font-size: 0.95rem; font-weight: 600; letter-spacing: 0;
}
[data-testid="stSidebarHeader"] { height: 2.75rem; min-height: 0; padding-bottom: 0; margin-bottom: -2.1rem; }
[data-testid="stSidebarUserContent"] { padding-top: 0.2rem; }
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }
/* Streamlit pulls the next element up under a text; with this gap they would touch. */
[data-testid="stSidebar"] :is([data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stHeading"]) { margin-bottom: 0; }
/* ... and without the space that made up for it, or a text sits above the icon beside it. */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > :last-child { margin-bottom: 0; }
[data-testid="stSidebar"] hr { margin: 0.35rem 0; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] > .brand:last-child { min-height: 2rem; margin-bottom: 0.9rem; }
.stApp hr { border-color: var(--line); }

/* ---------- Buttons ---------- */
.stApp button[data-testid^="stBaseButton-secondary"],
[role="dialog"] button[data-testid^="stBaseButton-secondary"] {
  background: var(--bg);
  border: 1px solid var(--line-strong);
  color: var(--text);
}
button[data-testid^="stBaseButton-"], [data-testid="stPopoverButton"] { border-radius: 6px; font-weight: 500; }
button[data-testid^="stBaseButton-secondary"]:hover:not(:disabled) {
  background: var(--raised) !important;
  border-color: var(--accent) !important;
  color: var(--text) !important;
}
button[data-testid^="stBaseButton-primary"] {
  background: var(--primary) !important;
  border: 1px solid var(--primary) !important;
}
button[data-testid^="stBaseButton-primary"], button[data-testid^="stBaseButton-primary"] *,
[role="dialog"] button[data-testid^="stBaseButton-primary"] :is(p, span) { color: var(--on-primary) !important; }
button[data-testid^="stBaseButton-primary"]:hover:not(:disabled) {
  background: var(--primary-hover) !important;
  border-color: var(--primary-hover) !important;
}
button[data-testid^="stBaseButton-tertiary"], button[data-testid^="stBaseButton-tertiary"] * { color: var(--text); }
[class*="st-key-answer_actions"] button[data-testid^="stBaseButton-tertiary"] * { color: inherit !important; }
button[data-testid^="stBaseButton-tertiary"]:hover:not(:disabled) { background: var(--raised) !important; }
/* Quiet, but still readable: half-transparent buttons turn into grey blocks. */
button:is([data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-secondary"]):disabled {
  background: var(--raised) !important; border-color: transparent !important; cursor: not-allowed;
}
button:is([data-testid^="stBaseButton-primary"], [data-testid^="stBaseButton-secondary"]):disabled *,
[role="dialog"] button:disabled :is(p, span) { color: var(--faint) !important; }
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

/* Menus */
[data-testid="stPopoverButton"] {
  background: var(--bg) !important; color: var(--text) !important;
  border: 1px solid var(--line-strong) !important;
}
[data-testid="stPopoverButton"] * { color: var(--text) !important; }
[data-testid="stPopoverButton"]:is(:hover, [aria-expanded="true"]) { background: var(--raised) !important; }
/* A menu stays open behind the window it opened. */
body:has([data-testid="stDialog"]) [data-testid="stPopoverBody"] { opacity: 0; pointer-events: none; }
[data-testid="stPopoverBody"] {
  background: var(--bg) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  color: var(--text);
}
[data-testid="stPopoverBody"] :is(p, label, summary, h2) { color: var(--text); }
[data-testid="stPopoverBody"] h2 { font-family: var(--sans); font-size: 0.95rem; padding: 0; }
.st-key-topbar [data-testid="stPopover"] button, .st-key-topbar button { min-height: 36px; padding: 4px 12px; }
:is(.st-key-menu_workspace, .st-key-menu_account) [data-testid="stVerticalBlock"] { gap: 2px; }
:is(.st-key-menu_workspace, .st-key-menu_account) .stButton button {
  justify-content: flex-start;
  background: transparent !important; border-color: transparent !important;
}
:is(.st-key-menu_workspace, .st-key-menu_account) .stButton button > * { justify-content: flex-start; }
:is(.st-key-menu_workspace, .st-key-menu_account) .stButton button:hover { background: var(--raised) !important; }

/* The box around a window: white corners would show in dark mode. */
[data-testid="stDialog"] div:has(> [role="dialog"]) { background: transparent !important; }

/* Suggested questions: a list, not three equal boxes */
.st-key-suggestions { gap: 0; border-top: 1px solid var(--line); }
.st-key-suggestions [data-testid="stButton"], .st-key-suggestions .stButton { width: 100%; }
.st-key-suggestions button {
  min-height: 52px; padding: 10px 2px;
  justify-content: space-between;
  background: transparent !important;
  border: 0 !important; border-bottom: 1px solid var(--line) !important;
  border-radius: 0 !important;
}
.st-key-suggestions button > * { justify-content: flex-start; }
.st-key-suggestions button p { font-size: 1.06rem; }
.st-key-suggestions button::after { content: "\\2192"; color: var(--faint); font-size: 1.1rem; }
.st-key-suggestions button:hover p { text-decoration: underline; text-underline-offset: 4px; }
.st-key-suggestions button:hover::after { color: var(--text); }

/* ---------- Inputs ---------- */
[data-testid="stCheckbox"] label > span + div { background-color: transparent !important; border: 1px solid var(--line-strong) !important; }
[data-testid="stCheckbox"]:has([role="switch"]) label > span + div { background-color: var(--line-strong) !important; border: 0 !important; }
[data-testid="stCheckbox"] label[data-selected="true"] > span + div { background-color: var(--check) !important; border-color: var(--check) !important; }
[data-testid="stRadioOption"] > div > div:first-child { background-color: transparent !important; border: 1.5px solid var(--line-strong) !important; }
[data-testid="stRadioOption"] > div > div:first-child > div { background-color: transparent !important; }
[data-testid="stRadioOption"][data-selected] > div > div:first-child { background-color: var(--check) !important; border-color: var(--check) !important; }
[data-testid="stRadioOption"][data-selected] > div > div:first-child > div { background-color: #FFF !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background-color: var(--raised) !important; }
[data-testid="stProgress"] [role="progressbar"] > div > div { background-color: var(--text) !important; }
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"],
[data-testid="stSelectbox"] [role="group"] {
  background: var(--bg) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 6px !important;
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
:is(.stApp, [role="dialog"], [data-testid="stPopoverBody"]) :is(input, textarea)::placeholder { color: var(--faint) !important; opacity: 1; -webkit-text-fill-color: currentColor; }
:is(.stApp, [role="dialog"], [data-testid="stPopoverBody"]) :is(input, textarea):disabled { -webkit-text-fill-color: var(--faint); cursor: not-allowed; }
[role="listbox"], [data-testid$="VirtualDropdown"], [data-testid$="VirtualDropdown"] > div, div:has(> [role="listbox"]) {
  background: var(--surface) !important; border-color: var(--line-strong) !important;
}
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
  border-radius: 6px !important;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent) !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--muted); }
[data-testid="stFileUploaderDropzone"] button * { color: var(--text); }
[data-testid="stFileChip"] { background: var(--raised) !important; border-color: var(--line) !important; }
[data-testid="stFileChip"] * { color: var(--text) !important; background: transparent !important; }

/* ---------- Tabs, expanders, notices ---------- */
/* The turning circle while something is loading. */
[data-testid="stSpinnerIcon"] { border-color: var(--line-strong) !important; border-top-color: var(--text) !important; }
[data-testid="stSpinner"] :is(p, div) { color: var(--text); }
[data-testid="stSkeleton"], [data-testid="stAppSkeleton"] div { background-color: var(--raised) !important; }
[class*="st-key-line_"] blockquote { border: 0; padding: 0; margin: 0; opacity: 1; }
[class*="st-key-line_"] blockquote p { font-family: var(--serif); font-size: 1.3rem; line-height: 1.55; color: var(--text); }
[class*="st-key-line_"] blockquote p { width: fit-content; background: var(--mark); color: #151715; padding: 3px 9px; border-radius: 3px; }
blockquote { border-left-color: var(--line-strong) !important; color: var(--muted); }
/* Windows and menus are drawn outside .stApp, so they need their own rules. */
[role="dialog"] :is(td, th, li, label, summary) { color: var(--text) !important; }
[data-testid="stMarkdownContainer"] :is(td, th) { border-color: var(--line) !important; }
[role="dialog"] :is([data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"]) :not(pre) > code {
  background: var(--raised) !important; color: var(--text) !important;
}
[role="dialog"] hr { border-color: var(--line); }
[data-testid="stTabs"] [role="tab"], [data-testid="stTabs"] [role="tab"] p { color: var(--muted); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: var(--accent); font-weight: 600; }
[data-testid="stTabs"] [role="tab"] { background: transparent !important; border-bottom: 2px solid transparent; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { border-bottom-color: var(--text); }
[data-testid="stTabs"] [role="tab"]:hover p { color: var(--text); }
[data-testid="stExpander"] details {
  background: transparent;
  border: 1px solid var(--line) !important;
  border-radius: 6px;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:is(:hover, :focus, :active), [data-testid="stExpander"] details[open] > summary { background: transparent !important; color: var(--text); }
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] summary:hover * { color: var(--accent) !important; }
[data-testid="stAlertContainer"] {
  background: var(--accent-soft) !important;
  border: 1px solid var(--accent-line);
  border-radius: 6px;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background: var(--warn-soft) !important; border-color: var(--warn-line);
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: var(--danger-soft) !important; border-color: var(--danger-line);
}
[data-testid="stAlertContainer"] * { color: var(--text) !important; }
[data-testid="stToast"], [role="dialog"] {
  background: var(--bg) !important;
  border: 1px solid var(--line) !important;
  color: var(--text) !important;
}
[data-testid="stToast"] *, [role="dialog"] :is(h1, h2, h3, p) { color: var(--text) !important; }
[data-testid="stCode"] pre { background: var(--code) !important; border: 1px solid var(--line); border-radius: 6px; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, [data-testid="stCode"] code * { color: var(--text) !important; }

/* ---------- Conversation ---------- */
[data-testid="stChatMessage"] { background: transparent !important; padding: 0.4rem 0 !important; }
[data-testid^="stChatMessageAvatar"] { display: none !important; }
[data-testid="stChatMessageContent"] { min-width: 0; }
.asked {
  margin-top: 0.9rem;
  font-family: var(--serif);
  font-size: 1.42rem; font-weight: 600; letter-spacing: -0.01em; line-height: 1.28;
  color: var(--text);
  overflow-wrap: anywhere;
  white-space: pre-wrap;
}
[data-testid="stChatMessage"]:has(.asked) { border-top: 1px solid var(--line); border-radius: 0; }
.ts-caption { font-size: 0.875rem; color: var(--faint); font-variant-numeric: tabular-nums; }
[data-testid="stChatMessage"] .stMarkdown :is(p, li) { font-size: 1.09rem; line-height: 1.6; overflow-wrap: anywhere; }
.stApp [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p { font-size: 0.9rem; line-height: 1.45; }
/* An answer reads like a page: a lead, then parts with clear headings. */
[class*="st-key-prose_"] { max-width: 44rem; }
[class*="st-key-prose_"] .stMarkdown :is(p, li) { font-size: 1.09rem; line-height: 1.68; }
[class*="st-key-prose_"] .stMarkdown p { margin: 0 0 0.85rem; }
[class*="st-key-prose_"] [data-testid="stMarkdownContainer"] > p:first-child:not(:last-child) { font-size: 1.2rem; line-height: 1.55; margin-bottom: 1.1rem; }
[class*="st-key-prose_"] .stMarkdown :is(h1, h2, h3, h4) { font-size: 1.28rem; line-height: 1.3; font-weight: 600; padding: 0; margin: 1.7rem 0 0.55rem; }
[class*="st-key-prose_"] .stMarkdown h4 { font-size: 1.1rem; }
[class*="st-key-prose_"] .stMarkdown :is(ul, ol) { margin: 0 0 1rem; padding-left: 1.35rem; }
[class*="st-key-prose_"] .stMarkdown li { margin: 0 0 0.5rem; padding-left: 0.2rem; }
[class*="st-key-prose_"] .stMarkdown li p { margin: 0; }
[class*="st-key-prose_"] .stMarkdown li::marker { color: var(--faint); }
[class*="st-key-prose_"] .stMarkdown strong { font-weight: 650; }
[class*="st-key-prose_"] .stMarkdown table { display: block; max-width: 100%; overflow-x: auto; border-collapse: collapse; margin: 0.3rem 0 1.2rem; }
[class*="st-key-prose_"] .stMarkdown :is(th, td) { padding: 9px 16px 9px 0; border: 0; border-bottom: 1px solid var(--line); font-size: 1rem; line-height: 1.5; text-align: left; vertical-align: top; }
[class*="st-key-prose_"] .stMarkdown th { border-bottom: 1.5px solid var(--text); font-weight: 650; }
.stApp .stMarkdown code { background: var(--raised); color: var(--text); border-radius: 5px; padding: 1px 5px; }
.stApp .stMarkdown pre { background: var(--code) !important; border: 1px solid var(--line); border-radius: 6px; overflow-x: auto; }
.stApp .stMarkdown pre code { background: transparent; padding: 0; }
.katex-display { overflow-x: auto; overflow-y: hidden; padding: 4px 0; }
.cite-pill, .source-text mark {
  background: var(--mark); color: var(--on-mark);
  box-decoration-break: clone; -webkit-box-decoration-break: clone;
  overflow-wrap: anywhere;
}
.cite-pill { display: inline-block; max-width: 100%; padding: 1px 5px; font-size: 0.86em; line-height: 1.35; }
.source-text mark { padding: 1px 0; }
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
.source-card { display: grid; grid-template-columns: 4.2rem minmax(0, 1fr); padding: 14px 0; border-bottom: 1px solid var(--line); }
.source-card.last { border-bottom: 0; }
.source-page { font-family: var(--serif); font-size: 1.05rem; font-weight: 600; color: var(--text); }
.source-name { font-size: 0.95rem; font-weight: 600; color: var(--text); overflow-wrap: anywhere; }
.source-url { margin-top: 2px; font-size: 0.875rem; color: var(--faint); overflow-wrap: anywhere; }
.source-text { margin-top: 4px; font-family: var(--serif); font-size: 0.98rem; line-height: 1.6; color: var(--muted); white-space: pre-wrap; overflow-wrap: anywhere; }

/* Copy button: icons are drawn in CSS because st.html strips inline SVG. */
.copy-btn {
  display: inline-flex; align-items: center; gap: 6px;
  min-height: 34px; padding: 4px 8px;
  background: transparent;
  border: 1px solid transparent; border-radius: 6px;
  color: var(--muted); font: inherit; font-size: 0.9rem;
  cursor: pointer;
}
.copy-btn.wide { border-color: var(--line-strong); width: 100%; justify-content: center; min-height: 44px; font-size: .95rem; color: var(--text); }
[data-testid="stCode"] code { overflow-wrap: anywhere; }
/* Streamlit's own copy icon is a trap: it is hidden until hovered, and does
   nothing when the browser blocks the clipboard. The app has its own buttons. */
[data-testid="stCode"] > div:has([data-testid="stElementToolbarButton"]) { display: none !important; }
.copy-btn:hover { color: var(--text); background: var(--raised); }
[class*="st-key-answer_actions"] button { color: var(--muted) !important; padding: 4px 8px; min-height: 34px; }
[class*="st-key-answer_actions"] button p { font-size: 0.9rem !important; color: inherit !important; }
[class*="st-key-answer_actions"] button:hover { color: var(--text) !important; background: var(--raised) !important; }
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
  background: var(--bg) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 8px !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 1px var(--accent); }
[data-testid="stChatInput"] div { background: transparent !important; border-color: transparent !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; outline: none !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--primary) !important; color: var(--on-primary) !important; border-radius: 6px !important; }
[data-testid="stChatInputSubmitButton"]:disabled { background: var(--raised) !important; color: var(--faint) !important; }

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
  font-size: 0.95rem; font-weight: 400;
}
[class*="st-key-row_open_"] [class*="st-key-open_chat_"] button { background: var(--accent-soft) !important; }
[class*="st-key-row_open_"] [class*="st-key-open_chat_"] button p { color: var(--accent); font-weight: 600; }
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button { width: 36px; padding: 0; }
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"]) button:hover * { color: var(--danger) !important; }
[class*="st-key-update_file_"] button:hover * { color: var(--accent) !important; }
/* With a mouse, a row's own buttons wait until the row is pointed at. */
@media (hover: hover) and (pointer: fine) {
  :is(.st-key-chat_rows, .st-key-file_rows) :is([class*="st-key-delete_"], [class*="st-key-update_"]) button { opacity: 0; }
  :is(.st-key-chat_rows, .st-key-file_rows) [data-testid="stHorizontalBlock"]:is(:hover, :focus-within) button { opacity: 1; }
}
/* The label stays available to screen readers. */
:is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button [data-testid="stMarkdownContainer"] {
  position: absolute; width: 1px; height: 1px;
  overflow: hidden; clip-path: inset(50%); white-space: nowrap;
}

/* File filter */
[data-testid="stMultiSelect"] [role="group"]:not([aria-label="Selected values"]) {
  background: var(--bg) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 6px !important;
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
[data-testid="stMultiSelect"] [data-tag], [data-testid="stMultiSelect"] [data-tag] * { color: var(--on-primary) !important; }

/* File list */
[data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] :is(div, input, button) {
  background: var(--bg) !important; color: var(--text) !important; border-color: var(--line-strong);
}
[data-testid="stNumberInputContainer"] button:hover { background: var(--raised) !important; }
.doc-item a, .source-url a { color: var(--accent); text-decoration: none; }
.doc-item a:hover, .source-url a:hover { text-decoration: underline; }
.space-name { font-family: var(--serif); font-size: 1.35rem; line-height: 1.2; font-weight: 600; color: var(--text); overflow-wrap: anywhere; }
.online { margin-top: -4px; display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: .9rem; }
.online span { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); flex: none; }
.event {
  display: flex; justify-content: space-between; gap: 16px; padding: 8px 0;
  border-bottom: 1px solid var(--line); color: var(--text); font-size: .9rem;
}
.event span { overflow-wrap: anywhere; min-width: 0; }
.event time { color: var(--faint); white-space: nowrap; font-size: .875rem; }
.doc-item {
  display: flex; justify-content: space-between; gap: 10px;
  padding: 6px 0;
  font-size: 0.95rem; color: var(--text);
}
.doc-item span:first-child { overflow-wrap: anywhere; min-width: 0; }
.doc-count { flex: none; color: var(--faint); font-variant-numeric: tabular-nums; }

/* ---------- Phones and touch ---------- */
@media (max-width: 860px) {
  .st-key-gate [data-testid="stColumn"]:has(.proof) { display: none; }
  .st-key-gate [data-testid="stColumn"] { min-width: 100%; }
}
@media (max-width: 860px) {
  /* Room for the arrow that opens the sidebar. */
  .stApp:has([data-testid="stExpandSidebarButton"]) .st-key-topbar { padding-left: 44px; }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 0.25rem 1rem 1rem; }
  [data-testid="stBottomBlockContainer"] { padding: 0.5rem 1rem 1rem; }
  .welcome { margin-top: 1.75rem; }
  .asked { font-size: 1.25rem; }
  [class*="st-key-prose_"] [data-testid="stMarkdownContainer"] > p:first-child:not(:last-child) { font-size: 1.12rem; }
  /* One row: the arrow that opens the sidebar, then the two buttons. */
  .status { display: none; }
  .st-key-topbar { flex-wrap: nowrap !important; justify-content: flex-end !important; padding-left: 52px; }
  .st-key-topbar > :first-child { display: none; }
  .st-key-gate_form { padding-top: 24px; }
  .st-key-gate_form .welcome { margin-top: 2.5rem; }
  .source-card { grid-template-columns: 3.2rem minmax(0, 1fr); }
  /* 16px stops iPhones zooming the page when a field is tapped. */
  .stApp :is(input, textarea) { font-size: 16px !important; }
}
@media (pointer: coarse), (max-width: 640px) {
  .stApp button[data-testid^="stBaseButton-secondary"], button[data-testid^="stBaseButton-primary"],
  [role="dialog"] button[data-testid^="stBaseButton-secondary"], .copy-btn,
  [data-testid="stPopoverButton"], .st-key-topbar button, [data-testid="stExpander"] summary { min-height: 44px !important; }
  :is(.st-key-chat_rows, .st-key-file_rows) button { min-height: 44px; }
  :is([class*="st-key-delete_chat_"], [class*="st-key-delete_file_"], [class*="st-key-update_file_"]) button { width: 44px; }
  [data-testid="stChatInputSubmitButton"] { min-width: 44px; min-height: 44px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""


def apply_theme(theme: str = "Light") -> None:
    tokens = _TOKENS.get(theme, _TOKENS["Light"])
    st.html(f"<style>:root {{{tokens}}}\n{_CSS}</style>")


def _brand_html() -> str:
    return (
        '<div class="brand"><span class="brand-mark" aria-hidden="true"></span>'
        '<span class="brand-name">DocuAsk</span></div>'
    )


def render_brand() -> None:
    st.markdown(_brand_html(), unsafe_allow_html=True)


def render_status(place, state, model: str, ready: bool, ai_off: bool = False) -> None:
    """What can be asked, and who answers, in one quiet line of the top bar."""
    files = len({c.filename for c in state.chunks})
    parts = [f"{files} file{'' if files == 1 else 's'}"] if files else []
    if ai_off:
        parts.append("AI off")
    elif ready:
        parts.append(html.escape(model.split("/")[-1]))
    else:
        parts.append("<b>API key needed</b>")
    place.html(f'<div class="status">{" · ".join(parts)}</div>')


def render_proof() -> None:
    """The first page's picture: what the app does, shown instead of told."""
    st.html(
        '<div class="proof" aria-hidden="true"><div style="width:100%;display:grid;'
        'justify-items:center"><div class="proof-page"><h3>Notice period</h3>'
        "<p>During probation, either side may end employment with 15 days of notice. "
        "<mark>After confirmation, the notice period is 60 days.</mark> "
        "Both sides may agree on a shorter period in writing.</p>"
        "<p>Unused leave is paid out with the final salary.</p><small>14</small></div>"
        '<div class="proof-answer"><p>How long is my notice period?</p>'
        "<p>60 days, once you are confirmed. <span>Handbook, p. 14</span></p></div></div></div>"
    )


def render_welcome(title: str, text: str) -> None:
    st.markdown(
        f'<div class="welcome"><h2>{html.escape(title)}</h2><p>{html.escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


DRIVE = ("https://drive.google.com/", "https://docs.google.com/")


_TOKEN = re.compile(r"[^\s.,;:!?()\[\]{}\"'<>/|\u0964]+")


@lru_cache(maxsize=50_000)
def _word_of(token: str) -> tuple[str, ...]:
    return tuple(words(token))


@lru_cache(maxsize=500)
def _answering(question: str, texts: tuple[str, ...]) -> str:
    """The line of the sources that answers the question, if the search is sure."""
    found = answering(question, [Chunk(text, "", 1) for text in texts]) if question else None
    return found[0][0] if found else ""


@lru_cache(maxsize=2_000)
def _marked(text: str, wanted: frozenset[str], line: str = "") -> str:
    """The text as HTML, with the line that answers or the words of the question highlighted."""
    if line and line in text:
        before, after = text.split(line, 1)
        return f"{html.escape(before)}<mark>{html.escape(line)}</mark>{html.escape(after)}"
    parts, last = [], 0
    for match in _TOKEN.finditer(text) if wanted else ():
        if wanted.intersection(_word_of(match.group())):
            parts += [html.escape(text[last:match.start()]),
                      f"<mark>{html.escape(match.group())}</mark>"]
            last = match.end()
    return "".join(parts) + html.escape(text[last:])


def _source_card(chunk: Chunk, wanted: frozenset[str], is_last: bool, line: str = "") -> str:
    section = html.escape(chunk.section)
    url_html = f'<div class="source-url">{section}</div>' if section else ""
    if chunk.url:
        section = f"{section} · " if section else ""
        address = html.escape(clean_url(chunk.url))
        # Only web addresses: a document must not be able to plant a script here.
        link = (f'<a href="{address}" target="_blank" rel="noopener noreferrer">Open original</a>'
                if chunk.url.startswith(("https://", "http://")) else address)
        shown = "" if chunk.url.startswith(DRIVE) else f" · {html.escape(short_url(chunk.url))}"
        url_html = f'<div class="source-url">{section}{link}{shown}</div>'
    return (
        f'<div class="source-card{" last" if is_last else ""}">'
        f'<div class="source-page" title="Page {chunk.page}">p. {chunk.page}</div>'
        f'<div><div class="source-name">{html.escape(chunk.filename)}</div>'
        f'{url_html}<div class="source-text">{_marked(chunk.text, wanted, line)}</div></div></div>'
    )


def render_sources_panel(
    retrieved: list[tuple[Chunk, float]], expanded: bool = False, question: str = ""
) -> None:
    """Sources list. The browser opens and closes it, so it always responds."""
    line = _answering(question, tuple(chunk.text for chunk, _score in retrieved))
    # Not "up" and "how": they are everywhere, and say nothing.
    wanted = frozenset() if line else frozenset(
        word for word in words(question) if len(word) > 2 and word not in ASKING)
    with st.expander(f"Sources ({len(retrieved)})", expanded=expanded):
        # st.html, not Markdown: document text must never be read as Markdown.
        st.html("".join(
            _source_card(chunk, wanted, i == len(retrieved) - 1, line)
            for i, (chunk, _score) in enumerate(retrieved)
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
        width="stretch" if wide else "content",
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
