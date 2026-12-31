"""Finding words in any script, not only English.

English text is split as before: lower case, light plurals, no filler words.
Other scripts need more care:

- Hindi, Odia and their relatives write vowels as marks that must stay with
  their letter, and spell one word in several ways (हिन्दी, हिंदी).
- PDFs in these scripts often have false gaps inside words, and endings are
  glued to the word (ଛୁଟି, ଛୁଟିରେ). So besides whole words, groups of four
  letters are matched, and in documents those groups run across the gaps.
- Chinese, Japanese and Thai have no spaces: only letter groups are used.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter
from functools import lru_cache

STOPWORDS = frozenset(
    """a an and are as at be but by do does for from had has have he her his how i if
    in into is it its of on or she so than that the their them then there these they
    this to was we were what when where which who why will with you your
    explain describe please many much""".split()
)

_MORE_STOPWORDS = """
    समझाइए समझाओ समझाएं बताइए बताओ विस्तार
    ବୁଝାନ୍ତୁ ବୁଝାଅ କୁହନ୍ତୁ
    का के की को से में पर है हैं था थी थे हो होता होती होते और या यह वह ये वे इस उस एक भी तो ही कि
    जो ने कर करना करने किया लिए साथ गया गई क्या कैसे कितना कितने कितनी कब कहाँ कौन किस क्यों
    मेरा मेरे मुझे हम आप हमें बताओ बताइए
    ଏବଂ ଓ ଏହି ସେ ଏହା ଅଟେ ଅଛି ହେଉଛି ହେବ କଣ କେତେ କେବେ କେଉଁ କେଉଁଠି କିପରି କାହିଁକି ପାଇଁ ଏକ ଯେ ମୁଁ
    ଆମେ ଆପଣ ମୋର କୁ ରେ ର
    এবং ও এই সে কি কত কবে কোথায় কেন কিভাবে জন্য একটি হয় আছে
"""

# Asking for a summary, in the languages people are likely to use here.
SUMMARY_TERMS = """
    सारांश संक्षेप सार ସାରାଂଶ ସଂକ୍ଷେପ সারাংশ সংক্ষেপ சுருக்கம் సారాంశం ಸಾರಾಂಶ സംഗ്രഹം સારાંશ ਸਾਰ
    خلاصہ خلاصه ملخص resumen resumir zusammenfassung riassunto resumo резюме
    要約 总结 總結 摘要 요약
"""

LATIN, SPACED, INDIC, UNSPACED, CJK = range(5)
_GROUP = {SPACED: 4, INDIC: 4, UNSPACED: 3, CJK: 2}

_INDIC = {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA",
          "MALAYALAM", "SINHALA", "VEDIC"}
_UNSPACED = {"THAI", "LAO", "KHMER", "MYANMAR"}
_CJK = {"CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO"}

SCRIPT_NAMES = {"DEVANAGARI": "Hindi/Marathi", "ORIYA": "Odia", "LATIN": "Latin letters",
                "GURMUKHI": "Punjabi", "CJK": "Chinese/Japanese", "HANGUL": "Korean"}


@lru_cache(maxsize=None)
def script_of(char: str) -> str:
    """DEVANAGARI, ORIYA, LATIN ... or "" for anything that isn't a letter."""
    if unicodedata.category(char)[0] not in "LM":
        return ""
    return unicodedata.name(char, "").split(" ")[0]


@lru_cache(maxsize=None)
def letter_kind(char: str) -> int:
    script = script_of(char)
    if script in _INDIC:
        return INDIC
    if script in _UNSPACED:
        return UNSPACED
    if script in _CJK:
        return CJK
    return LATIN if script in ("", "LATIN") else SPACED


# --- one spelling for each word ----------------------------------------------

def _build_indic() -> tuple[dict[int, int | None], re.Pattern]:
    """The Indian scripts are laid out alike in Unicode, 128 places apart."""
    table: dict[int, int | None] = {}
    nasals = []
    for base in (0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0C00, 0x0C80):
        table[base + 0x01] = base + 0x02  # candrabindu -> anusvara
        table[base + 0x3C] = None  # nukta
        letters = "".join(chr(base + o) for o in (0x19, 0x1E, 0x23, 0x28, 0x2E))
        nasals.append(f"[{letters}]{chr(base + 0x4D)}(?=[{chr(base + 0x15)}-{chr(base + 0x39)}])")
    return table, re.compile("|".join(nasals))


_TABLE, _NASALS = _build_indic()
_TABLE.update(dict.fromkeys([0x200B, 0x200C, 0x200D, 0xFEFF, 0x00AD, 0x0640]))
_TABLE.update(dict.fromkeys(range(0x0300, 0x0370)))  # accents
_TABLE.update(dict.fromkeys([*range(0x064B, 0x0660), 0x0670]))  # Arabic vowel signs
_TABLE.update(dict.fromkeys([*range(0x0591, 0x05BE), 0x05BF, 0x05C1, 0x05C2, 0x05C4, 0x05C5, 0x05C7]))
_TABLE.update(str.maketrans("ىیکةۃہ", "ييكههه"))
for _code in range(0x80, sys.maxunicode + 1):
    _char = chr(_code)
    if unicodedata.category(_char) == "Nd":  # २०, ୨୦ -> 20
        _TABLE[_code] = ord(str(unicodedata.digit(_char)))


def normalize(text: str) -> str:
    """One spelling for text that means the same."""
    if text.isascii():
        return text.lower()
    text = unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", text).casefold())
    text = unicodedata.normalize("NFC", text.translate(_TABLE))
    return _NASALS.sub(lambda m: chr((ord(m.group()[0]) & ~0x7F) + 0x02), text)


def _marks() -> str:
    """A character class of all combining marks, which ``\\w`` leaves out."""
    ranges, start = [], None
    for code in range(0x300, 0x1F000):
        inside = unicodedata.category(chr(code))[0] == "M"
        if inside and start is None:
            start = code
        elif not inside and start is not None:
            ranges.append(f"{chr(start)}-{chr(code - 1)}")
            start = None
    return "".join(ranges)


_WORD = re.compile(rf"(?:[^\W_]|[{_marks()}])+")
_ASCII_WORD = re.compile(r"[a-z0-9]+")
_MORE = frozenset(normalize(w) for w in _MORE_STOPWORDS.split())


def _stem(token: str) -> str:
    """Light plural normalization so 'meals' matches 'meal' and 'policies' 'policy'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _segments(text: str) -> list[tuple[int, str, bool]]:
    """(kind, letters, follows on) of each word. A word that mixes scripts is split.

    ``follows on``: only spaces are between it and the one before.
    """
    found: list[tuple[int, str, bool]] = []
    end = 0
    for match in _WORD.finditer(text):
        close = bool(found) and text[end:match.start()].isspace()
        end = match.end()
        word, start = match.group(), 0
        kind = letter_kind(word[0])
        for i in range(1, len(word) + 1):
            if i == len(word) or letter_kind(word[i]) != kind:
                found.append((kind, word[start:i], close))
                start, close = i, False
                kind = letter_kind(word[i]) if i < len(word) else kind
    return found


def _groups(letters: str, size: int) -> list[str]:
    """Overlapping letter groups, marked so they can't be mistaken for words."""
    return ["~" + letters[i:i + size] for i in range(len(letters) - size + 1)]


def words(text: str) -> list[str]:
    """The words that carry meaning, for text without wrong gaps."""
    text = normalize(text)
    if text.isascii():
        return [_stem(w) for w in _ASCII_WORD.findall(text) if w not in STOPWORDS]
    return [
        _stem(word) if kind == LATIN else word
        for kind, word, _close in _segments(text)
        if word not in STOPWORDS and word not in _MORE
    ]


def word_terms(word: str) -> list[str]:
    """What to look for in the index to find one word."""
    kind = letter_kind(word[0])
    if kind == LATIN:
        return [word]
    groups = _groups(word, _GROUP[kind])
    if kind in (UNSPACED, CJK):
        return groups or [word]
    return [word, *groups]


def document_terms(text: str) -> list[str]:
    """Every term a document can be found by."""
    text = normalize(text)
    if text.isascii():
        return [_stem(w) for w in _ASCII_WORD.findall(text) if w not in STOPWORDS]
    terms: list[str] = []
    joined = ""  # neighbouring Indic words, without the gaps
    for kind, word, close in [*_segments(text), (LATIN, "", False)]:
        if joined and not (kind == INDIC and close):
            terms += _groups(joined, _GROUP[INDIC])
            joined = ""
        if kind == INDIC:
            joined += word
            if word not in _MORE:
                terms.append(word)
        elif kind == LATIN:
            if word and word not in STOPWORDS:
                terms.append(_stem(word))
        else:
            terms += word_terms(word)
            if kind == CJK:  # so a single letter can be found as well
                terms += list(word) if len(word) > 1 else []
    return terms


def squeeze(text: str) -> str:
    """Normalized text without spaces between Indic letters, to look words up in."""
    text = normalize(text)
    if text.isascii():
        return text
    return re.sub(
        r"(?<=(.))\s+(?=(.))",
        lambda m: "" if letter_kind(m.group(1)) == INDIC == letter_kind(m.group(2)) else " ", text,
    )


def scripts_in(texts: list[str], share: float = 0.1) -> tuple[str, ...]:
    """The scripts that make up at least ``share`` of the letters, most used first."""
    counts: Counter[str] = Counter()
    step = max(1, len(texts) // 200)
    for text in texts[::step]:
        for char, number in Counter(text[:1500]).items():
            script = script_of(char)
            if script and script != "COMBINING":
                counts[script] += number
    total = sum(counts.values())
    return tuple(s for s, n in counts.most_common() if n >= share * total)


def script_name(script: str) -> str:
    return SCRIPT_NAMES.get(script, script.capitalize())


_MARATHI = frozenset("आहे आहेत काय कसे कसा कशी मध्ये आणि किंवा कोणते कोणता केले".split())


def language_of(text: str) -> str:
    """The language to answer in, "" for Latin letters: those say too little."""
    scripts = scripts_in([text])
    typed = [script[0] for word in text.split() if (script := scripts_in([word]))]
    if scripts and scripts[0] == "LATIN" and typed[-1] != "LATIN" and (
            sum(script != "LATIN" for script in typed) >= 2):
        # "garbage collection क्या है?": English terms in a sentence that isn't English.
        scripts = (typed[-1],)
    if not scripts or scripts[0] == "LATIN":
        return ""
    if scripts[0] == "DEVANAGARI":
        typed = {word.strip("?!.,।") for word in text.split()}
        return "Marathi (मराठी)" if typed & _MARATHI else "Hindi (हिन्दी)"
    return script_name(scripts[0])


_SUMMARY = frozenset(normalize(w) for w in SUMMARY_TERMS.split())


def asks_for_summary(question: str) -> bool:
    """English is left to llm.py, which also forgives typing mistakes."""
    text = squeeze(question)
    return any(term in text for term in _SUMMARY if not term.isascii()) or any(
        word in _SUMMARY for _k, word, _c in _segments(text))


_EXPLAIN = re.compile(
    r"\b(explain|describe|why|tell me|detail(s|ed)?|compare|difference|steps?|process|procedures?|"
    r"polic(y|ies)|rules?|conditions?|requirements?|benefits?|features?|options?|overview|"
    r"how(?! (many|much|long|often|old|far|big|soon|late|early)\b))\b"
    r"|समझा|विस्तार|कैसे|क्यों|नियम|अंतर|प्रक्रिया|के बारे में"
    r"|ବୁଝା|ବିସ୍ତାର|କିପରି|କାହିଁକି|ନିୟମ|ପାର୍ଥକ୍ୟ|ପ୍ରକ୍ରିୟା|ବିଷୟରେ", re.IGNORECASE)


def asks_to_explain(question: str) -> bool:
    """Whether a full explanation is wanted, and not one fact like a date or an amount."""
    return bool(_EXPLAIN.search(question))


def split_long_words(text: str, longest: int = 40, piece: int = 6) -> list[str]:
    """Words with their space. Text without spaces comes in pieces, so it can be cut."""
    parts: list[str] = []
    for word in text.split():
        if len(word) <= longest or word.isascii():
            parts.append(word + " ")
        else:
            pieces = [word[i:i + piece] for i in range(0, len(word), piece)]
            parts += [*pieces[:-1], pieces[-1] + " "]
    return parts


# They ask; they aren't what is asked about.
ASKING = frozenset(words("""
    how many much long often old far big soon does there each per get give tell explain say mean kind
    type name list happen need use explain describe detail details detailed compare difference step steps
    process procedure rule rules policy policies work works default
    can could may must should would need want take my our am out still new also back please कितने कितना कितनी किस किसे कौन कौनसा कब कहाँ क्या कैसे क्यों मिलता
    मिलती मिलते होता होती होते କେତେ କେତୋଟି କେଉଁ କିଏ କଣ କେବେ କେଉଁଠି କିପରି କାହିଁକି ହେବ ରହେ
    समझाइए समझाओ समझाएं बताइए बताओ नियम विस्तार विस्तार से ବୁଝାନ୍ତୁ ବୁଝାଅ କୁହନ୍ତୁ ନିୟମ ବିସ୍ତାର
"""))
