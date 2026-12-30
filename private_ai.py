"""Private AI: a small free model that answers in the visitor's own browser.

The server only searches. The browser gets the question with the best sentences,
writes the answer on its own graphics chip and sends it back to be saved. No AI
company is involved, and the model never passes through this server.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
import unicodedata
from pathlib import Path

import streamlit as st

import meaning
import outline
import plan
from language import asks_to_explain, language_of, scripts_in, words
from llm import build_messages
from retrieval import BM25Index, Chunk, best_sentences, focus, spread
from text_utils import CITATION_RE, FALLBACK_ANSWER, normalize_answer

available = False  # set by server.py, which hands out the files in web/

NAME = "Private AI"
WEB = Path(__file__).with_name("web")
LIBRARY = "0.2.89"  # the version of @mlc-ai/web-llm in web/web-llm.js.gz
_COMMIT = "146ed9cd4b4062e967b017fd2291f7106b50599f"  # of the programs that run the models
# Every file of each model as [name, bytes, SHA-256]: nobody can swap one later.
FILES = json.loads((WEB / "model-files.json").read_text())


def _model(key: str, name: str, size: str, version: str, **about) -> dict:
    model = f"Qwen3.5-{size}-q4f16_1"
    sums = {file: "sha256-" + base64.b64encode(bytes.fromhex(sha256)).decode()
            for file, _bytes, sha256 in FILES[key]}
    return {
        "key": key, "name": name, "id": f"{model}-MLC", **about,
        "gb": f"{sum(file[1] for file in FILES[key]) / 1e9:.1f} GB",
        "files": f"https://huggingface.co/mlc-ai/{model}-MLC/resolve/{version}/",
        "program": f"https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/{_COMMIT}/"
                   f"web-llm-models/v0_2_87/base/{model}_cs1k-webgpu.wasm",
        "integrity": {"config": sums["mlc-chat-config.json"], "model_lib": sums["model.wasm"],
                      "tokenizer": {"tokenizer.json": sums["tokenizer.json"]}},
    }


# What people read to choose one. "memory" is the GB of memory it should have;
# "chip" the MB that the graphics chip must take in one piece.
MODELS = [
    _model("light", "Light", "0.8B", "0ec138972555613c1d7812a821778ad0398c8790",
           memory=4, chip=128, file="DocuAsk private AI - Light.model",
           computer="Older or small laptops, 8 GB memory is enough",
           quality="Quick, for simple facts in English. Makes the most mistakes."),
    _model("standard", "Standard", "2B", "dd74e9c8a20c4546df85c844103bff87b6dcacad",
           memory=8, chip=256, file="DocuAsk private AI.model",
           computer="Most laptops since about 2020, 8 GB memory or more",
           quality="Good for facts in English and Hindi. Weak at long explanations."),
    _model("strong", "Strong", "4B", "44b42469f9e192814bfd90440e3b377d89ba7a13",
           memory=16, chip=320, file="DocuAsk private AI - Strong.model",
           computer="Fast computers, 16 GB memory or more",
           quality="Explains best, also in Hindi and Odia. Slower."),
]
LONGEST_QUESTION = 1_000  # letters
LONGEST_ANSWER = 6_000
SUMMARY_BYTES = 6_000  # about 1,500 tokens: the model reads at most 4,096 with its answer

_RULES = f"""Answer the QUESTION using only the CONTEXT.
- The CONTEXT must say it itself. Something similar is not an answer.
- If the CONTEXT does not answer the QUESTION, reply only: {FALLBACK_ANSWER}
- Do not name the source.
- "Section:" says what the text below it is about. When that is the name of what the QUESTION describes, use the name."""
_SHORT = f"{_RULES}\n- Reply in one to three short sentences."
_AGAIN = f"""Answer the QUESTION using only the CONTEXT.
- The CONTEXT can use other words than the QUESTION ("aircraft" for "plane").
- Find the line that decides it, and answer from that line. Keep its words and numbers.
- If no line does, reply only: {FALLBACK_ANSWER}
- Do not name the source. Reply in one or two short sentences."""
_DETAILED = f"""{_RULES}
- First write one sentence with the main point.
- If the CONTEXT says more that belongs to the QUESTION, add a short list. Each line starts with "- " and gives one rule, amount, date, exception or step. Keep the words and numbers of the CONTEXT.
- Add no advice, reasons or conclusions of your own. Leave out what is about something else. Say each thing once."""
_EXPLAIN = f"""{_RULES}
- First write two or three full sentences that say what it is.
- Then write five to eight lines that start with "- ". Each line gives one more point of the CONTEXT about it, in one or two full sentences: how it works, reasons, conditions, exceptions, what to use instead.
- Stay close to the words of the CONTEXT. Add nothing that you know from elsewhere, no advice and no conclusions. Say each thing once."""
_SUMMARY = """Summarize the CONTEXT for the QUESTION. Use only the CONTEXT. Do not name the sources.
First write one sentence that says what it is about. Then write four to eight bullet points, each starting with a **bold** topic and explaining it in one or two sentences."""
_SHORT_SUMMARY = """Summarize the CONTEXT for the QUESTION in three to six short bullet points.
Use only the CONTEXT. Do not name the sources."""
SAME = 0.35  # how close two words are that mean about the same
THE_SAME = 0.6  # "rubbish" and "trash", not "websites" and "internet"
RELATED = 0.3  # a long answer uses all it gets, so weaker matches are left out
SENTENCES = {True: 1_400, False: 1_400}  # letters sent for a detailed and for a short answer
EXPLAINED = 3_600  # letters for an explanation, which needs more to say more
ENOUGH_TO_EXPLAIN = 400  # letters; with less text, the answer has fewer points
GROUNDED = 0.7  # this share of the words of each sentence must be in the passages
A_BOOK = 30  # passages
ABOUT = 0.82  # how close a point must be to the question and the first sentence, in mixed texts
OPENING = 1_200  # of these, for the beginning of the passage that fits best
CLOSE = 0.65  # for a short answer: how well a sentence must fit, compared to the best one
AT_LEAST = 300  # letters, however well they fit
TELLING = 2  # lines at most that have a word, or it says little about where the answer is
AGAIN = 4_000  # bytes for a second look
ALIKE = 0.75  # how close two words are that say the same: "use" and "using", not India and Nepal


def _cut(text: str, size: int) -> str:
    """At most ``size`` bytes: Hindi and Odia letters take three each."""
    return text.encode()[:size].decode(errors="ignore")


def prepare(question: str, search: str, found: list[tuple[Chunk, float]], chunks: list[Chunk],
            *, summary: bool = False, detailed: bool = False, form: str = "",
            facts: str = "", again: bool = False) -> dict:
    """What the browser needs to write the answer, and what checks it afterwards.

    ``again`` is for a second look, when nothing was found in the best sentences:
    it gets much more text, and has to answer in short.
    """
    detailed = detailed and not again
    # Asked for one date or amount, this small model fills a long answer with other facts.
    detailed = detailed and (
        summary or (form != "fact" if form else asks_to_explain(question)))
    # Translating is hard enough: in a long answer it would make things up.
    explain, section = False, []
    detailed = detailed and (summary or not _translated(question, [c for c, _s in found[:8]]))
    size = SUMMARY_BYTES // max(1, len(found))
    if summary and sum(len(c.text.encode()) for c, _s in found) <= SUMMARY_BYTES:
        passages = found
    elif summary:
        passages = [(Chunk(_cut(c.text, size), c.filename, c.page, c.chunk_id), s)
                    for c, s in found]
    else:
        if detailed and form in ("explain", "list", "steps"):
            section = spread(outline.section_about(_title_for(question), found, chunks, EXPLAINED))
        explain = form == "explain" and (bool(section) or _focused(found, chunks))
        passages = section or best_sentences(
            search, found[:8], EXPLAINED if explain else SENTENCES[True],
            RELATED, OPENING if explain else 0) if detailed else []
        if not section and (
                not passages or unmentioned(question, [chunk for chunk, _score in passages])):
            # Also what is said in other words, which has no word of the question.
            # It mixes up rules that stand side by side: each gets its own line, and
            # for a short answer only those that fit are sent.
            few = not detailed and not again and not _other_language(question, found)
            passages = focus(search, found, _room(found) if again else SENTENCES[False],
                             meaning.table(), CLOSE if few else 0.0, AT_LEAST, "\n")
        passages.sort(key=lambda item: (item[0].filename, item[0].page, item[0].chunk_id))
    # Asked for more than there is, it fills the answer with what it knows from elsewhere.
    long = detailed and not summary and explain and (
        sum(len(chunk.text) for chunk, _score in passages) > ENOUGH_TO_EXPLAIN)
    messages = build_messages(
        question[:LONGEST_QUESTION], passages, [c for c, _s in passages],
        standalone=search[:LONGEST_QUESTION],  # says what a follow-up is about
    )
    messages[0]["content"] = (
        f"{_RULES}\n- {plan.HOW[form].briefly}\n- Keep the words and numbers of the CONTEXT. "
        "Add nothing of your own. Say each thing once."
        if detailed and form in ("steps", "list", "compare", "overview") else
        (_SUMMARY if detailed else _SHORT_SUMMARY) if summary else
        (_EXPLAIN if long else _DETAILED) if detailed else _AGAIN if again else _SHORT)
    passages = [chunk for chunk, _score in passages]
    missing = [] if summary or section else unmentioned(question, passages, THE_SAME if again else SAME)
    if detailed and len(missing) * 2 <= len(asked_about(question)):
        missing = []  # most of it is there, so it can be explained
    if missing and not again:  # without this it makes up an answer from something similar
        messages[1]["content"] += (
            f"\nThe CONTEXT never mentions: {', '.join(missing)}. Answer only if it clearly says "
            "the same in other words.")
    language = language_of(question)
    if language:
        if passages and _translated(question, passages):
            messages[1]["content"] += (
                "\nThe CONTEXT is in another language than the QUESTION. That is no reason to say "
                "that it has no answer: translate what it says.")
        messages[1]["content"] += f"\nReply in {language}."

    return {"id": secrets.token_hex(8), "messages": messages, "summary": summary, "long": detailed,
            "facts": facts, "explained": long, "mixed": detailed and form == "explain" and not explain,
            "passages": passages, "question": question, "missing": missing,
            "again": again, "near": "", "more": None if summary or again else (search, found, chunks)}


_NOT_THERE = re.compile(r"\b(documents?|context|text|agreement|passages?) (does|do) not "
                        r"(\w+ )?(mention|contain|say|specify|state|provide|include)", re.IGNORECASE)


def second_look(job: dict, text: str) -> dict | None:
    """Another try with much more text, when the AI found nothing in the best sentences.

    They can miss the right one: "handing the flat to someone else" for Airbnb.
    """
    if not job["more"] or (_checked(job, text) and not _NOT_THERE.search(text)):
        return None
    wider = prepare(job["question"], *job["more"], again=True)
    if sum(map(_size, wider["passages"])) <= 1.2 * sum(map(_size, job["passages"])):
        return None  # it has seen all there is
    # With nothing found again, the best sentences are still worth reading, unless
    # the documents have none of the words that are asked about.
    near = closest(job) if _known(wider) else ""
    return {**job, **wider, "near": near}


def _known(job: dict) -> set[str]:
    """The words a question is about that the passages have too."""
    there = {word for chunk in job["passages"] for word in words(f"{chunk.section} {chunk.text}")}
    return {word for word in words(job["question"]) if word not in _ASKING} & there


def _size(chunk: Chunk) -> int:
    return len(chunk.text)


def _room(found: list[tuple[Chunk, float]]) -> int:
    """The letters that fit in a second look. Hindi and Odia letters take three bytes each."""
    text = "".join(chunk.text for chunk, _score in found)
    return AGAIN * len(text) // max(1, len(text.encode()))


def _title_for(question: str):
    """How well a title fits: 0 if it lacks something that is asked about, else the more
    the closer its words are ("Ending" for "ends") and the earlier they stand."""
    asked = [typed.strip(".,;:!?\"'()[]।") for typed in question.split()
             if any(word not in _ASKING for word in words(typed))]
    table = meaning.table()

    def fit(title: str) -> float:
        parts = [part.strip(".,;:()#").lower() for part in title.split()]
        total = 0.0
        for typed in asked:
            close = [1.0 if typed.lower() == part else 0.9 if set(words(typed)) & set(words(part))
                     else float((table.embed([typed.lower()]) @ table.embed([part]).T)[0, 0])
                     if table else 0.0 for part in parts]
            best = max(close, default=0.0)
            if best < THE_SAME:
                return 0.0
            total += best - 0.01 * close.index(best)
        return total

    return fit


def _other_language(question: str, found: list[tuple[Chunk, float]]) -> bool:
    """Whether a passage is in another script: then the best sentences are less sure."""
    return any(_translated(question, [chunk]) for chunk, _score in found)


def _focused(found: list[tuple[Chunk, float]], chunks: list[Chunk]) -> bool:
    """Whether the best passage is about one subject: a section of a web page, or
    a page of a book. In a short policy, one page has many rules side by side."""
    best = max(found, key=lambda item: item[1], default=(None, 0))[0]
    return best is not None and (bool(best.section) or sum(
        chunk.filename == best.filename for chunk in chunks) >= A_BOOK)


def _translated(text: str, passages: list[Chunk]) -> bool:
    """Whether a text is in another script than the passages. A few names in
    theirs don't change that, as in "eval() खतरनाक क्यों है?"."""
    written = set(scripts_in([c.text for c in passages]))
    typed = [word for word in text.split() if scripts_in([word])]
    other = sum(not set(scripts_in([word])) <= written for word in typed)
    return bool(written) and other > 0 and other * 2 >= len(typed)


# They ask; they aren't what is asked about.
_ASKING = frozenset(words("""
    how many much long often old far big soon does there each per get give tell explain say mean kind
    type name list happen need use explain describe detail details detailed compare difference step steps
    process procedure rule rules policy policies work works default
    can could may must should would need want take my our am out still new also back please कितने कितना कितनी किस किसे कौन कौनसा कब कहाँ क्या कैसे क्यों मिलता
    मिलती मिलते होता होती होते କେତେ କେତୋଟି କେଉଁ କିଏ କଣ କେବେ କେଉଁଠି କିପରି କାହିଁକି ହେବ ରହେ
    समझाइए समझाओ समझाएं बताइए बताओ नियम विस्तार विस्तार से ବୁଝାନ୍ତୁ ବୁଝାଅ କୁହନ୍ତୁ ନିୟମ ବିସ୍ତାର
"""))


def asked_about(question: str) -> list[str]:
    """The words of a question that say what it is about."""
    known = plan.reader()
    if known:
        return known.subjects(question)
    question = re.sub(r"\bhow much (money|time)\b", "", question, flags=re.IGNORECASE)
    return [typed for typed in question.split()
            if any(word not in _ASKING for word in words(typed))]


def unmentioned(question: str, passages: list[Chunk], same: float = SAME) -> list[str]:
    """Words of the question that none of the passages has, like "sick" in "sick leave"."""
    if not set(scripts_in([question])) & set(scripts_in([c.text for c in passages])):
        return []  # another language: its words can't be there
    index = BM25Index.build([Chunk(f"{c.section} {c.text}", "", 1) for c in passages])
    written = set(scripts_in([c.text for c in passages]))
    missing = [
        typed.strip(".,;:!?\"'()[]।") for typed in asked_about(question)
        if set(scripts_in([typed])) <= written  # a Hindi word can't be in an English text
        and any(word not in _ASKING and not index.knows(word) for word in words(typed))
    ]
    missing = list(dict.fromkeys(missing))
    table = meaning.table()
    if missing and table is not None:  # "wages" is there when the text says "salary"
        there = sorted({typed.strip(".,;:!?\"'()[]।*").lower() for chunk in passages
                        for typed in f"{chunk.section} {chunk.text}".split() if words(typed)})
        close = table.embed([word.lower() for word in missing]) @ table.embed(there).T
        missing = [word for word, best in zip(missing, close.max(axis=1, initial=0))
                   if best < same]
    return missing[:5]


_FILLER = re.compile(r"\W*the (provided )?(document|context|text)s? (does|do) not", re.IGNORECASE)


_INTRO = re.compile(r"^(- )?(according to the (provided )?(context|documents?)|the (provided )?"
                    r"(context|documents?)( explicitly)? states? that),?\s+(?P<start>[`*\"'(]*\w)", re.IGNORECASE)


def _new(found: set[str], known: set[str]) -> set[str]:
    """The words of a line that say something new."""
    new, table = found - known, meaning.table()
    if table is None or not known or not 0 < len(new) <= 3:
        return new
    old = table.embed(sorted(known))
    return {word for word in new if any(map(str.isdigit, word))
            or float((old @ table.embed([word])[0]).max()) < ALIKE}


def without_repeats(text: str, question: str = "") -> str:
    """Small models say things twice, repeat the question and add filler."""
    known: set[str] = set()
    asked = set(words(question))
    kept: list[str] = []
    for line in text.split("\n"):
        found = set(words(line))
        if line.strip() and (
            not found or found <= asked or len(_new(found, known)) <= len(found) * 0.15
            or (known and _FILLER.match(line))
        ):
            continue
        known |= found
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


_NUMBER_WORDS = ("one two three four five six seven eight nine ten eleven twelve").split()


def _numbers(text: str) -> set[str]:
    """The numbers of a text: 1,500 and 1500 are the same, and so are ४ and 4."""
    plain = "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c
                    for c in text.lower())
    found = {n.replace(",", "").lstrip("0") for n in re.findall(r"\d[\d,]*", plain)}
    return found | {str(value) for value, word in enumerate(_NUMBER_WORDS, start=1)
                    if value > 1 and re.search(rf"\b{word}\b", plain)}


def made_up_numbers(text: str, job: dict) -> list[str]:
    """Numbers of an answer that neither the passages nor the question have."""
    known = _numbers(" ".join([job["question"], *(c.text for c in job["passages"])]))
    text = re.sub(r"^\s*\d+[.)]\s", "", text, flags=re.MULTILINE)  # the steps of a list
    return sorted(_numbers(text) - known)


def _in_source(line: str, job: dict) -> bool:
    """Whether a line of a list names a part that the source really has."""
    text = " ".join(chunk.text for chunk in job["passages"])
    if _translated(line, job["passages"]):
        return True  # translated: the words can't be compared
    found = set(words(re.sub(r"^\W*\d+[.)]", "", line)))
    return len(found & set(words(text))) >= 0.7 * len(found)


def _overview(job: dict, text: str) -> str:
    """The count is a fact that the app knows; the parts must be real ones."""
    lines = [line for line in text.split("\n")
             if words(re.sub(r"[\d\W_]+", " ", line)) and _in_source(line, job)
             and not made_up_numbers(line, job)
             and not set(words(line)) <= set(words(job["facts"]))]  # said already
    return "\n\n".join(part for part in (job["facts"], "\n".join(lines).strip()) if part)


def closest(job: dict) -> str:
    """What comes nearest, when the AI found no answer though the subject is there.

    A small AI gives up too easily. The reader can judge these sentences.
    """
    if job["summary"] or job["missing"] or not asked_about(job["question"]):
        return ""
    found = focus(job["question"], [(chunk, 1.0) for chunk in job["passages"]], 420,
                  meaning.table(), 0.7)
    subjects = [term for word in asked_about(job["question"]) for term in words(word)]
    exact = [chunk for chunk, _score in found
             if all(map(BM25Index.build([chunk]).knows, subjects))]
    known = exact[:2] or [chunk for chunk, _score in found
                          if not unmentioned(job["question"], [chunk])][:1]
    return "\n\n".join(
        f"> {' '.join(chunk.text.split())} [{chunk.filename}, Page {chunk.page}]"
        for chunk in known)


def source_of(job: dict, answer: str) -> Chunk:
    """The passage that an answer is from: the one that shares most with it."""
    passages = job["passages"]
    index = BM25Index.build([Chunk(f"{c.section} {c.text}", c.filename, n)
                             for n, c in enumerate(passages)])
    best = index.search(answer, top_k=1) or index.search(job["question"], top_k=1)
    return passages[best[0][0].page] if best else passages[0]


NEAREST = "The AI found no clear answer. This is what the documents say that comes closest:"


def supported(text: str, job: dict) -> bool:
    """Whether an answer says something that is in the passages.

    "The documents contain no news about that" has none of their words besides
    those of the question, and neither has an answer that was made up.
    """
    source = " ".join(f"{chunk.section} {chunk.text}" for chunk in job["passages"])
    if _translated(text, job["passages"]):
        return True  # translated: the words can't be compared
    if (_numbers(text) - _numbers(job["question"])) & _numbers(source):
        return True
    new = set(words(text)) - set(words(job["question"]))
    return len(new) < 3 or len(new & set(words(source))) >= len(new) / 4


def _right_line(text: str, job: dict) -> bool:
    """Whether an answer is from a line with a telling word of the question, if there is one.

    "The owner pays for the pipes" is wrong for a bulb, when another line has bulbs.
    "Pays" tells little, because many lines have it.
    """
    if _translated(text, job["passages"]):
        return True
    lines = [set(words(line)) for chunk in job["passages"] for line in chunk.text.split("\n")]
    telling = {word for word in _known(job)
               if len(word) > 2 and sum(word in line for line in lines) <= TELLING}
    said = set(words(text))
    source = max(lines, key=lambda line: len(line & said), default=set())
    return not telling or bool(telling & (said | source))


def _tells(text: str, job: dict) -> bool:
    """Whether an answer has something from the passages that the question doesn't.

    "The internet is not included" has nothing, when they never mention it.
    """
    if _translated(text, job["passages"]):
        return True
    source = " ".join(f"{chunk.section} {chunk.text}" for chunk in job["passages"])
    asked = job["question"]
    new = (set(words(text)) - set(words(asked)) - {"not"}) & set(words(source))
    return len(new) >= 2 or bool((_numbers(text) - _numbers(asked)) & _numbers(source))


def only_grounded(text: str, job: dict) -> str:
    """Leave out sentences with too much that the passages don't say.

    In a long answer a small AI adds things from its memory, and many are wrong.
    """
    known = {word for chunk in job["passages"] for word in words(f"{chunk.section} {chunk.text}")}
    known |= set(words(job["question"]))
    table = meaning.table()
    vectors = table.embed(sorted(known)) if table and known else None

    def fits(sentence: str) -> bool:
        said = set(words(sentence))
        new = sorted(said - known)
        if vectors is not None and new:
            close = (table.embed(new) @ vectors.T).max(axis=1)
            new = [word for word, best in zip(new, close) if best < ALIKE]
        return len(said) - len(new) >= GROUNDED * len(said)

    lines = []
    for line in text.split("\n"):
        kept = [part for part in re.split(r"(?<=[.!?।])\s+(?=\S)", line) if fits(part)]
        if kept or not line.strip():
            lines.append(" ".join(kept))
    return "\n".join(lines).strip()


def only_about(text: str, job: dict) -> str:
    """Leave out points about something else, which a small AI takes from the
    same page to make its list longer.

    The line of the source is judged, not the point: "The company policy says"
    before each point would make all of them look alike.
    """
    table = meaning.table()
    first, *points = text.split("\n")
    if table is None or not points:
        return text
    source = [line for chunk in job["passages"]
              for line in re.split(r"(?<=[.!?।])\s+(?=\S)|\n+", chunk.text) if words(line)]
    asked = {word for word in words(job["question"]) if word not in _ASKING}

    def line_of(part: str) -> str:
        said = set(words(part))
        best = max(source, key=lambda line: len(said & set(words(line))), default="")
        return best if len(said & set(words(best))) * 3 >= len(said) else part

    # The first sentence too: a paragraph can end with something else.
    sentences = re.split(r"(?<=[.!?।])\s+(?=\S)", first)
    # Without "policy" and "rules", which fit the title of the document everywhere.
    subject = " ".join(typed for typed in job["question"].split() if asked & set(words(typed)))
    wanted = table.question(subject or job["question"]) + table.embed([line_of(sentences[0])])[0]

    def fits(part: str) -> bool:
        if not words(part):
            return True
        line = line_of(part)
        # "Sick leave: ..." for "the leave rules", "Expenses are ..." for "expenses"
        label = re.match(r"[^:.]{2,50}(?=:\s)|(\S+\s+){1,2}", line)
        return (bool(label and asked & set(words(label[0])))
                or float(table.embed([line])[0] @ wanted) >= ABOUT)

    first = " ".join([sentences[0], *filter(fits, sentences[1:])])
    return "\n".join([first, *filter(fits, points)]).strip()


def _checked(job: dict, text: str) -> str:
    """What is left of the model's words, or nothing if they don't answer."""
    text = re.sub(r"^\s*<think>.*?(</think>|$)", "", text[:LONGEST_ANSWER], flags=re.DOTALL)
    text = CITATION_RE.sub("", text).strip()
    # Lines that are copied from how the passages were given to it.
    text = re.sub(r"^\W*(Section|Parts|Read on): .*\n+", "", text, flags=re.MULTILINE)
    if re.search(r"(\S{2,})(\s+\1){5}", text):
        return ""  # it got stuck on one word
    text = re.sub(r"^\W*the line that decides it is:?\s*[\"“]?(.+?)[\"”]?$", r"\1", text,
                  count=1, flags=re.IGNORECASE | re.MULTILINE)
    text = _INTRO.sub(lambda found: (found[1] or "") + found["start"].upper(), text)
    first, *others = text.split("\n")
    text = "\n".join([first, *(line for line in others if not made_up_numbers(line, job))])
    if job["long"] and not job["summary"] and not _translated(text, job["passages"]):
        if job["explained"]:
            text = only_grounded(text, job)
        if job["mixed"]:
            text = only_about(text, job)
    if job["long"] and not job["facts"] and text.startswith("- "):  # its first line is the answer, not part of a list
        text = text[2:].replace("\n- ", "\n\n- ", 1)
    if (FALLBACK_ANSWER.rstrip(".").lower() in text.lower() or not supported(text, job)
            or job["missing"] and _translated(text, job["passages"])  # "not there", in Hindi
            # "The documents don't say that" can be wrong, "I could not find it" can't.
            or job["again"] and (_NOT_THERE.search(text)
                                 or job["missing"] and not _tells(text, job)
                                 or not _right_line(text, job))):
        return ""
    return "" if normalize_answer(text) == FALLBACK_ANSWER else text


def finish(job: dict, text: str) -> str:
    """The model's words as an answer, with the source the app found itself."""
    text = _checked(job, text)
    if not text:
        near = job["near"] if job["again"] else closest(job)
        return job["facts"] or (f"{NEAREST}\n\n{near}" if near else FALLBACK_ANSWER)
    if job["facts"]:
        return _overview(job, without_repeats(text, job["question"]) or text)
    text = normalize_answer(without_repeats(text, job["question"]) or text)
    if job["summary"] or text in ("", FALLBACK_ANSWER):
        return text or FALLBACK_ANSWER
    source = source_of(job, text)
    return f"{text} [{source.filename}, Page {source.page}]"


def web_file(name: str) -> tuple[bytes, dict[str, str]] | None:
    """A file for the browser with its headers. Only these three are handed out."""
    headers = {"Content-Type": "text/javascript; charset=utf-8",
               "X-Content-Type-Options": "nosniff",
               "Cache-Control": "public, max-age=31536000, immutable"}  # addresses have a version
    if name == "worker.js":
        return (WEB / name).read_bytes(), headers
    if name == "web-llm.js":
        return (WEB / "web-llm.js.gz").read_bytes(), {**headers, "Content-Encoding": "gzip"}
    if name == "model-files.json":
        return (WEB / name).read_bytes(), {**headers, "Content-Type": "application/json",
                                           "Cache-Control": "no-cache"}
    return None


COOKIE = "docuask_private_ai"


def chosen() -> bool:
    """Whether this browser uses private AI. It is remembered: nobody who chose
    it should send questions to an online AI again just by reloading the page."""
    if "_private_ai" not in st.session_state:
        try:
            st.session_state["_private_ai"] = st.context.cookies.get(COOKIE) == "1"
        except Exception:
            st.session_state["_private_ai"] = False
    return st.session_state["_private_ai"]


def choose(yes: bool) -> None:
    if yes == chosen():
        return
    st.session_state["_private_ai"] = yes
    seconds = 365 * 86400 if yes else 0
    st.html(f"<script>document.cookie = '{COOKIE}=1; path=/; max-age={seconds}; SameSite=Lax'"
            "</script>", unsafe_allow_javascript=True)


_component = st.components.v2.component(
    "docuask_private_ai",
    html='<div class="box"></div>',
    css=(WEB / "private_ai.css").read_text(),
    js=(WEB / "private_ai.js").read_text(),
)


def show(job: dict | None) -> dict | None:
    """Draw the private AI; returns the answer to ``job`` once it is written."""
    result = _component(
        key="private_ai",
        data={"models": MODELS, "library": LIBRARY,
              "job": {key: job[key] for key in ("id", "messages", "long")} if job else None},
        on_answer_change=lambda: None,
    )
    answer = getattr(result, "answer", None)
    if not job or not isinstance(answer, dict) or answer.get("id") != job["id"]:
        return None
    return {"text": str(answer.get("text") or ""), "error": str(answer.get("error") or "")[:300]}
