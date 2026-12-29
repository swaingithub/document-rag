"""Documents and questions that aren't in English."""

import json
from pathlib import Path
from types import SimpleNamespace

import docx
import openai
import pytest

import app as app_module
import helpers
import llm
import pdf
import storage
from language import (
    asks_for_summary, document_terms, normalize, scripts_in, split_long_words, squeeze, words,
)
from llm import heuristic_intent, other_language, plan_query, rewrite_question
from retrieval import BM25Index, Chunk, gather

DATA = Path(__file__).parent / "data"

HINDI = [
    "प्रत्येक कर्मचारी को वर्ष में २० दिन की सवैतनिक छुट्टी मिलती है।",
    "यात्रा भत्ता तीस दिनों के भीतर दिया जाता है। बिल की मूल प्रति जमा करें।",
    "चिकित्सा बीमा कर्मचारी और उसके परिवार के चार सदस्यों के लिए मान्य है।",
]
ODIA = [
    "ପ୍ରତ୍ୟେକ କର୍ମଚାରୀଙ୍କୁ ବର୍ଷରେ ୨୦ ଦିନର ଛୁଟି ମିଳିଥାଏ।",
    "ଯାତ୍ରା ଭତ୍ତା ତିରିଶ ଦିନ ମଧ୍ୟରେ ଦିଆଯାଏ। ମୂଳ ବିଲ୍ ଦାଖଲ କରନ୍ତୁ।",
    "ଚିକିତ୍ସା ବୀମା କର୍ମଚାରୀ ଓ ପରିବାରର ଚାରି ଜଣ ସଦସ୍ୟଙ୍କ ପାଇଁ ପ୍ରଯୁଜ୍ୟ।",
]


def first(texts, question):
    index = BM25Index.build([Chunk(t, "f", n) for n, t in enumerate(texts)])
    found = gather(index, [question])
    return found[0][0].page if found else None


@pytest.mark.parametrize("texts, question, page", [
    (HINDI, "मुझे साल में कितनी छुट्टियाँ मिलेंगी?", 0),
    (HINDI, "यात्रा का भत्ता कब मिलता है?", 1),
    (HINDI, "बीमा में परिवार के कितने सदस्य हैं?", 2),
    (ODIA, "ମୋତେ ବର୍ଷକୁ କେତେ ଛୁଟି ମିଳିବ?", 0),
    (ODIA, "ଯାତ୍ରାଭତ୍ତା କେବେ ମିଳେ?", 1),
    (ODIA, "ପରିବାରର ସଦସ୍ୟମାନଙ୍କର ବୀମା", 2),
    (["कर्मचा री नि यमा वली", "छुट्टि यों के लि ए आवेदन"], "छुट्टियों के लिए आवेदन", 1),  # as in some PDFs
    (["कर्मचा री नि यमा वली", "छुट्टि यों के लि ए आवेदन"], "कर्मचारी नियमावली", 0),
    (["员工每年有二十天年假", "差旅费在三十天内报销"], "年假有几天", 0),
    (["พนักงานมีวันลาพักร้อนยี่สิบวัน", "ค่าเดินทางจ่ายภายในสามสิบวัน"], "ค่าเดินทาง", 1),
    (["Сотрудникам положен отпуск двадцать дней", "Расходы на поездки"], "сколько дней отпуска", 0),
    (["للموظف إجازة عشرون يوما", "بدل السفر خلال ثلاثين يوما"], "بَدَل السَّفَر", 1),
    (["Der Urlaub beträgt 20 Tage", "Die Prüfung für Schüler"], "PRUFUNG", 1),
])
def test_finds_the_right_text(texts, question, page):
    assert first(texts, question) == page


def test_one_spelling():
    assert normalize("हिन्दी") == normalize("हिंदी") == normalize("हिँदी")
    assert normalize("ज़रूरी") == normalize("जरूरी")
    assert normalize("२०") == normalize("୨୦") == normalize("٢٠") == "20"
    assert normalize("Résumé") == "resume" and normalize("ＡＢＣ") == "abc"
    assert words("कर्मचारी की छुट्टी कब है?") == ["कर्मचारी", "छुट्टी"]
    assert squeeze("कर्मचा री नियम for all staff") == "कर्मचारीनियम for all staff"


def test_english_is_split_as_before():
    text = "The meals, policies and GPT-4 expenses of a class: 20% (v2.0) snake_case"
    expected = ["meal", "policy", "gpt", "4", "expense", "class", "20", "v2", "0", "snake", "case"]
    assert words(text) == document_terms(text) == expected
    assert document_terms(text + " …") == expected  # a stray sign changes nothing


def test_scripts():
    assert scripts_in(HINDI) == ("DEVANAGARI",) and scripts_in(ODIA) == ("ORIYA",)
    assert scripts_in(["The rate α is small and β is 0.9 in this long English text"]) == ("LATIN",)
    assert set(scripts_in([*HINDI, "An English page about travel and leave " * 5])) == {
        "DEVANAGARI", "LATIN"}
    assert scripts_in([]) == scripts_in(["123 !"]) == ()


def test_summary_requests():
    for question in ("इस दस्तावेज़ का सारांश दो", "ଏହାର ସାରାଂଶ ଦିଅ", "总结这份文件",
                     "Haz un resumen", "Bitte eine Zusammenfassung"):
        assert heuristic_intent(question) == "summary", question
    for question in ("छुट्टी कितनी है", "What does the resume say about Python?"):
        assert not asks_for_summary(question), question


# --- questions in another language than the documents ------------------------

def test_other_language_is_noticed():
    index = BM25Index.build([Chunk(t, "f", 1) for t in HINDI])
    english = "How many days of paid leave does every employee get?"
    assert other_language(english, index.scripts) and plan_query(english, [], index) is None
    assert plan_query("प्रत्येक कर्मचारी को वर्ष में कितने दिन छुट्टी मिलती है?", [], index)
    latin = BM25Index.build([Chunk("Every employee gets 20 days of paid leave", "f", 1)])
    assert not other_language(english, latin.scripts)
    assert other_language("कितनी छुट्टी मिलती है?", latin.scripts)


def test_translation_is_requested_only_when_needed(monkeypatch):
    sent = []

    def client(*_args, **_kwargs):
        def create(**kwargs):
            sent.append(kwargs["messages"][-1]["content"])
            raise RuntimeError("offline")
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(openai, "OpenAI", client)
    for scripts in (("DEVANAGARI",), ("LATIN",)):
        rewrite_question("How much leave do we get?", [], "key", "m", "https://x.test/v1",
                         provider="Custom", scripts=scripts)
    assert "WRITTEN IN: Hindi/Marathi" in sent[0]
    assert len(sent) > 1 and "WRITTEN IN" not in sent[-1]


def test_english_question_about_hindi_documents(monkeypatch):
    ws, token = helpers.space(docs=False)
    for n, text in enumerate(HINDI):
        helpers.add_file(ws, f"{n}.txt", text)
    asked = {}

    def rewrite(question, *_args, scripts=(), **_kwargs):
        asked["scripts"] = scripts
        return {"standalone_query": question, "intent": "qa", "rewritten": True,
                "query_variants": asked["variants"]}

    def answer(_key, _model, messages, *_args, **_kwargs):
        asked["context"] = messages[-1]["content"]
        yield "20 days [0.txt, Page 1]."

    monkeypatch.setattr(llm, "rewrite_question", rewrite)
    monkeypatch.setattr(llm, "generate_answer", answer)
    app = helpers.use_local_model(helpers.with_token(ws, token))
    asked["variants"] = ["कर्मचारी सवैतनिक छुट्टी दिन", "वार्षिक छुट्टी"]
    app.chat_input[0].set_value("How many days of paid leave do we get?").run()
    assert not app.exception and asked["scripts"] == ("DEVANAGARI",)
    sources = storage.messages(ws, app.session_state["chat_id"])[-1]["sources"]
    assert sources[0][0].filename == "0.txt" and "छुट्टी" in asked["context"]
    asked["variants"] = ["nothing"]
    app.chat_input[0].set_value("Which colour does the building have?").run()
    assert "Hindi/Marathi" in storage.messages(ws, app.session_state["chat_id"])[-1]["note"]


# --- reading files -----------------------------------------------------------

def test_hindi_pdf():
    pages = app_module.extract_pages("h.pdf", (DATA / "hindi.pdf").read_bytes())
    assert len(pages) == 10
    text = squeeze(" ".join(t for _n, t in pages))
    for word in ("कर्मचारी", "छुट्टियों", "यात्रा", "त्यागपत्र", "क्रेडिट", "प्रमाणपत्र"):
        assert normalize(word) in text, word


def test_odia_pdf():
    [(_n, text)] = app_module.extract_pages("o.pdf", (DATA / "odia.pdf").read_bytes())
    for word in ("ପ୍ରତ୍ୟେକ", "କର୍ମଚାରୀଙ୍କୁ", "ପୂର୍ବରୁ"):
        assert normalize(word) in squeeze(text), word


def test_pdfs_are_read_by_several_people_at_once():
    from concurrent.futures import ThreadPoolExecutor

    data = (DATA / "hindi.pdf").read_bytes()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _i: pdf.read_pdf(data), range(16)))
    assert all(r == results[0] for r in results)


def test_uploads_are_read_apart_with_the_same_result(monkeypatch):
    monkeypatch.setattr(pdf, "ALONE_BYTES", 0)
    for name in ("hindi.pdf", "odia.pdf"):
        data = (DATA / name).read_bytes()
        assert pdf.read_upload(data) == pdf.read_pdf(data)
    with pytest.raises(ValueError):
        pdf.read_upload(b"%PDF-1.4 nonsense")
    # One reader that runs out of memory or time isn't the end.
    real = pdf._ask_reader
    monkeypatch.setattr(pdf, "_ask_reader", lambda name, data, seconds:
                        {} if name == "pypdf" else real(name, data, seconds))
    assert len(pdf.read_upload(data)) == len(pdf.read_pdf(data))
    monkeypatch.setattr(pdf, "_ask_reader", lambda *_: {})
    with pytest.raises(ValueError, match="too large for this server"):
        pdf.read_upload(data)


def test_broken_pdf_is_an_error():
    with pytest.raises(Exception):
        pdf.read_pdf(b"%PDF-1.4 nonsense")


def test_old_fonts_are_explained(monkeypatch, tmp_path):
    problem = pdf.old_font_problem
    assert "KrutiDev010" in problem(["ABCDEF+KrutiDev010"], "deZpkjh fu;ekoyh")
    assert problem(["KrutiDev010"], HINDI[0]) is None  # real text, only the look is old
    assert problem(["Mangal", "Arial"], "Plain English") is None
    document = docx.Document()
    document.add_paragraph("").add_run("deZpkjh fu;ekoyh").font.name = "Kruti Dev 010"
    document.save(tmp_path / "old.docx")
    with pytest.raises(ValueError, match="old font"):
        app_module.extract_pages("old.docx", (tmp_path / "old.docx").read_bytes())


def test_text_without_spaces_is_cut_into_passages():
    long = "员工每年有二十天年假。" * 400
    chunks = app_module.chunk_pages([(1, long)], "c.txt")
    assert len(chunks) > 1 and max(len(c.text) for c in chunks) <= 350 * 6
    assert long.startswith(chunks[0].text) and " " not in chunks[0].text
    english = "one two  three\nfour"
    assert "".join(split_long_words(english)).strip() == "one two three four"


def test_index_stays_small():
    index = BM25Index.build([Chunk(" ".join(HINDI) * 5, "f", n) for n in range(50)])
    assert index.rows.nbytes + index.counts.nbytes < 200_000
    assert json.dumps(index.scripts)


def test_the_language_of_a_question_with_english_terms():
    from language import language_of
    for question in ("garbage collection क्या है?", "Node.js क्या है", "iPhone की कीमत क्या है?"):
        assert language_of(question).startswith("Hindi"), question
    for question in ("What does नमस्ते mean?", "Explain धारा 370 in simple words", "What is नमस्ते?", ""):
        assert language_of(question) == "", question
