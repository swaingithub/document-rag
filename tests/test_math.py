import app


def test_standard_delimiters():
    out = app.normalize_math(r"See \[ x + y = 2 \] and \( z = 1 \)")
    assert "$$\nx + y = 2\n$$" in out
    assert "$z = 1$" in out


def test_bare_environment():
    out = app.normalize_math(
        r"[ \begin{aligned} x &= 1 \\ y &= 2 \end{aligned} ]"
    )
    assert out.strip().startswith("$$")
    assert "\\begin{aligned}" in out
    assert "$$\n$$" not in out


def test_line_break_spacing_preserved():
    out = app.normalize_math(r"[ \begin{cases} a & b \\[2pt] c & d \end{cases} ]")
    assert "[2pt]" in out


def test_existing_math_untouched():
    raw = r"Given $x_1 = 5$ and $$\int_0^1 f(x)\,dx$$ done"
    assert app.normalize_math(raw) == raw


def test_citations_are_not_treated_as_math():
    out = app.format_citations("See [my_notes.pdf, Page 3] .")
    assert "cite-pill" in out
    assert "my_notes.pdf" in out
    assert "$" not in out
    assert "] ." not in out


def test_answer_normalization():
    assert (
        app.normalize_answer("I could not find information about that.")
        == app.FALLBACK_ANSWER
    )
    cited = "It is 5. [doc.pdf, Page 1]"
    assert app.normalize_answer(cited) == cited
