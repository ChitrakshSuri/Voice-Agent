import random
import re

import pytest

from app.pipeline.chunker import SentenceChunker, clean_chunk


def by_char(text, **kw):
    c = SentenceChunker(**kw)
    out = []
    for ch in text:
        out += c.feed(ch)
    return out + c.finish()


def whole(text, **kw):
    c = SentenceChunker(**kw)
    return c.feed(text) + c.finish()


def by_random(text, seed, **kw):
    rnd, c, out, i = random.Random(seed), SentenceChunker(**kw), [], 0
    while i < len(text):
        k = rnd.randint(1, 9)
        out += c.feed(text[i:i + k])
        i += k
    return out + c.finish()


def chunks(text, **kw):
    """Chunks for `text`, asserting the result is identical however the text is split."""
    a = whole(text, **kw)
    assert by_char(text, **kw) == a, "character-by-character differs from all-at-once"
    return a


NO_EARLY = {"first_chunk_min_words": 10_000}  # disable the first-chunk comma flush

# ---------------- sentence boundaries ----------------
@pytest.mark.parametrize("text, expected", [
    ("Hello there. How are you? I am fine!", ["Hello there.", "How are you?", "I am fine!"]),
    ("One. Two. Three.", ["One.", "Two.", "Three."]),
    ("Really?! Yes!!", ["Really?!", "Yes!!"]),
    ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
    ("(It works.) Next one.", ["(It works.)", "Next one."]),
    ("No punctuation at the end", ["No punctuation at the end"]),
    ("   ", []),
    ("", []),
])
def test_basic_sentences(text, expected):
    assert chunks(text, **NO_EARLY) == expected


@pytest.mark.parametrize("text, expected", [
    ("नमस्ते। आप कैसे हैं? मैं ठीक हूँ।", ["नमस्ते।", "आप कैसे हैं?", "मैं ठीक हूँ।"]),
    ("मैं ठीक हूँ।अगला वाक्य।", ["मैं ठीक हूँ।", "अगला वाक्य।"]),  # danda needs no space after it
    ("आज मौसम अच्छा है, लेकिन कल बारिश होगी। छाता रखना!", ["आज मौसम अच्छा है, लेकिन कल बारिश होगी।", "छाता रखना!"]),
    ("Mujhe batao. Kya haal hai? ठीक है। Thanks!", ["Mujhe batao.", "Kya haal hai?", "ठीक है।", "Thanks!"]),
    ("Meeting 3.5 baje hai। Dr. Rao आएँगे।", ["Meeting 3.5 baje hai।", "Dr. Rao आएँगे।"]),
])
def test_hindi_and_mixed_text(text, expected):
    assert chunks(text, **NO_EARLY) == expected


@pytest.mark.parametrize("text", [
    "Dr. Smith is here. Next.", "Mr. Jones left. Next.", "Mrs. Jones left. Next.", "Ms. Lee spoke. Next.",
    "Prof. Rao teaches. Next.", "St. Mary church. Next.", "Cats vs. dogs is old. Next.",
    "Use fruit, e.g. apples. Next.", "That is, i.e. the end. Next.", "Apples, pears, etc. are fine. Next.",
    "Come at 5 a.m. sharp. Next.", "Come at 5 p.m. sharp. Next.", "dr. smith is here. Next.", "DR. SMITH is here. Next.",
])
def test_abbreviations_do_not_split(text):
    first_sentence, second = text.rsplit(". Next.", 1)[0] + ".", "Next."
    assert chunks(text, **NO_EARLY) == [first_sentence, second]


@pytest.mark.parametrize("text, expected", [
    ("A. P. J. Abdul Kalam was a scientist. He was loved.", ["A. P. J. Abdul Kalam was a scientist.", "He was loved."]),
    ("I met J. K. Rowling. Nice.", ["I met J. K. Rowling.", "Nice."]),
    ("The U.S. economy grew. Fine.", ["The U.S. economy grew.", "Fine."]),
])
def test_initials_do_not_split(text, expected):
    assert chunks(text, **NO_EARLY) == expected


@pytest.mark.parametrize("text, expected", [
    ("It costs 3.5 dollars. Cheap.", ["It costs 3.5 dollars.", "Cheap."]),
    ("Pi is 3.14159 roughly. Yes.", ["Pi is 3.14159 roughly.", "Yes."]),
    ("You owe 1,000.50 rupees. Pay.", ["You owe 1,000.50 rupees.", "Pay."]),
    ("You owe 1,00,000.75 rupees. Pay.", ["You owe 1,00,000.75 rupees.", "Pay."]),
    ("It is 1,000. Next.", ["It is 1,000.", "Next."]),  # a real full stop after a number does split
])
def test_numbers_and_separators(text, expected):
    assert chunks(text, **NO_EARLY) == expected


@pytest.mark.parametrize("text, expected", [
    ("Visit example.com for more. Thanks.", ["Visit example.com for more.", "Thanks."]),
    ("Go to https://www.example.com/a.b/c?x=1.5 now. Bye.", ["Go to https://www.example.com/a.b/c?x=1.5 now.", "Bye."]),
    ("Mail john.doe@example.co.in today. Bye.", ["Mail john.doe@example.co.in today.", "Bye."]),
    ("See example.com. Then go.", ["See example.com.", "Then go."]),  # sentence-final URL still ends the sentence
])
def test_urls_and_emails_do_not_split(text, expected):
    assert chunks(text, **NO_EARLY) == expected


@pytest.mark.parametrize("text, expected", [
    ("Well... I think so. Yes.", ["Well...", "I think so.", "Yes."]),
    ("Well… I think so.", ["Well…", "I think so."]),
    ("Hmm.... ok", ["Hmm....", "ok"]),
    ("Wait...what", ["Wait...what"]),  # no whitespace after: not a boundary
    ("The end...", ["The end..."]),
])
def test_ellipsis(text, expected):
    assert chunks(text, **NO_EARLY) == expected


def test_a_trailing_dot_waits_for_the_next_char_and_finish_resolves_it():
    c = SentenceChunker(**NO_EARLY)
    assert c.feed("The value is 3.") == []  # could still become 3.5
    assert c.feed("5 today") == []
    assert c.feed(". ") == ["The value is 3.5 today."]
    assert c.feed("Done.") == []  # the end of the stream decides
    assert c.finish() == ["Done."]


def test_example_dot_com_arriving_in_pieces_is_not_split():
    c = SentenceChunker(**NO_EARLY)
    out = c.feed("Open example.") + c.feed("com now. Ok")
    assert out == ["Open example.com now."]


# ---------------- early first chunk ----------------
def test_first_chunk_flushes_at_comma_after_min_words():
    text = "Well, the answer to your question is, honestly, quite simple. And that is all, really, yes."
    assert chunks(text) == ["Well, the answer to your question is,", "honestly, quite simple.", "And that is all, really, yes."]


def test_comma_before_min_words_does_not_flush():
    assert chunks("Yes, sure, I can help you with that today. Ok.") == ["Yes, sure, I can help you with that today.", "Ok."]


def test_later_chunks_do_not_use_the_early_flush():
    out = chunks("Short one. This second sentence has a comma, and many many words in it, so be it.")
    assert out == ["Short one.", "This second sentence has a comma, and many many words in it, so be it."]


def test_min_words_is_configurable():
    assert chunks("One two, three four five.", first_chunk_min_words=2) == ["One two,", "three four five."]
    assert chunks("One two, three four five.", first_chunk_min_words=3) == ["One two, three four five."]


@pytest.mark.parametrize("mark", [";", ":", "—"])
def test_other_clause_breaks_count_for_the_first_chunk(mark):
    gap = "" if mark == "—" else " "
    out = chunks(f"There are six words right here{mark}{gap}and then some more words follow.")
    assert out[0].endswith(mark) and len(out) == 2


def test_comma_in_a_number_is_not_a_clause_break():
    assert chunks("It costs 1,000 rupees in total for you today, friend.") == ["It costs 1,000 rupees in total for you today,", "friend."]


def test_hindi_first_chunk_comma_flush():
    out = chunks("आज मौसम बहुत ही अच्छा है, इसलिए हम बाहर चलेंगे।")
    assert out == ["आज मौसम बहुत ही अच्छा है,", "इसलिए हम बाहर चलेंगे।"]


def test_first_flag_resets_for_the_next_answer():
    c = SentenceChunker()
    c.feed("A b c d e f, g.")
    c.finish()
    assert c.feed("One two three four five six, seven eight.") == ["One two three four five six,"]


# ---------------- safety valve ----------------
def test_long_text_without_punctuation_flushes_at_last_whitespace():
    text = " ".join(["word"] * 80)  # 399 chars, no punctuation
    out = chunks(text, max_chunk_chars=50, **NO_EARLY)
    assert all(len(c) <= 50 for c in out) and len(out) > 5
    assert " ".join(out) == text  # nothing lost, cut only at spaces (no half words)


def test_valve_hard_cuts_when_there_is_no_whitespace_at_all():
    out = chunks("x" * 120, max_chunk_chars=50, **NO_EARLY)
    assert [len(c) for c in out] == [50, 50, 20]


def test_valve_does_not_fire_when_a_sentence_ends_in_time():
    assert chunks("Short. " * 3, max_chunk_chars=50, **NO_EARLY) == ["Short."] * 3


def test_valve_default_is_200():
    out = chunks(" ".join(["abcd"] * 100), **NO_EARLY)  # 499 chars
    assert max(len(c) for c in out) <= 200 and len(out) == 3


# ---------------- newlines / markdown / emoji ----------------
@pytest.mark.parametrize("raw, expected", [
    ("**bold** text", "bold text"),
    ("*italic* text", "italic text"),
    ("***both*** text", "both text"),
    ("__bold__ and _italic_", "bold and italic"),
    ("snake_case_name stays", "snake_case_name stays"),
    ("~~gone~~ text", "gone text"),
    ("# Heading", "Heading"),
    ("### Third level", "Third level"),
    ("- bullet item", "bullet item"),
    ("* star bullet", "star bullet"),
    ("+ plus bullet", "plus bullet"),
    ("• dot bullet", "dot bullet"),
    ("1. numbered item", "numbered item"),
    ("12) paren numbered", "paren numbered"),
    ("> quoted text", "quoted text"),
    ("Use `print()` here", "Use print() here"),
    ("```python", ""),
    ("```", ""),
    ("---", ""),
    ("See [the docs](https://example.com/x) now", "See the docs now"),
    ("![alt text](http://x.y/i.png)", "alt text"),
    ("Great 😀 job 🎉!", "Great job !"),
    ("Hi 👍🏽 there 👨‍👩‍👧 ok ❤️ fine ✅", "Hi there ok fine"),
    ("Flag 🇮🇳 here 1️⃣ ok", "Flag here ok"),
    ("  too    many \t spaces  ", "too many spaces"),
    ("😀🎉", ""),
    ("...", ""),
    ("नमस्ते 😀 दोस्त", "नमस्ते दोस्त"),
    ("क्‍ष and क्‌ष", "क्‍ष and क्‌ष"),  # ZWJ / ZWNJ inside Devanagari must survive
])
def test_clean_chunk(raw, expected):
    assert clean_chunk(raw) == expected


def test_markers_are_only_markup_at_the_start_of_a_line():
    assert clean_chunk("Ok - fine", line_start=False) == "Ok - fine"
    assert clean_chunk("- item", line_start=False) == "- item"
    assert clean_chunk("3. thing", line_start=False) == "3. thing"


def test_markdown_list_and_headings_stream():
    text = "# Plan\nHere is the plan:\n- first do this\n- then do that\n1. step one\n2. step two\n**Done** now."
    assert chunks(text, **NO_EARLY) == [
        "Plan", "Here is the plan:", "first do this", "then do that", "step one", "step two", "Done now."]


def test_code_fence_lines_are_dropped_and_blank_lines_ignored():
    assert chunks("Try this:\n```python\nprint(1)\n```\n\nThat is it.", **NO_EARLY) == [
        "Try this:", "print(1)", "That is it."]


def test_numbered_item_period_is_not_a_sentence_end():
    assert chunks("1. First point here.\n2. Second one.", **NO_EARLY) == ["First point here.", "Second one."]
    assert chunks("I counted to 3. Then stopped.", **NO_EARLY) == ["I counted to 3.", "Then stopped."]


def test_emphasis_split_across_chunks_leaves_no_stray_marks():
    out = chunks("This is *very. Important* stuff.", **NO_EARLY)
    assert all("*" not in c for c in out) and " ".join(out) == "This is very. Important stuff."


def test_never_returns_empty_chunks():
    for text in ["...\n", "😀 😀.", "- \n- \n", "```\n```", "\n\n\n", ". . .", "—", "**", "! ? !"]:
        for out in (whole(text), by_char(text)):
            assert all(c.strip() for c in out), (text, out)


# ---------------- property tests ----------------
SAMPLES = [
    "Hello there. How are you today? I am doing great! Thanks for asking.",
    "Dr. A. P. J. Abdul Kalam was born in 1931. He became president in 2002, and he was loved.",
    "The total is 1,000.50 rupees, which is about 12.5 dollars. Visit example.com or mail me@x.org. Bye!",
    "Well... that is hard. Hmm… maybe. Let me think, carefully, about the answer to your question today.",
    "नमस्ते। मैं आपकी मदद कर सकता हूँ। आज आप क्या जानना चाहते हैं, बताइए?",
    "Aap kaise hain? Mujhe batao ki kal meeting kitne baje hai, aur kaun kaun aa raha hai। Thanks!",
    "Come at 5 p.m. sharp, i.e. not late, e.g. by 5:05. Cats vs. dogs? Mr. Rao says etc. is fine.",
    "Line one is here.\nLine two is here!\nLine three has no end",
    "This one has no punctuation at all but it keeps going and going and going and going and going "
    "and going and going and going and going and going and going and going and going and going on",
    "Short. A. B. C. Why? Because. Yes!",
    "(Quoted) \"stuff.\" 'More.' Fine.",
]
SETTINGS = [{}, NO_EARLY, {"first_chunk_min_words": 2, "max_chunk_chars": 40}, {"max_chunk_chars": 25}]


def normalise(s):
    return re.sub(r"\s+", " ", s).strip()


def reference(text):
    """The cleaned full text: each line cleaned on its own, then joined."""
    return normalise(" ".join(clean_chunk(line) for line in text.split("\n")))


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("kw", SETTINGS)
def test_joined_chunks_equal_cleaned_text_nothing_lost_or_duplicated(text, kw):
    out = chunks(text, **kw)
    assert normalise(" ".join(out)) == reference(text)


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("kw", SETTINGS)
def test_random_delta_sizes_give_identical_chunks(text, kw):
    expected = whole(text, **kw)
    for seed in range(40):
        assert by_random(text, seed, **kw) == expected, f"seed {seed}"


def test_markdown_heavy_text_is_also_split_independent():
    text = "# Title\n**Bold, with a comma** and more words follow here. Next *one*!\n- a bullet, here\n```js\nx=1\n```\nEnd 😀."
    expected = whole(text)
    assert by_char(text) == expected
    for seed in range(40):
        assert by_random(text, seed) == expected


def test_fuzz_random_punctuation_soup_is_split_independent():
    rnd = random.Random(7)
    pieces = ["a", "word", "Dr", ".", ". ", ", ", "?", "! ", " ", "\n", "।", "…", "3.5", "e.g.", "x@y.com", "**", "`", "😀", "नमस्ते", "-", "1."]
    for _ in range(200):
        text = "".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 60)))
        kw = rnd.choice(SETTINGS)
        expected = whole(text, **kw)
        assert by_char(text, **kw) == expected, repr(text)
        assert by_random(text, rnd.randint(0, 99), **kw) == expected, repr(text)
        assert all(c.strip() for c in expected)


# ---------------- reset ----------------
def test_reset_mid_stream_discards_pending_text():
    c = SentenceChunker(**NO_EARLY)
    assert c.feed("This sentence is not finished and never will b") == []
    assert c.pending
    c.reset()
    assert c.pending == "" and c.finish() == []  # nothing resurfaces
    assert c.feed("Fresh start. ") == ["Fresh start."]


def test_reset_discards_a_pending_dot_too():
    c = SentenceChunker()
    c.feed("Half done.")
    c.reset()
    assert c.feed(" Next. ") == ["Next."]


def test_finish_makes_the_chunker_reusable():
    c = SentenceChunker(**NO_EARLY)
    assert c.feed("First answer") + c.finish() == ["First answer"]
    assert c.feed("Second answer.") + c.finish() == ["Second answer."]
