from app.pipeline.conversation import Conversation, estimate_tokens


def fill(conv, n, size=400):
    for i in range(n):
        (conv.add_user if i % 2 == 0 else conv.add_assistant)(f"{i}:" + "x" * size)


def test_estimate_is_higher_for_devanagari_than_ascii_of_same_length():
    assert estimate_tokens("नमस्ते दोस्त कैसे हो") > estimate_tokens("hello friend how are you")


def test_under_budget_nothing_is_dropped():
    c = Conversation(token_budget=3000)
    fill(c, 4)
    assert c.trim() == 0 and len(c.messages) == 4


def test_over_budget_drops_oldest_and_keeps_newest_and_starts_with_user():
    c = Conversation(token_budget=450)  # ~104 tokens per message
    fill(c, 10)
    c.trim()
    msgs = c.messages
    assert msgs[-1]["content"].startswith("9:")  # newest kept
    assert msgs[0]["role"] == "user"  # API requires a user-first history
    assert c.tokens() <= 450 and c.dropped > 0
    roles = [m["role"] for m in msgs]
    assert all(a != b for a, b in zip(roles, roles[1:]))  # still alternating


def test_single_huge_message_is_kept_not_dropped_to_empty():
    c = Conversation(token_budget=10)
    c.add_user("y" * 5000)
    assert c.trim() == 0 and len(c.messages) == 1


def test_for_request_trims_and_returns_a_copy():
    c = Conversation(token_budget=300)
    fill(c, 8)
    sent = c.for_request()
    assert sent == c.messages and sent is not c.messages
    sent[0]["content"] = "mutated"
    assert c.messages[0]["content"] != "mutated"


def test_discard_last_user_only_removes_a_trailing_user_message():
    c = Conversation()
    c.add_user("q1")
    c.add_assistant("a1")
    assert c.discard_last_user() is None and len(c.messages) == 2
    c.add_user("q2")
    assert c.discard_last_user() == "q2" and len(c.messages) == 2
