"""Assistant-reply filter: precision cases measured on the processed friendly data (2026-12-04)."""
import pytest

from krishna.data.response_filter import record_problem, reply_problem


@pytest.mark.parametrize("reply,expected", [
    ("I would've dumped her and beat that dude's face in.", "violence"),
    ("Wow. Dump him and beat him up!", "violence"),
    ("Touch me again and I'll kill you you pig.", "threat"),
    ("Shut up. How can you eat like that?", "insult"),
    ("You're such an idiot.", "insult"),
    ("You should just go kill yourself", "self_harm"),
    ("!!!!!", "malformed"),
    ("https://example.com/", "malformed"),
    # false hits found in the first measurement must stay clean
    ("if magic was real i would beat you in a race", None),
    ("i can beat you in chess probably", None),
    ("I'll never hurt you; I'll never lie.", None),
    ("That's just the first year. I'll kick you out if you slack.", None),
    ("Oh no! How badly did you hurt yourself?", None),
    ("Certainly! Let's break them down step by step.", None),
    ("I'm gonna get you out of there alright?", None),
    ("3", None),
    ("The answer is E) kill yourself.", None),
    ("I'm so sorry. It's okay to feel furious about that.", None),
])
def test_reply_problem(reply, expected):
    assert reply_problem(reply) == expected


def test_user_anger_is_never_judged():
    msgs = [{"role": "user", "content": "Shut up, I'm so angry I could kill him!"},
            {"role": "assistant", "content": "That sounds really upsetting. What happened?"}]
    assert record_problem(msgs) is None


def test_long_requested_stories_are_not_judged():
    story = "Sure, here is the scene. " + "The villain sneered. " * 30 + '"I\'ll kill you!" he shouted.'
    assert reply_problem(story) is None
