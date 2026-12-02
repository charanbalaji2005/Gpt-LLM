"""Tiny offline demo corpus, written in the SAME raw formats Kaggle gives you
(CSV, JSONL, TXT transcripts). Purpose: verify the whole pipeline end-to-end
in minutes without Kaggle. It is far too small to make a good model.
"""
from __future__ import annotations

import csv
import json
import random

from krishna.config import RAW_DIR

FRIENDLY = [
    ("Hey, how are you?", "Hey! I'm doing well. How's your day going?"),
    ("Bro, I finally completed my project.", "Nice! What was the hardest part to finish?"),
    ("The CUDA optimization was difficult.", "Was it memory management or getting the kernels faster?"),
    ("I am feeling a bit stressed about exams.", "That sounds tough. Which subject is worrying you most?"),
    ("I got selected for the internship!", "That's awesome, congrats! When do you start?"),
    ("Can you tell me a joke?", "Why did the programmer quit? Because they didn't get arrays."),
    ("I'm bored.", "Want to try something new? We could plan a small coding challenge."),
    ("Good night!", "Good night! Sleep well and talk tomorrow."),
    ("I failed my test today.", "I'm sorry. One test doesn't define you. What went wrong?"),
    ("What should I learn next, Python or C++?", "Depends on your goal. For ML, Python first; for DSA contests, C++."),
    ("Namaste! Kaise ho?", "Namaste! Main theek hoon. Aap kaise ho?"),
    ("Hi, ela unnavu?", "Bagunnanu! Nuvvu ela unnavu?"),
]
STORIES = [
    "Once upon a time, a small robot wanted to learn how to talk. Every day it listened to people "
    "in the park. It learned that friends ask questions and listen to the answers.",
    "Ravi loved solving puzzles. One evening he found a strange box with numbers on it. He added "
    "the numbers, found a pattern, and the box opened to reveal a note: keep learning.",
    "A transformer reads tokens and uses attention to decide which earlier words matter most. "
    "Training adjusts its weights so the next word becomes easier to predict.",
    "The sun rose over Hyderabad. Students hurried to college, talking about exams, cricket and food.",
]
INFO = [
    ("What is a stack?", "A stack is a last-in, first-out data structure.",
     "A stack is a linear data structure that follows the last-in, first-out (LIFO) principle."),
    ("What is photosynthesis?", "It is how plants turn light, water and CO2 into sugar and oxygen.",
     "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide "
     "to produce glucose and oxygen."),
    ("What does a GPU do?", "A GPU runs many simple calculations in parallel, which suits graphics and ML.",
     "A graphics processing unit performs many arithmetic operations in parallel."),
]
CODE = [
    ("Write a Python function to reverse a string.",
     "```python\ndef reverse(s):\n    return s[::-1]\n```"),
    ("Write a Python function that returns the maximum of a list.",
     "```python\ndef maximum(xs):\n    best = xs[0]\n    for x in xs:\n        if x > best:\n            best = x\n    return best\n```"),
    ("Explain binary search.",
     "Binary search halves a sorted range each step, so it runs in O(log n) time."),
    ("What is the time complexity of bubble sort?", "Bubble sort is O(n^2) in the worst case."),
]


def write_demo(seed: int = 0, n_math: int = 120) -> None:
    rnd = random.Random(seed)
    # friendly -> CSV with question/answer columns, repeated with small variations
    d = RAW_DIR / "friendly" / "demo__friendly_chat"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "chat.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])
        for i in range(30):
            for q, a in FRIENDLY:
                w.writerow([q if i == 0 else f"{q} ({i})", a])
    # friendly multi-turn -> speaker transcript TXT
    with open(d / "transcript.txt", "w", encoding="utf-8") as f:
        for i in range(40):
            f.write(f"Human 1: Hi there, round {i}!\nHuman 2: Hey! What's up?\n"
                    f"Human 1: Just finished coding.\nHuman 2: Nice, what did you build?\n\n")
    # pretrain -> TXT paragraphs
    d = RAW_DIR / "pretrain" / "demo__stories"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "stories.txt", "w", encoding="utf-8") as f:
        names = ["Ravi", "Anu", "Kiran", "Meera", "Arjun", "Sita", "Rahul", "Divya", "Teja", "Lakshmi"]
        places = ["the park", "the library", "Hyderabad", "the lab", "the market", "the beach", "college"]
        things = ["a robot", "an old book", "a puzzle box", "a laptop", "a kite", "a map", "a guitar"]
        feels = ["happy", "curious", "nervous", "excited", "tired", "proud", "surprised"]
        acts = ["solved a hard problem", "helped a friend", "learned something new", "fixed a bug",
                "wrote a short poem", "planted a tree", "cooked dinner for everyone"]
        for s_ in STORIES:
            f.write(s_ + "\n\n")
        for i in range(600):
            n1, n2 = rnd.sample(names, 2)
            para = (f"{n1} went to {rnd.choice(places)} and found {rnd.choice(things)}. "
                    f"{n1} felt {rnd.choice(feels)} and called {n2}. Together they {rnd.choice(acts)}. "
                    f"Later, {n2} said that the day was {rnd.choice(feels)} but good. "
                    f"They promised to meet again at {rnd.choice(places)} after {rnd.randint(2, 9)} days.")
            f.write(para + "\n\n")
    # information -> JSONL with context (RAG-grounded QA)
    d = RAW_DIR / "information" / "demo__qa"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "qa.jsonl", "w", encoding="utf-8") as f:
        for i in range(20):
            for q, a, ctx in INFO:
                f.write(json.dumps({"question": q if i == 0 else f"{q} #{i}", "answer": a, "context": ctx}) + "\n")
    # math -> GSM8K-style JSONL with worked steps and '#### answer'
    d = RAW_DIR / "math" / "demo__arith"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "train.jsonl", "w", encoding="utf-8") as f:
        for _ in range(n_math):
            a, b, c = rnd.randint(2, 99), rnd.randint(2, 99), rnd.randint(2, 9)
            q = f"Ravi has {a} apples and buys {b} more. He shares them equally among {c} friends " \
                f"and keeps the remainder. How many does each friend get?"
            s = a + b
            ans = f"Total = {a} + {b} = {s}. Each friend gets {s} // {c} = {s // c}.\n#### {s // c}"
            f.write(json.dumps({"question": q, "answer": ans}) + "\n")
    # code -> instruction/output CSV
    d = RAW_DIR / "code" / "demo__code"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "code.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instruction", "input", "output"])
        for i in range(25):
            for q, a in CODE:
                w.writerow([q if i == 0 else f"{q} (v{i})", "", a])
    write_grounding_curriculum(rnd)


# ---------------------------------------------------------------- grounding / identity / multi-turn curriculum
# Audit finding: the original demo never showed the model a <TOOL_RESULT> it had to copy, had no identity
# data, and its only multi-turn data was ONE transcript repeated 40x. These generators add programmatic,
# varied examples. They are still synthetic - real Kaggle data is required for a capable model.
ARITH_TEMPLATES = ["What is {e}?", "{e}", "Calculate {e}.", "what's {e}", "Compute {e} please", "{e} = ?",
                   "Can you tell me {e}?", "What is {e} in math?"]
WORD_OPS = {"+": ["plus", "added to"], "-": ["minus"], "*": ["times", "multiplied by"], "/": ["divided by"]}
REPLY_TEMPLATES = ["{e} = {a}.", "The answer is {a}.", "{e} equals {a}.", "That's {a}.", "{a}. ({e} = {a})"]
SYMBOLIC = [  # (question, tool context, reply)
    ("Find the derivative of x^{n}.", "derivative: {n}*x^{m}", "The derivative of x^{n} is {n}*x^{m}."),
    ("Solve x + {a} = {b}.", "solve: x = {c}", "x = {c}, because {c} + {a} = {b}."),
    ("Differentiate {n}*x^2.", "derivative: {k}*x", "d/dx of {n}x^2 is {k}*x."),
]
IDENTITY_Q = ["What is your name?", "Who are you?", "what's your name", "Introduce yourself.", "Are you a human?",
              "Which model are you?", "Who made you?", "Tell me about yourself.", "What can you do?",
              "Are you ChatGPT?", "Hey, who am I talking to?", "Do you have a name?"]


def _identity_answers(ident) -> list[str]:
    p = ", ".join(ident.purpose[:3])
    return [f"I'm {ident.name}, an AI assistant powered by {ident.model}.",
            f"My name is {ident.name}. I run on the {ident.model} language model.",
            f"I'm {ident.name}! I'm an AI, not a human, and I can help with {p}.",
            f"You're talking to {ident.name}, powered by {ident.model}. What can I help with?",
            f"No, I'm {ident.name}, an AI assistant built on {ident.model}."]


def write_grounding_curriculum(rnd: random.Random, n_arith: int = 300, n_sym: int = 60) -> None:
    # sizes chosen so math stays < ~40% of chat data: at 1500/300 math was 71% and the SFT model
    # answered "hi" with equations (observed 2026-12-02)
    from krishna.identity import load_identity
    ident = load_identity()
    # tool-grounded math: the reply MUST copy the number in the tool result
    d = RAW_DIR / "math" / "demo__tool_grounded"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "grounded.jsonl", "w", encoding="utf-8") as f:
        for _ in range(n_arith):
            op = rnd.choice("+-*/")
            a, b = rnd.randint(0, 999 if op in "+-" else 99), rnd.randint(1, 999 if op in "+-" else 99)
            if op == "/":
                a = a * b                                 # keep integer answers
            val = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
            sym = rnd.random() < 0.7
            e = f"{a}{op}{b}" if sym and rnd.random() < 0.5 else (
                f"{a} {op} {b}" if sym else f"{a} {rnd.choice(WORD_OPS[op])} {b}")
            q = rnd.choice(ARITH_TEMPLATES).format(e=e)
            r = rnd.choice(REPLY_TEMPLATES).format(e=f"{a} {op} {b}", a=val)
            f.write(json.dumps({"question": q, "answer": r, "context": f"arithmetic: {val}"}) + "\n")
        for _ in range(n_sym):
            qt, ct, rt = rnd.choice(SYMBOLIC)
            n = rnd.randint(2, 9); a = rnd.randint(1, 50); b = a + rnd.randint(1, 50)
            v = dict(n=n, m=n - 1, a=a, b=b, c=b - a, k=2 * n)
            f.write(json.dumps({"question": qt.format(**v), "answer": rt.format(**v),
                                "context": ct.format(**v)}) + "\n")
    # identity: many phrasings x many answers (learned, not looked up)
    d = RAW_DIR / "friendly" / "demo__identity"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "identity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["question", "answer"])
        for q in IDENTITY_Q:
            for a in _identity_answers(ident):
                w.writerow([q, a])
    # varied multi-turn chats (for LSTM memory training) - the reply depends on the earlier turn
    d = RAW_DIR / "friendly" / "demo__multiturn"
    d.mkdir(parents=True, exist_ok=True)
    topics = ["a weather app", "a chess engine", "a CUDA kernel", "a todo list", "a chatbot", "a portfolio site",
              "a sorting visualizer", "an attendance system", "a music player", "a quiz game"]
    langs = ["Python", "C++", "Java", "JavaScript", "Rust"]
    # several phrasings per turn; the MinHash deduper correctly removes near-identical templated chats
    open_u = ["I built {t} today.", "Finally finished {t}!", "Been working on {t} all week.", "My {t} works now.",
              "Started {t} for my college project.", "Guess what, I made {t}."]
    ask_l = ["Nice! What did you write {t} in?", "Cool, which language did you use for {t}?",
             "That's great. Was {t} in Python or something else?", "Awesome - what stack is {t} built with?"]
    hard = ["the hardest part was {p}.", "{p} took forever.", "I got stuck on {p} for two days.", "mostly {p}."]
    pains = ["debugging", "the UI layout", "handling user input", "making it fast", "writing tests", "deployment"]
    follow = ["{p} in {l} can be slow. Did tests help with {t}?", "Makes sense - {p} is tricky in {l}. Is {t} on GitHub?",
              "For {t}, {p} usually gets easier with logging. Want tips for {l}?", "Ah, {p}. What would you change in {t} next time?"]
    with open(d / "multiturn.txt", "w", encoding="utf-8") as f:
        for i in range(300):
            t, l, p = rnd.choice(topics), rnd.choice(langs), rnd.choice(pains)
            v = dict(t=t, l=l, p=p)
            f.write(f"Human 1: {rnd.choice(open_u).format(**v)}\nHuman 2: {rnd.choice(ask_l).format(**v)}\n"
                    f"Human 1: {l}, and {rnd.choice(hard).format(**v)}\n"
                    f"Human 2: {rnd.choice(follow).format(**v)}\n\n")
    # more code instructions (incl. the failing 'add two numbers' family)
    d = RAW_DIR / "code" / "demo__code_basic"
    d.mkdir(parents=True, exist_ok=True)
    progs = [
        ("add two numbers", "a = int(input())\nb = int(input())\nprint(a + b)"),
        ("find the sum of two numbers", "def add(a, b):\n    return a + b\n\nprint(add(2, 3))"),
        ("check if a number is even", "n = int(input())\nprint('even' if n % 2 == 0 else 'odd')"),
        ("compute the factorial of n", "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r"),
        ("print the fibonacci sequence up to n terms", "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        print(a)\n        a, b = b, a + b"),
        ("check whether a string is a palindrome", "def is_palindrome(s):\n    return s == s[::-1]"),
        ("find the largest of three numbers", "def largest(a, b, c):\n    return max(a, b, c)"),
        ("count vowels in a string", "def count_vowels(s):\n    return sum(ch in 'aeiouAEIOU' for ch in s)"),
    ]
    asks = ["Write a Python program to {p}.", "Python code to {p}", "Write Python code that can {p}.",
            "Give me a Python function to {p}.", "How do I {p} in Python?"]
    with open(d / "code_basic.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instruction", "input", "output"])
        for p, code in progs:
            for ask in asks:
                w.writerow([ask.format(p=p), "", f"Here is a Python program to {p}:\n```python\n{code}\n```"])
