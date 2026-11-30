import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import re, pickle
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

HERE = os.path.dirname(os.path.abspath(__file__))
W6, M3 = 6, 3
SHOW_FIX_NOTE = True  # False - не показывать пометку, когда код поправил имя
FIX_NOTE = "  (нейросеть ошиблась, поправил код)"


def erf(x):
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    return s * (1.0 - poly * np.exp(-a * a))


def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def softmax(a):
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


class Net:
    def __init__(self, allw, prefix, n_layer=3, n_head=4):
        self.w = {}
        for k, v in allw.items():
            if k.startswith(prefix) and k != prefix + "chars":
                self.w[k[len(prefix):]] = v
        self.chars = list(allw[prefix + "chars"])
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.n_layer = n_layer
        self.n_head = n_head

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def ln(self, x, name):
        m = x.mean(axis=-1, keepdims=True)
        v = x.var(axis=-1, keepdims=True)
        y = (x - m) / np.sqrt(v + 1e-5)
        return y * self.w[name + ".weight"] + self.w[name + ".bias"]

    def lin(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def last_logits(self, ids):
        T = len(ids)
        x = self.w["tok.weight"][ids] + self.w["pos.weight"][:T]
        C = x.shape[1]
        hs = C // self.n_head
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        for i in range(self.n_layer):
            p = "blocks." + str(i)
            h = self.ln(x, p + ".ln1")
            qkv = self.lin(h, p + ".attn.qkv")
            q = qkv[:, :C].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            k = qkv[:, C:2 * C].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            v = qkv[:, 2 * C:].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            s = (q @ k.transpose(0, 2, 1)) / np.sqrt(hs)
            s[:, mask] = -1e9
            o = (softmax(s) @ v).transpose(1, 0, 2).reshape(T, C)
            x = x + self.lin(o, p + ".attn.proj")
            h = self.ln(x, p + ".ln2")
            x = x + self.lin(gelu(self.lin(h, p + ".ff.0")), p + ".ff.2")
        x = self.ln(x[-1:], "ln")
        return self.lin(x, "head")[0]

    def new_cache(self):
        return [[None, None] for _ in range(self.n_layer)]

    def step_logits(self, tok, pos, cache):
        """Один новый символ: пересчитывается только он, остальное берётся из кэша."""
        x = self.w["tok.weight"][tok] + self.w["pos.weight"][pos]
        C = x.shape[0]
        hs = C // self.n_head
        for i in range(self.n_layer):
            p = "blocks." + str(i)
            h = self.ln(x[None, :], p + ".ln1")
            qkv = self.lin(h, p + ".attn.qkv")[0]
            q = qkv[:C].reshape(self.n_head, hs)
            kn = qkv[C:2 * C].reshape(self.n_head, 1, hs)
            vn = qkv[2 * C:].reshape(self.n_head, 1, hs)
            if cache[i][0] is None:
                cache[i][0], cache[i][1] = kn, vn
            else:
                cache[i][0] = np.concatenate([cache[i][0], kn], axis=1)
                cache[i][1] = np.concatenate([cache[i][1], vn], axis=1)
            K, V = cache[i]
            s = (K @ q[:, :, None])[:, :, 0] / np.sqrt(hs)
            a = softmax(s)
            o = (a[:, None, :] @ V)[:, 0, :].reshape(C)
            x = x + self.lin(o[None, :], p + ".attn.proj")[0]
            h = self.ln(x[None, :], p + ".ln2")
            x = x + self.lin(gelu(self.lin(h, p + ".ff.0")), p + ".ff.2")[0]
        x = self.ln(x[None, :], "ln")
        return self.lin(x, "head")[0]

    def next_logits(self, ids, cache, limit):
        """Пока всё влезает в окно, считаем быстро с кэшем; потом как раньше по последнему окну."""
        n = len(ids)
        if n > limit:
            return self.last_logits(ids[-limit:])
        if cache[0][0] is None:
            lg = None
            for pos in range(n):
                lg = self.step_logits(ids[pos], pos, cache)
            return lg
        return self.step_logits(ids[-1], n - 1, cache)


class Chat(Net):
    def norm(self, q):
        q = q.lower()
        for c in "?!.,()":
            q = q.replace(c, "")
        return " ".join(q.split())

    def reply(self, question, temp=0.3, max_new=400):
        ids = self.encode("Q: " + self.norm(question) + "\nA:")
        out = ""
        cache = self.new_cache()
        for _ in range(max_new):
            p = softmax(self.next_logits(ids, cache, 128) / temp)
            nxt = int(np.random.choice(len(p), p=p))
            ids.append(nxt)
            ch = self.chars[nxt]
            if ch == "\n":
                break
            out += ch
        return out.strip()


class MathNet(Net):
    def gen(self, prompt, n):
        ids = self.encode(prompt)
        out = ""
        cache = self.new_cache()
        for _ in range(n):
            nxt = int(np.argmax(self.next_logits(ids, cache, 32)))
            ids.append(nxt)
            out += self.chars[nxt]
        return out

    def plus_minus(self, a, op, b):
        sign = 1
        if op == "-" and a < b:
            a, b = b, a
            sign = -1
        p = str(a).zfill(W6)[::-1] + op + str(b).zfill(W6)[::-1] + "="
        d = self.gen(p, W6 + 1)[::-1]
        return sign * int(d) if d.isdigit() else None

    def mult(self, a, b):
        p = str(a).zfill(M3)[::-1] + "x" + str(b).zfill(M3)[::-1] + "="
        d = self.gen(p, M3 + M3)[::-1]
        return int(d) if d.isdigit() else None


class MemNet(Net):
    def greedy(self, prompt, n=70):
        ids = self.encode(prompt)
        out = ""
        cache = self.new_cache()
        for _ in range(n):
            nxt = int(np.argmax(self.next_logits(ids, cache, 128)))
            ids.append(nxt)
            ch = self.chars[nxt]
            if ch == "\n":
                break
            out += ch
        return out.strip()


from difflib import SequenceMatcher

NAME_RE = re.compile(r"[а-яё]{2,16}")
NOT_ME = {"тебя", "его", "её", "ее", "их", "вас", "нас", "себя", "вашу", "твоё"}
PREFIX = {"ты", "помнишь", "скажи", "а", "подскажи"}
INTRO_PAIRS = [("меня", "зовут"), ("моё", "имя"), ("зови", "меня")]
ASK_MAP = {
    "как меня зовут": "Тебя зовут {N}.",
    "ты помнишь как меня зовут": "Да, тебя зовут {N}.",
    "скажи как меня зовут": "Тебя зовут {N}.",
    "а как меня зовут": "Тебя зовут {N}.",
}


def clean(q):
    q = q.lower().replace("мое имя", "моё имя")
    for c in "?!.,()":
        q = q.replace(c, "")
    return " ".join(q.split())


def close(a, b, th):
    return SequenceMatcher(None, a, b).ratio() >= th


def parse_intro(t):
    """'меня зовут миша' (с небольшими опечатками) -> 'миша' или None."""
    w = t.split()
    if len(w) != 3 or w[0] in NOT_ME or not NAME_RE.fullmatch(w[2]):
        return None
    for p1, p2 in INTRO_PAIRS:
        if close(w[0], p1, 0.75) and close(w[1], p2, 0.75):
            return w[2]
    return None


def parse_ask(t):
    """Вопрос 'как меня зовут' с опечатками -> канонический вопрос или None."""
    w = t.split()
    pre = []
    while w and w[0] in PREFIX:
        pre.append(w.pop(0))
    if len(w) != 3 or w[1] in NOT_ME:
        return None
    if close(w[0], "как", 0.66) and close(w[1], "меня", 0.7) and close(w[2], "зовут", 0.7):
        phrase = " ".join(pre + ["как", "меня", "зовут"])
        return phrase if phrase in ASK_MAP else "как меня зовут"
    return None


def find_name(history):
    for h in reversed(history):
        n = parse_intro(clean(h))
        if n:
            return n
    return None


NUMW = set("ноль один одна два две три четыре пять шесть семь восемь девять десять "
           "одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать "
           "семнадцать восемнадцать девятнадцать двадцать тридцать сорок пятьдесят "
           "шестьдесят семьдесят восемьдесят девяносто".split())
AGE_RE = re.compile(r"мне ([а-яё0-9]+(?: [а-яё]+)?) (лет|года|год)")


def parse_age_intro(t):
    m = AGE_RE.fullmatch(t)
    if not m:
        return None
    num = m.group(1)
    toks = num.split()
    if all(x in NUMW for x in toks) or (num.isdigit() and 0 <= int(num) <= 120):
        return num + " " + m.group(2)
    return None


def is_age_ask(t):
    w = t.split()
    pre = 0
    while w and w[0] in PREFIX:
        w.pop(0)
    if len(w) != 3:
        return False
    return close(w[0], "сколько", 0.7) and close(w[1], "мне", 0.8) and close(w[2], "лет", 0.7)


def find_age(history):
    for h in reversed(history):
        a = parse_age_intro(clean(h))
        if a:
            return a
    return None


def memory_answer(text, history, mem):
    """Возвращает ответ или None, если это не про имя."""
    t = clean(text)
    fix = FIX_NOTE if SHOW_FIX_NOTE else ""
    age = parse_age_intro(t)
    if age:
        return {"pre": None, "text": "Здорово! Тебе " + age + "."}
    if is_age_ask(t):
        a = find_age(history)
        if a is None:
            return {"pre": None,
                    "text": "Ты пока не говорил мне свой возраст. Напиши: мне 7 лет"}
        return {"pre": "Вспоминаю...", "text": "Тебе " + a + "."}
    n = parse_intro(t)
    if n:
        N = n[0].upper() + n[1:]
        want = "Приятно познакомиться, " + N + "!"
        got = mem.greedy("Q: меня зовут " + n + "\nA: ")
        if "!" in got:
            got = got.split("!")[0] + "!"
        return {"pre": None, "text": got if got == want else want + fix}
    phrase = parse_ask(t)
    if phrase:
        n = find_name(history)
        if n is None:
            return {"pre": None,
                    "text": "Ты пока не говорил мне своё имя. Напиши: меня зовут ..."}
        N = n[0].upper() + n[1:]
        want = ASK_MAP[phrase].format(N=N)
        p = ("Q: меня зовут " + n + "\nA: Приятно познакомиться, " + N +
             "!\nQ: " + phrase + "\nA: ")
        got = mem.greedy(p)
        if "." in got:
            got = got.split(".")[0] + "."
        return {"pre": "Вспоминаю...", "text": got if got == want else want + fix}
    return None


with open(os.path.join(HERE, "eurix_weights.pkl"), "rb") as f:
    ALLW = pickle.load(f)

# Чтобы добавить новую модель: положи её веса и добавь строку сюда
MODELS = {
    "ferrumein14": {
        "chat": Chat(ALLW, "chat."),
        "math": MathNet(ALLW, "math."),
        "mem": MemNet(ALLW, "mem."),
    },
}
DEFAULT_MODEL = "ferrumein14"


def exact(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    return a * b


def parse_math(text):
    t = text.lower()
    for w in ["сколько будет", "чему равно", "посчитай"]:
        t = t.replace(w, "")
    t = t.replace("плюс", "+").replace("минус", "-")
    t = t.replace("умножить на", "x").replace(chr(42), "x")
    t = t.replace("х", "x").replace("×", "x")
    t = t.replace(" ", "").rstrip("=?")
    m = re.fullmatch(r"(\d+)([+\-x])(\d+)", t)
    if not m:
        return None
    return int(m.group(1)), m.group(2), int(m.group(3))


def answer(text, model_name, history=None):
    m = MODELS.get(model_name) or MODELS[DEFAULT_MODEL]
    mem_res = memory_answer(text, history or [], m["mem"])
    if mem_res is not None:
        return mem_res
    parsed = parse_math(text)
    if parsed is None:
        return {"pre": None, "text": m["chat"].reply(text)}
    a, op, b = parsed
    true = exact(a, op, b)
    if op == "x":
        small = a <= 99 and b <= 99
    else:
        small = a < 10 ** W6 and b < 10 ** W6
    if not small:
        return {"pre": "Включение калькулятора...",
                "text": str(true) + "  (посчитал калькулятор)"}
    r = m["math"].mult(a, b) if op == "x" else m["math"].plus_minus(a, op, b)
    if r == true:
        return {"pre": "Считаем...", "text": str(true)}
    return {"pre": "Считаем...",
            "text": str(true) + "  (нейросеть ошиблась, поправил калькулятор)"}


app = Flask(__name__)
CORS(app)


@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.route("/ping")
def ping():
    return "ok"


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True, silent=True) or {}
    text = str(data.get("text", ""))[:300]
    hist = data.get("history", [])
    if not isinstance(hist, list):
        hist = []
    hist = [str(x)[:200] for x in hist[-30:]]
    return jsonify(answer(text, data.get("model", DEFAULT_MODEL), hist))
