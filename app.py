import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import re, pickle, zlib, struct, base64
import numpy as np
from difflib import SequenceMatcher
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

HERE = os.path.dirname(os.path.abspath(__file__))
W6, M3 = 6, 3
SHOW_FIX_NOTE = True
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


def relu(x):
    return np.maximum(x, 0)


def softmax(a):
    a = a - a.max(axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


class Net:
    def __init__(self, allw, prefix, n_layer=3, n_head=4, act="gelu"):
        self.w = {}
        for k, v in allw.items():
            if k.startswith(prefix) and k != prefix + "chars":
                self.w[k[len(prefix):]] = v
        self.chars = list(allw[prefix + "chars"])
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.n_layer = n_layer
        self.n_head = n_head
        self.act = relu if act == "relu" else gelu
        self.block = self.w["pos.weight"].shape[0]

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
            x = x + self.lin(self.act(self.lin(h, p + ".ff.0")), p + ".ff.2")
        x = self.ln(x[-1:], "ln")
        return self.lin(x, "head")[0]

    def new_cache(self):
        return [[None, None] for _ in range(self.n_layer)]

    def step_logits(self, tok, pos, cache):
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
            x = x + self.lin(self.act(self.lin(h, p + ".ff.0")), p + ".ff.2")[0]
        x = self.ln(x[None, :], "ln")
        return self.lin(x, "head")[0]

    def next_logits(self, ids, cache, limit):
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
            p = softmax(self.next_logits(ids, cache, self.block) / temp)
            nxt = int(np.random.choice(len(p), p=p))
            ids.append(nxt)
            ch = self.chars[nxt]
            if ch == "\n":
                break
            out += ch
        return out.strip()


class CobaltChat(Net):
    """Cobalt: запрос как есть (регистр и знаки), жадная генерация, стоп на <END>."""
    def reply(self, question, temp=0.3, max_new=300):
        ids = self.encode("Q: " + question.strip() + "\nA:")
        out = ""
        cache = self.new_cache()
        for _ in range(max_new):
            nxt = int(np.argmax(self.next_logits(ids, cache, self.block)))
            ids.append(nxt)
            out += self.chars[nxt]
            if out.endswith("<END>") or out.endswith("\n\n") or "\nQ:" in out:
                break
        return out.replace("<END>", "").split("\nQ:")[0].replace("\\n", "\n").strip()


class ZincChat(Net):
    RUDE_RE = re.compile(r'\b(фигн\w*|херн\w*|нафиг\w*|нахрен\w*|блин\w*|сук\w*|бля\w*|пизд\w*|хуй\w*|еба\w*|дурак\w*|идиот\w*|туп\w*|говно\w*)\b', flags=re.I)
    DISPUTE_RE = re.compile(r'(не верю|неверно|неправильно|думаю будет|будет \d+|ошибаешься|ты не прав)', flags=re.I)

    def __init__(self, allw, prefix, n_layer=6, n_head=4, act="relu"):
        super().__init__(allw, prefix, n_layer=n_layer, n_head=n_head, act=act)
        self.last_math_turn = ""
        self.last_raw_expr = ""
        self.saved_name = None
        self.saved_age = None
        self.smile_streak = 0
        self.heart_streak = 0
        self.asked_mood = False
        self.had_math_or_task = False
        self.last_reply = ""

    def last_logits(self, ids):
        T = len(ids)
        x = self.w["tok.weight"][ids] + self.w["pos.weight"][:T]
        C = x.shape[1]
        hs = C // self.n_head
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        for i in range(self.n_layer):
            p = "blocks." + str(i)
            qkv = self.lin(x, p + ".attn.qkv")
            q = qkv[:, :C].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            k = qkv[:, C:2 * C].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            v = qkv[:, 2 * C:].reshape(T, self.n_head, hs).transpose(1, 0, 2)
            s = (q @ k.transpose(0, 2, 1)) / np.sqrt(hs)
            s[:, mask] = -1e9
            o = (softmax(s) @ v).transpose(1, 0, 2).reshape(T, C)
            x = self.ln(x + self.lin(o, p + ".attn.proj"), p + ".ln1")
            ff = self.lin(self.act(self.lin(x, p + ".ff.0")), p + ".ff.2")
            x = self.ln(x + ff, p + ".ln2")
        x = self.ln(x[-1:], "ln")
        return self.lin(x, "head")[0]

    @staticmethod
    def to_syllables(text):
        vowels = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
        def split_word(word):
            v_idx = [i for i, ch in enumerate(word) if ch in vowels]
            if len(v_idx) <= 1:
                return word
            parts, start = [], 0
            for i in range(len(v_idx) - 1):
                cut = v_idx[i] + 1 + (1 if v_idx[i + 1] - v_idx[i] > 2 else 0)
                parts.append(word[start:cut])
                start = cut
            parts.append(word[start:])
            return "-".join(parts)
        return re.sub(r'[а-яА-ЯёЁ]+', lambda m: split_word(m.group(0)), text)

    def syll_safe(self, text):
        return "".join(p if p.startswith("[") else self.to_syllables(p) for p in re.split(r'(\[[А-ЯA-Z_:]+\])', text))

    def encode(self, s):
        toks = re.findall(
            r'<EOS>|<PAD>|User:|Zinc:|\[DISPUTE\]|\[RUDE\]|\[AGE\]|\[БЕЗ_ВОПРОСА\]|\[ПОСЛЕ_ВОПРОСА\]|\[CALC_LAST\]|\[REV:|\[CALC:|\]|<33|<3|:\)|\)\)\)|\)\)|[а-яА-ЯёЁa-zA-Z]+|[0-9]|[<>|+=.,!?\n\-—: ]',
            s
        )
        return [self.stoi[t] for t in toks if t in self.stoi]

    def reply(self, question, temp=0.95, max_new=240):
        raw_q = question.strip()
        if "<3" in raw_q:
            self.heart_streak += 1
        else:
            self.heart_streak = max(0, self.heart_streak - 1)
        if "))" in raw_q or ":)" in raw_q:
            self.smile_streak += 1
        else:
            self.smile_streak = max(0, self.smile_streak - 1)

        text = re.sub(r'(<3+|:\)+|\)+)', '', raw_q).strip()
        if len(text) > 2 and text.isupper():
            text = text.lower()

        m_age = re.search(r'(?:мне|мой возраст)\s+(\d{1,3})(?:\s*(?:лет|год|года))?\b', text, flags=re.I)
        if m_age:
            self.saved_age = m_age.group(1)
            text = text[:m_age.start(1)] + "[AGE]" + text[m_age.end(1):]

        task_name = None
        m_task = re.search(r'(?:^|\s)[уУ]\s+([а-яА-ЯёЁa-zA-Z]+)\s+(?:было|\d+)', text)
        if m_task and m_task.group(1).lower() not in ["меня", "него", "неё", "нас", "них"]:
            task_name = m_task.group(1)[0].upper() + m_task.group(1)[1:]
            text = text[:m_task.start(1)] + "ххххх" + text[m_task.end(1):]
        else:
            for pat in [r'(?:меня зовут|мо[её] имя|зови меня)\s+([а-яА-ЯёЁa-zA-Z0-9_-]+)', r'(?:^|[!.,?\s])я\s+([а-яА-ЯёЁa-zA-Z0-9_-]+)(?=$|[!.,?\s)])']:
                m = re.search(pat, text, flags=re.I)
                if m and m.group(1).lower() not in ["тут", "здесь", "хорошо", "отлично", "супер", "нормально", "норм", "готов", "дома", "всё"]:
                    self.saved_name = m.group(1)[0].upper() + m.group(1)[1:]
                    text = text[:m.start(1)] + "ххххх" + text[m.end(1):]
                    break
            else:
                if self.saved_name:
                    text = re.sub(rf'\b{re.escape(self.saved_name)}\b', "ххххх", text, flags=re.I)

        for w1, w2 in [("eurix", "Eurix"), ("эурикс", "Эурикс"), ("zinc", "Zinc"), ("cobalt", "Cobalt"), ("ferrumein", "Ferrumein")]:
            text = re.sub(rf'\b{w1}\b', w2, text, flags=re.I)

        low = text.lower().strip("!?., ")
        mm = re.search(r'(\d+)\s*([+-])\s*(\d+)', text)
        if mm:
            self.last_raw_expr = f"{mm.group(1)}{mm.group(2)}{mm.group(3)}"

        is_logic_or_task = any(w in low for w in ["было", "первый", "второй", "третий", "сколько", "отдал", "сравни", "таблиц", "что больше"]) or bool(mm)
        if is_logic_or_task:
            self.had_math_or_task = True

        if self.RUDE_RE.search(low):
            q_syll = "[RUDE]"
            is_strict = False
        elif self.had_math_or_task and self.DISPUTE_RE.search(low) and not is_logic_or_task:
            q_syll = "[DISPUTE]"
            is_strict = False
        elif low in ["хорошо", "отлично", "нормально", "норм", "супер", "плохо", "грустно", "устал"]:
            q_syll = f"{self.to_syllables(low)} {'[ПОСЛЕ_ВОПРОСА]' if self.asked_mood else '[БЕЗ_ВОПРОСА]'}"
            is_strict = False
        else:
            q_syll = self.syll_safe(text)
            is_strict = is_logic_or_task

        age_id = self.stoi.get("[AGE]")
        allow_age = ("[AGE]" in text) or ("лет" in low) or ("возраст" in low)

        pretty = ""
        for attempt in range(3):
            ids = self.encode(f"User: {q_syll}\nZinc:")[-self.block:]
            out_tokens = []
            for step_i in range(max_new):
                logits = self.last_logits(ids[-self.block:])
                if age_id is not None and not allow_age:
                    logits[age_id] = -1e9

                if not is_strict and step_i == 1:
                    probs = softmax(logits / (temp + attempt * 0.25))
                    top_idx = np.argsort(probs)[-4:]
                    top_p = probs[top_idx] / probs[top_idx].sum()
                    nxt = int(np.random.choice(top_idx, p=top_p))
                else:
                    nxt = int(np.argmax(logits))

                tok_str = self.chars[nxt]
                if tok_str in ["<EOS>", "User:"]:
                    break
                ids.append(nxt)
                out_tokens.append(tok_str)

            raw = "".join(out_tokens).strip().rstrip("-")
            lines = [
                l if l.strip().startswith("| ---") else re.sub(r'(?<=[а-яА-ЯёЁa-zA-Z])-(?=[а-яА-ЯёЁa-zA-Z])', '', l).replace("сайтчат", "сайт-чат")
                for l in raw.split("\n")
            ]
            pretty = "\n".join(lines).replace("[ПОСЛЕ_ВОПРОСА]", "спо").replace("[БЕЗ_ВОПРОСА]", "")
            pretty = re.sub(r'(^|\s)-([а-яА-ЯёЁ])', r'\1\2', pretty)
            pretty = re.sub(r'([а-яА-ЯёЁ])-(?=\s|$)', r'\1', pretty)
            if is_strict or pretty != self.last_reply:
                break

        self.last_reply = pretty
        self.asked_mood = pretty.strip().endswith("?")
        pretty = re.sub(r'\[REV:(\d+)\]', lambda m: m.group(1)[::-1], pretty)

        if "[CALC_LAST]" in pretty and self.last_raw_expr:
            a, b = map(int, re.split(r'[+-]', self.last_raw_expr))
            pretty = pretty.replace("[CALC_LAST]", f"\n[Калькулятор]: {a} {'+' if '+' in self.last_raw_expr else '-'} {b} = {a + b if '+' in self.last_raw_expr else a - b}")

        active_name = task_name or self.saved_name
        pretty = pretty.replace("ххххх", active_name) if active_name else pretty.replace(", ххххх", "").replace("ххххх", "друг")
        pretty = pretty.replace("[AGE]", self.saved_age or "")

        if "| Числа |" not in pretty and "[Калькулятор]" not in pretty:
            if self.smile_streak == 0 and self.heart_streak == 0:
                pretty = pretty.replace(" :)", ".").replace(":)", "")
            elif self.heart_streak >= 1:
                if "<3" not in pretty:
                    pretty = pretty.rstrip(".!") + " <3"
                pretty += " ❤️"
            elif self.smile_streak >= 2:
                if not pretty.endswith("))"):
                    pretty = pretty.rstrip(".!") + " ))"
                pretty += " 😊"
        return pretty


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
            nxt = int(np.argmax(self.next_logits(ids, cache, self.block)))
            ids.append(nxt)
            ch = self.chars[nxt]
            if ch == "\n":
                break
            out += ch
        return out.strip()


class ImageGen:
    """Условный генератор 20x20: метка класса + шум -> картинка."""
    def __init__(self, pkl):
        d = pickle.load(open(pkl, "rb"))
        self.classes = list(d["classes"])
        self.z_dim = int(d["z_dim"])
        self.w = {k[4:]: v.astype(np.float32) for k, v in d.items() if k.startswith("gen.")}

    @staticmethod
    def _conv(x, w, b):
        C, H, Wd = x.shape
        O = w.shape[0]
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        cols = np.stack([xp[:, i:i + H, j:j + Wd] for i in range(3) for j in range(3)], axis=1)
        return (w.reshape(O, C * 9) @ cols.reshape(C * 9, H * Wd) + b[:, None]).reshape(O, H, Wd)

    def _bn(self, x, p):
        w = self.w
        return ((x - w[p + ".running_mean"][:, None, None])
                / np.sqrt(w[p + ".running_var"][:, None, None] + 1e-5)
                * w[p + ".weight"][:, None, None] + w[p + ".bias"][:, None, None])

    def image(self, cls):
        w = self.w
        relu = lambda x: np.maximum(x, 0)
        z = np.random.randn(self.z_dim).astype(np.float32)
        h = np.concatenate([z, w["label_emb.weight"][cls]])
        h = relu(w["fc.0.weight"] @ h + w["fc.0.bias"])
        h = relu(w["fc.2.weight"] @ h + w["fc.2.bias"])
        h = relu(w["fc.4.weight"] @ h + w["fc.4.bias"])
        x = h.reshape(128, 5, 5).repeat(2, 1).repeat(2, 2)
        x = relu(self._bn(self._conv(x, w["net.1.weight"], w["net.1.bias"]), "net.2"))
        x = x.repeat(2, 1).repeat(2, 2)
        x = relu(self._bn(self._conv(x, w["net.5.weight"], w["net.5.bias"]), "net.6"))
        x = self._conv(x, w["net.8.weight"], w["net.8.bias"])
        x = (np.tanh(x) + 1) / 2
        return (np.clip(x.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)

    def png_data_url(self, cls):
        a = self.image(cls)
        H, Wd, _ = a.shape
        raw = b"".join(b"\x00" + a[y].tobytes() for y in range(H))
        def chunk(t, d):
            c = struct.pack(">I", len(d)) + t + d
            return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", Wd, H, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
        return "data:image/png;base64," + base64.b64encode(png).decode()


GEN_TRIGGERS = ("сгенер", "нарису", "нарисов", "создай", "сделай", "покажи", "generate", "draw")
GEN_FUZZY_TRIG = ("сгенерируй", "нарисуй", "generate")
# дополнительные слова и формы к названиям классов из весов
GEN_EXTRA = {
    "квадрат": ["square"], "круг": ["circle", "кружок"], "дерево": ["дерев", "tree"],
    "домик": ["дом", "house", "home"], "eurix": ["эурикс", "юрикс"],
    "треугольник": ["треуг", "triangle"], "балкон": ["balcony"], "закат": ["sunset"],
    "восход": ["рассвет", "sunrise"], "дождь": ["дожд", "rain"], "туман": ["fog", "mist"],
    "ночь": ["ноч", "night"],
}
GEN = None


def _sim(a, b):
    return SequenceMatcher(None, a, b).ratio()


def _is_trigger(t):
    if t.startswith(GEN_TRIGGERS):
        return True
    return len(t) >= 5 and any(_sim(t, w) >= 0.8 for w in GEN_FUZZY_TRIG)


def find_class(tokens):
    """Слово (с опечатками) -> номер класса или None."""
    vocab = []
    for i, name in enumerate(GEN.classes):
        for w in [name] + GEN_EXTRA.get(name, []):
            vocab.append((w, i))
    toks = [t for t in tokens if not _is_trigger(t)]
    for t in toks:                                   # точное совпадение / начало слова
        for w, i in vocab:
            if len(w) >= 3 and t.startswith(w):
                return i
    best, best_i = 0.0, None
    for t in toks:                                   # опечатки: Зкат, Зпкат, Хакат...
        if len(t) < 4:
            continue
        for w, i in vocab:
            if len(w) < 4:
                continue
            r = _sim(t, w)
            if r > best and r >= (0.75 if min(len(t), len(w)) <= 4 else 0.7):
                best, best_i = r, i
    return best_i


def gen_answer(text, force=False):
    """'сгенерируй дом' -> картинка; None, если это не команда рисования.
    force=True (режим 'Генерация изображений'): достаточно написать 'дом' (даже с опечаткой)."""
    if GEN is None:
        return None
    toks = re.findall(r"[a-zа-яё]+", text.lower())
    if not force and not any(_is_trigger(t) for t in toks):
        return None
    cls = find_class(toks)
    if cls is not None:
        return {"pre": "Рисую...", "text": "Вот " + GEN.classes[cls] + ":",
                "image": GEN.png_data_url(cls)}
    return {"pre": None, "text": "Что нарисовать? Могу: " + ", ".join(GEN.classes) + "."}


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
    w = t.split()
    if len(w) != 3 or w[0] in NOT_ME or not NAME_RE.fullmatch(w[2]):
        return None
    for p1, p2 in INTRO_PAIRS:
        if close(w[0], p1, 0.75) and close(w[1], p2, 0.75):
            return w[2]
    return None


def parse_ask(t):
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


def profile_name(p):
    w = re.findall(r"[а-яё]{2,16}", (p or "").lower())
    return w[0] if w else None


def memory_answer(text, history, mem, profile=None):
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
        n = find_name(history) or profile_name(profile)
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


# ---------------- МОДЕЛИ ----------------
# Чтобы добавить модель: положи pkl рядом и добавь вызов load_model(...) ниже.
MODELS = {}
DEFAULT_MODEL = "ferrumein14"


def load_pkl(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        print("нет файла", name, "- модель пропущена")
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_model(key, pkl, chat_prefix, chat_cls, math_prefix=None, mem_prefix=None, act="gelu"):
    w = load_pkl(pkl)
    if w is None:
        return
    m = {"chat": chat_cls(w, chat_prefix, act=act)}
    if math_prefix:
        m["math"] = MathNet(w, math_prefix, act=act)
    if mem_prefix:
        m["mem"] = MemNet(w, mem_prefix, act=act)
    MODELS[key] = m

# Ferrumein (обязательная, она же запасная для math/mem)
load_model("ferrumein14", "eurix_weights.pkl", "chat.", Chat, "math.", "mem.")
# Cobalt (если нет cobalt_weights.pkl - просто не появится); act="relu", если ответы плохие
load_model("cobalt", "cobalt_weights.pkl", "cobalt.", CobaltChat, act="relu")
# Zinc (старшая модель 256x6 с таблицами, размышлением в столбик и калькулятором)
load_model("zinc", "zinc_weights.pkl", "zinc.", ZincChat, act="relu")


gp = os.path.join(HERE, "eurix_gen_weights.pkl")
if os.path.exists(gp):
    GEN = ImageGen(gp)
else:
    print("нет eurix_gen_weights.pkl - генерация картинок отключена")


def get_parts(name):
    m = MODELS.get(name) or MODELS[DEFAULT_MODEL]
    base = MODELS[DEFAULT_MODEL]
    return m["chat"], m.get("math") or base["math"], m.get("mem") or base["mem"]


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


def answer(text, model_name, history=None, mode=None, name=None):
    g = gen_answer(text, force=(mode == "image"))
    if g is not None:
        return g
    # <--- ВОТ СЮДА (сразу после проверки генерации картинок):
    if model_name == "zinc":
        chat, _, _ = get_parts(model_name)
        return {"pre": None, "text": chat.reply(text)}
    # <--- КОНЕЦ ВСТАВКИ
    chat, math, mem = get_parts(model_name)
    mem_res = memory_answer(text, history or [], mem, name)
    if mem_res is not None:
        return mem_res
    parsed = parse_math(text)
    if parsed is None:
        return {"pre": None, "text": chat.reply(text)}
    a, op, b = parsed
    true = exact(a, op, b)
    if op == "x":
        small = a <= 99 and b <= 99
    else:
        small = a < 10 ** W6 and b < 10 ** W6
    if not small:
        return {"pre": "Включение калькулятора...",
                "text": str(true) + "  (посчитал калькулятор)"}
    r = math.mult(a, b) if op == "x" else math.plus_minus(a, op, b)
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


@app.route("/models")
def models():
    return jsonify(list(MODELS))


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(force=True, silent=True) or {}
    text = str(data.get("text", ""))[:300]
    hist = data.get("history", [])
    if not isinstance(hist, list):
        hist = []
    hist = [str(x)[:200] for x in hist[-30:]]
    return jsonify(answer(text, data.get("model", DEFAULT_MODEL), hist, data.get("mode"),
                            str(data.get("name", ""))[:40]))
