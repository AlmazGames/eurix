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

    def step_logits(self, tok, pos, cache):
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
        out = ""; cache = self.new_cache()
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
        out = ""; cache = self.new_cache()
        cache = self.new_cache()
        for _ in range(max_new):
            nxt = int(np.argmax(self.next_logits(ids, cache, self.block)))
            ids.append(nxt)
            out += self.chars[nxt]
            if out.endswith("<END>") or out.endswith("\n\n") or "\nQ:" in out:
                break
        return out.replace("<END>", "").split("\nQ:")[0].replace("\\n", "\n").strip()



class ZincCoderNet(Net):
    def __init__(self, allw):
        super().__init__(allw, "coder.", n_layer=4, n_head=4, act="relu")
    def step_logits(self, tok, pos, cache):
        x = self.w["tok.weight"][tok] + self.w["pos.weight"][pos]; C = x.shape[0]; hs = C // self.n_head
        for i in range(self.n_layer):
            p = f"blocks.{i}"; qkv = self.lin(x[None, :], p + ".attn.qkv")[0]
            q, kn, vn = qkv[:C].reshape(self.n_head, hs), qkv[C:2*C].reshape(self.n_head, 1, hs), qkv[2*C:].reshape(self.n_head, 1, hs)
            cache[i][0] = kn if cache[i][0] is None else np.concatenate([cache[i][0], kn], axis=1)
            cache[i][1] = vn if cache[i][1] is None else np.concatenate([cache[i][1], vn], axis=1)
            K, V = cache[i]; a = softmax((K @ q[:, :, None])[:, :, 0] / np.sqrt(hs))
            o = (a[:, None, :] @ V)[:, 0, :].reshape(C)
            x = self.ln(x[None, :] + self.lin(o[None, :], p + ".attn.proj"), p + ".ln1")[0]
            x = self.ln(x[None, :] + self.lin(self.act(self.lin(x[None, :], p + ".ff.0")), p + ".ff.2"), p + ".ln2")[0]
        return self.lin(self.ln(x[None, :], "ln"), "head")[0]
    def generate_game(self, tag):
        ids = self.encode(tag + chr(10)); out = ""; cache = self.new_cache(); cache = self.new_cache()
        for _ in range(740):
            lg = self.next_logits(ids, cache, self.block); probs = softmax(lg / 0.85)
            if float(probs.max()) < 0.28:
                ti = np.argsort(probs)[-3:]; tp = probs[ti] / probs[ti].sum(); nxt = int(np.random.choice(ti, p=tp))
            else: nxt = int(np.argmax(lg))
            ids.append(nxt); ch = self.chars[nxt]
            if ch == "<EOS>": break
            out += ch
        return out.replace("<EOS>", "").strip()

ZINC_CODER = None

class ZincChat(Net):
    RUDE_RE = re.compile(r'\b(фигн\w*|херн\w*|нафиг\w*|нахрен\w*|блин\w*|сук\w*|бля\w*|пизд\w*|хуй\w*|еба\w*|дурак\w*|идиот\w*|туп\w*|говно\w*)\b', flags=re.I)
    DISPUTE_RE = re.compile(r'(не верю|неверно|неправильно|думаю будет|будет \d+|ошибаешься|ты не прав)', flags=re.I)
    def __init__(self, allw, prefix, n_layer=8, n_head=6, act="relu"):
        super().__init__(allw, prefix, n_layer=n_layer, n_head=n_head, act=act)
        self.last_task_turn = self.last_raw_expr = self.last_reply = self.last_dialog_turn = self.custom_word = ""
        self.memory = {"name": None, "age": None, "facts": []}
        self.user_msgs = []
        self.games_db = {}
        self.pending_game = None
        self.smile_streak = self.heart_streak = self.name_turn_cd = 0
        self.asked_mood = self.awaiting_clarify = False
    def step_logits(self, tok, pos, cache):
        x = self.w["tok.weight"][tok] + self.w["pos.weight"][pos]; C = x.shape[0]; hs = C // self.n_head
        for i in range(self.n_layer):
            p = f"blocks.{i}"; qkv = self.lin(x[None, :], p + ".attn.qkv")[0]
            q, kn, vn = qkv[:C].reshape(self.n_head, hs), qkv[C:2*C].reshape(self.n_head, 1, hs), qkv[2*C:].reshape(self.n_head, 1, hs)
            cache[i][0] = kn if cache[i][0] is None else np.concatenate([cache[i][0], kn], axis=1)
            cache[i][1] = vn if cache[i][1] is None else np.concatenate([cache[i][1], vn], axis=1)
            K, V = cache[i]; a = softmax((K @ q[:, :, None])[:, :, 0] / np.sqrt(hs))
            o = (a[:, None, :] @ V)[:, 0, :].reshape(C)
            x = self.ln(x[None, :] + self.lin(o[None, :], p + ".attn.proj"), p + ".ln1")[0]
            x = self.ln(x[None, :] + self.lin(self.act(self.lin(x[None, :], p + ".ff.0")), p + ".ff.2"), p + ".ln2")[0]
        return self.lin(self.ln(x[None, :], "ln"), "head")[0]
    def last_logits(self, ids):
        T = len(ids); x = self.w["tok.weight"][ids] + self.w["pos.weight"][:T]; C = x.shape[1]; hs = C // self.n_head
        mask = np.triu(np.ones((T, T)), 1).astype(bool)
        for i in range(self.n_layer):
            p = f"blocks.{i}"; qkv = self.lin(x, p + ".attn.qkv")
            q, k, v = [qkv[:, j*C:(j+1)*C].reshape(T, self.n_head, hs).transpose(1, 0, 2) for j in range(3)]
            s = (q @ k.transpose(0, 2, 1)) / np.sqrt(hs); s[:, mask] = -1e9
            o = (softmax(s) @ v).transpose(1, 0, 2).reshape(T, C)
            x = self.ln(x + self.lin(o, p + ".attn.proj"), p + ".ln1")
            x = self.ln(x + self.lin(self.act(self.lin(x, p + ".ff.0")), p + ".ff.2"), p + ".ln2")
        return self.lin(self.ln(x[-1:], "ln"), "head")[0]
    @staticmethod
    def to_syllables(text):
        vowels = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
        def sw(w):
            v = [i for i, c in enumerate(w) if c in vowels]
            if len(v) <= 1: return w
            parts, st = [], 0
            for i in range(len(v) - 1):
                cut = v[i] + 1 + (1 if v[i+1] - v[i] > 2 else 0); parts.append(w[st:cut]); st = cut
            return "-".join(parts + [w[st:]])
        return re.sub(r'[а-яА-ЯёЁ]+', lambda m: sw(m.group(0)), text)
    def syll_safe(self, text): return "".join(p if p.startswith("[") else self.to_syllables(p) for p in re.split(r'(\[[А-ЯA-Z_:]+\])', text))
    def encode(self, s):
        toks = re.findall(r'<EOS>|<PAD>|User:|Zinc:|\[CODER:space\]|\[CODER:clicker\]|\[CODER:race\]|\[CODER:io\]|\[CODER:3d\]|\[TOPIC_NAME\]|\[TOPIC_TEXT\]|\[TOPIC_WORD\]|\[DATE_ANS\]|\[GAME_NAME\]|\[GAME_DESC\]|\[MEM_SAVE\]|\[MEM_LIST\]|\[RECALL_MSG\]|\[MEM_QUOTE\]|\[MOOD_W\]|\[RECHECK\]|\[GIBBERISH\]|\[WIKI\]|\[RUDE\]|\[AGE\]|\[БЕЗ_ВОПРОСА\]|\[ПОСЛЕ_ВОПРОСА\]|\[CALC_LAST\]|\[REV:|\[CALC:|\]|<33|<3|:\)|\)\)\)|\)\)|[а-яА-ЯёЁa-zA-Z]+|[0-9]|[<>|+=.,!?\n\-—:()\[\]\' ]', s)
        return [self.stoi[t] for t in toks if t in self.stoi]
    @staticmethod
    def is_gibberish(t):
        return any(w.lower() != "ххххх" and len(w) >= 5 and (re.search(r'[бвгджзйклмнпрстфхцчшщ]{5,}', w, flags=re.I) or len(re.findall(r'[аеёиоуыэюя]', w, flags=re.I))/len(w) < 0.12) for w in re.findall(r'[а-яА-ЯёЁ]+', t))
    _KB_CACHE = None
    @classmethod
    def search_kb_55k(cls, query, more_mode=False, prev_topic=None):
        import gzip, json, os, difflib
        if cls._KB_CACHE is None:
            cls._KB_CACHE = {}
            if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eurix_kb.json.gz")):
                with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eurix_kb.json.gz"), "rt", encoding="utf-8") as f: cls._KB_CACHE = json.load(f)
            cls._KB_CACHE.update({"ютуб":("YouTube (Ютуб)","крупнейший в мире видеохостинг, где пользователи смотрят, загружают и комментируют видеоролики и стримы."),"шахматы":("Шахматы","настольная логическая игра для двух игроков на 64-клеточной доске, развивающая стратегию и тактику."),"смартфон":("Смартфон","современный мобильный телефон с сенсорным экраном, операционной системой и доступом в интернет.")})
        if more_mode and prev_topic and prev_topic.lower() in cls._KB_CACHE:
            t, d = cls._KB_CACHE[prev_topic.lower()]
            d_c = re.sub(r'^(\d+\.\s*)?(м\.|ж\.|ср\.|мн\.)\s*', '', d)
            rest = d_c[650:].strip()
            return (t, rest if rest else "по этой теме это все основные сведения из моей энциклопедии!")
        q = re.sub(r'[?!.,«»"()]', ' ', query.lower()).strip()
        stop = {"загугли","найди","поищи","объясни","расскажи","про","о","об","что","такое","кто","такой","такая","такие","почему","зачем","как","работает","когда","появился","это"}
        words = [w for w in q.split() if w not in stop and len(w) > 2]
        if not words: return None
        phrase = " ".join(words)
        item = cls._KB_CACHE.get(phrase)
        if not item and len(words) == 1:
            cl = difflib.get_close_matches(phrase, cls._KB_CACHE.keys(), n=1, cutoff=0.76)
            if cl: item = cls._KB_CACHE[cl[0]]
        if not item:
            roots = [w[:max(4, len(w)-2)] for w in words]
            bsc, bit = 0, None
            for k, v in cls._KB_CACHE.items():
                sc = sum(4 for r in roots if k.startswith(r)) + sum(2 for r in roots if r in k)
                if sc > bsc: bsc, bit = sc, v
            if bsc >= 4: item = bit
        if item:
            t, d = item
            d_c = re.sub(r'^(\d+\.\s*)?(м\.|ж\.|ср\.|мн\.)\s*', '', d)
            return (t, d_c)
        return None
    def run_gen(self, prompt, is_st=True, temp=0.85, max_new=95):
        ids = self.encode(prompt)[-140:]; out = []; cache = self.new_cache()
        for si in range(max_new):
            lg = self.next_logits(ids, cache, self.block)
            for bad_tok in ["[TOPIC_NAME]", "[TOPIC_TEXT]", "[TOPIC_WORD]", "[GAME_NAME]", "[GAME_DESC]", "[DATE_ANS]", "[MEM_QUOTE]", "[MOOD_W]", "[AGE]"]:
                if bad_tok in self.stoi and bad_tok not in prompt and not any(k in prompt for k in ["тема", "свободный", "игра", "дата", "[MEM_", "[RECALL_", "веткауточни", "[AGE]"]):
                    lg[self.stoi[bad_tok]] = -1e9
            for bad_tok in ["[GAME_NAME]", "[GAME_DESC]", "[MEM_QUOTE]", "[MOOD_W]", "[AGE]"]:
                if bad_tok in self.stoi and bad_tok not in prompt and not any(k in prompt for k in ["игра", "[MEM_", "[RECALL_", "веткауточни", "[AGE]"]):
                    lg[self.stoi[bad_tok]] = -1e9
            if not is_st and si == 1:
                probs = softmax(lg / temp); ti = np.argsort(probs)[-3:]; tp = probs[ti] / probs[ti].sum(); nxt = int(np.random.choice(ti, p=tp))
            else: nxt = int(np.argmax(lg))
            if self.chars[nxt] in ["<EOS>", "User:"]: break
            ids.append(nxt); out.append(self.chars[nxt])
        raw = "".join(out).split("Zinc:")[0].strip().rstrip("-")
        pretty = "\n".join([l if l.strip().startswith("| ---") else re.sub(r'(?<=[а-яА-ЯёЁa-zA-Z])-(?=[а-яА-ЯёЁa-zA-Z])', '', l).replace("сайтчат", "сайт-чат") for l in raw.split("\n")]).replace("[ПОСЛЕ_ВОПРОСА]", "спо").replace("[БЕЗ_ВОПРОСА]", "")
        return raw, re.sub(r'([а-яА-ЯёЁ])-(?=\s|$)', r'\1', re.sub(r'(^|\s)-([а-яА-ЯёЁ])', r'\1\2', pretty))
    def reply(self, question, temp=0.85, max_new=220):
        raw_q = question.strip()
        self.heart_streak = self.heart_streak + 1 if "<3" in raw_q else max(0, self.heart_streak - 1)
        self.smile_streak = self.smile_streak + 1 if ("))" in raw_q or ":)" in raw_q) else max(0, self.smile_streak - 1)
        text = re.sub(r'(<3+|:\)+|\)+)', '', raw_q).strip()
        low = text.lower().strip("!?., ")
        if getattr(self, "last_wiki_topic", None) and low in ("да","давай","еще","ещё","подробнее","а что еще","а что ещё","продолжай","расскажи еще","расскажи ещё"):
            mr = self.search_kb_55k(text, more_mode=True, prev_topic=self.last_wiki_topic); self.last_wiki_topic = None
            if mr:
                tn, tb = mr; _, a = self.run_gen(f"User: {self.to_syllables('темаеще')}\nZinc:", True)
                return a.replace("[TOPICNAME]", tn).replace("[TOPIC_NAME]", tn).replace("[TOPICTEXT]", tb).replace("[TOPIC_TEXT]", tb)
        if low == "заболел": text = "я заболел"
        elif low == "поссорился": text = "поссорился с другом"
        elif low == "проиграл": text = "проиграл в игре"
        low = text.lower().strip("!?., ")
        if getattr(self, "last_wiki_topic", None) and low in ("да","давай","еще","ещё","подробнее","а что еще","а что ещё","продолжай","расскажи еще","расскажи ещё"):
            mr = self.search_kb_55k(text, more_mode=True, prev_topic=self.last_wiki_topic); self.last_wiki_topic = None
            if mr:
                tn, tb = mr; _, a = self.run_gen(f"User: {self.to_syllables('темаеще')}\nZinc:", True)
                return a.replace("[TOPICNAME]", tn).replace("[TOPIC_NAME]", tn).replace("[TOPICTEXT]", tb).replace("[TOPIC_TEXT]", tb)
        m_dt = re.search(r'(?:когда\s+(?:было|будет)|сколько\s+дней\s+(?:назад|до))\s+(\d{1,2})\s+(январ[яь]|феврал[яь]|март[а]?|апрел[яь]|ма[яй]|июн[яь]|июл[яь]|август[а]?|сентябр[яь]|октябр[яь]|ноябр[яь]|декабр[яь])(?:\s+(\d{4}))?', low)
        if m_dt:
            import datetime
            months = {"январ":1,"феврал":2,"март":3,"апрел":4,"ма":5,"июн":6,"июл":7,"август":8,"сентябр":9,"октябр":10,"ноябр":11,"декабр":12}
            day = int(m_dt.group(1))
            mon = next(v for k, v in months.items() if m_dt.group(2).startswith(k))
            today = datetime.date.today()
            if m_dt.group(3):
                yr = int(m_dt.group(3))
            else:
                cand = datetime.date(today.year, mon, day)
                yr = today.year - 1 if ("было" in low and cand > today) else (today.year + 1 if ("будет" in low and cand < today) else today.year)
            target = datetime.date(yr, mon, day)
            diff = (today - target).days
            wd = ["понедельник","вторник","среда","четверг","пятница","суббота","воскресенье"][target.weekday()]
            if diff > 0:
                return f"{day} {m_dt.group(2)} {yr} года ({wd}) было ровно {diff} дн. назад (сегодня {today.strftime('%d.%m.%Y')}) :)"
            elif diff < 0:
                return f"{day} {m_dt.group(2)} {yr} года ({wd}) наступит через {abs(diff)} дн. (сегодня {today.strftime('%d.%m.%Y')}) :)"
            return f"Это же сегодня — {today.strftime('%d.%m.%Y')} ({wd})!"

        if self.pending_game:
            desc = re.sub(r'^(это\s+)?(игра\s+)?(про\s+)?', '', text.strip("!. "), flags=re.I).strip()
            g_nom = re.sub(r'(ию|у|ю)$', lambda m: 'ия' if m.group(1)=='ию' else ('а' if m.group(1)=='у' else 'я'), self.pending_game)
            self.games_db[g_nom.lower()] = (g_nom, desc)
            self.memory["facts"].append(f"игра {g_nom} (про {desc})")
            self.pending_game = None
            _, ans = self.run_gen(f"User: {self.to_syllables('игразапомни')}\nZinc:", True)
            return ans.replace("[GAME_NAME]", g_nom).replace("[GAME_DESC]", desc)
        m_g_ask = re.search(r'(?:про что|ты помнишь(?:\s+игру)?)\s+([а-яА-ЯёЁa-zA-Z0-9\s-]{2,25})', low)
        if m_g_ask:
            q_g = m_g_ask.group(1).strip()
            for k_g, (orig_g, desc_g) in self.games_db.items():
                if q_g in k_g or k_g in q_g or q_g[:4] == k_g[:4]:
                    _, ans = self.run_gen(f"User: {self.to_syllables('играрасскажи')}\nZinc:", True)
                    return ans.replace("[GAME_NAME]", orig_g).replace("[GAME_DESC]", desc_g)
        m_play = re.search(r'(?:я\s+)?играю\s+в\s+([а-яА-ЯёЁa-zA-Z0-9\s-]{2,25})', text.strip("!. "), flags=re.I)
        if m_play:
            g_raw = m_play.group(1).strip()
            if not any(x in g_raw.lower() for x in ["майнкрафт", "бравл старс", "бравл"]):
                for k_g, (orig_g, desc_g) in self.games_db.items():
                    if g_raw.lower()[:4] == k_g[:4]:
                        _, ans = self.run_gen(f"User: {self.to_syllables('играрасскажи')}\nZinc:", True)
                        return ans.replace("[GAME_NAME]", orig_g).replace("[GAME_DESC]", desc_g)
                self.pending_game = g_raw
                _, ans = self.run_gen(f"User: {self.to_syllables('играспроси')}\nZinc:", True)
                return ans.replace("[GAME_NAME]", g_raw)

        m_rem = re.match(r'^(?:запомни|запиши)(?:,\s*что|\s+что)?\s+(.+)$', text, flags=re.I)
        if m_rem:
            fact = m_rem.group(1).strip(); self.memory["facts"].append(fact)
            _, ans = self.run_gen("User: [MEM_SAVE]\nZinc:", True)
            return f"Записал в глобальную память! Теперь я буду помнить: «{fact}» :)"
        if re.search(r'(что ты (обо мне )?(знаешь|помнишь)|моя память)', low):
            items = ([f"тебя зовут {self.memory['name']}"] if self.memory["name"] else []) + ([f"тебе {self.memory['age']} лет"] if self.memory["age"] else []) + self.memory["facts"]
            summary = ", ".join(items) if items else "пока ничего, но ты можешь сказать «запомни ...»!"
            _, ans = self.run_gen("User: [MEM_LIST]\nZinc:", True)
            return ans.replace("[MEM_QUOTE]", summary).replace(" :)", ".").replace(":)", "")
        if re.search(r'(помнишь.*(говорил|писал|сказал)|о чём мы говорили|что я (тебе )?(говорил|писал))', low) and "лет" not in low and "зовут" not in low:
            if not self.user_msgs: return "Мы только начали наш разговор — ты пока ничего такого не говорил!"
            qw = set(re.findall(r'[а-яА-ЯёЁ]{3,}', low)) - {"помнишь", "тебе", "говорил", "сказал", "раньше", "писал"}
            quote = max(self.user_msgs, key=lambda m: len(qw & set(re.findall(r'[а-яА-ЯёЁ]{3,}', m.lower())))) if qw else self.user_msgs[-1]
            _, ans = self.run_gen("User: [RECALL_MSG]\nZinc:", True)
            return ans.replace("[MEM_QUOTE]", quote).replace("Помню-помню", "Помню-помню").replace(" :)", ".").replace(":)", "")
        self.user_msgs.append(text); self.user_msgs = self.user_msgs[-25:]
        m_age = re.search(r'(?:мне|мой возраст)\s+(\d{1,3})(?:\s*(?:лет|год|года))?\b', text, flags=re.I)
        if m_age: self.memory["age"] = m_age.group(1); text = text[:m_age.start(1)] + "[AGE]" + text[m_age.end(1):]
        task_name = None
        m_task = re.search(r'(?:^|\s)[уУ]\s+([а-яА-ЯёЁa-zA-Z]+)\s+(?:было|\d+)', text)
        if m_task and m_task.group(1).lower() not in ["меня", "него", "неё", "нас", "них"]:
            task_name = m_task.group(1)[0].upper() + m_task.group(1)[1:]; text = text[:m_task.start(1)] + "ххххх" + text[m_task.end(1):]
        else:
            for pat in [r'(?:меня зовут|мо[её] имя|зови меня)\s+([а-яА-ЯёЁa-zA-Z0-9_-]+)', r'(?:^|[!.,?\s])я\s+([а-яА-ЯёЁa-zA-Z0-9_-]+)(?=$|[!.,?\s)])']:
                m = re.search(pat, text, flags=re.I)
                if m and m.group(1).lower() not in ["тут", "здесь", "хорошо", "отлично", "супер", "нормально", "норм", "готов", "дома", "всё", "люблю", "устал"]:
                    self.memory["name"] = m.group(1)[0].upper() + m.group(1)[1:]; text = text[:m.start(1)] + "ххххх" + text[m.end(1):]; break
            else:
                if self.memory["name"]: text = re.sub(rf'\b{re.escape(self.memory["name"])}\b', "ххххх", text, flags=re.I)
        low = text.lower().strip("!?., ")
        if getattr(self, "last_wiki_topic", None) and low in ("да","давай","еще","ещё","подробнее","а что еще","а что ещё","продолжай","расскажи еще","расскажи ещё"):
            mr = self.search_kb_55k(text, more_mode=True, prev_topic=self.last_wiki_topic); self.last_wiki_topic = None
            if mr:
                tn, tb = mr; _, a = self.run_gen(f"User: {self.to_syllables('темаеще')}\nZinc:", True)
                return a.replace("[TOPICNAME]", tn).replace("[TOPIC_NAME]", tn).replace("[TOPICTEXT]", tb).replace("[TOPIC_TEXT]", tb); mm = re.search(r'(\d+)\s*([+-])\s*(\d+)', text)
        mm = re.search(r"(\d+)\s*([+-])\s*(\d+)", text)
        if mm: self.last_raw_expr = f"{mm.group(1)}{mm.group(2)}{mm.group(3)}"
        is_logic = any(w in low for w in ["было", "первый", "второй", "третий", "сколько", "отдал", "сравни", "таблиц", "что больше"]) or bool(mm)
        known_q = any(k in low for k in ["привет","здравствуй","как дела","кто тебя","кто ты","сломаешься","смысл жизни","любишь есть","друзья","шутку","скучно","столица","где находится","марс","планета","сатурн","черная дыра","чёрная дыра","луны","факт","python","питон","переменная","нейросеть","загадк","города","переведи","по английски","по-английски","помнишь","обо мне","плохо","устал","оценку","поссорился","заболел","проиграл","легче","лампочка","время","книга","яма","рим","дублин","краков","варшава"])
        auto_wiki_q = bool(re.match(r'^(загугли|найди|поищи|что такое|кто такой|кто такая|объясни|расскажи про|почему|зачем|как работает|когда появился|сколько)', low)) and not known_q and "ты" not in low
        wiki_fact = self.search_kb_55k(text) if auto_wiki_q else None
        good_w, bad_w = ["хорошо", "отлично", "супер", "нормально", "норм", "класс", "круто", "прекрасно"], ["плохо", "грустно", "ужасно", "печально", "отстой", "фигово"]
        foll = bool(self.last_dialog_turn and re.match(r'^(в майнкрафт|в бравл старс|да на чем|устал в школе|спасибо стало легче)$', low))
        if self.is_gibberish(text): prompt, is_st = "User: [GIBBERISH]\nZinc:", True
        elif self.RUDE_RE.search(low): prompt, is_st = "User: [RUDE]\nZinc:", True
        elif self.last_task_turn and self.DISPUTE_RE.search(low) and not is_logic: prompt, is_st = f"{self.last_task_turn}\nUser: [RECHECK]\nZinc:", True
        elif wiki_fact: prompt, is_st = "User: [WIKI]\nZinc:", True
        elif self.awaiting_clarify and low in good_w: prompt, is_st, self.awaiting_clarify = f"User: {self.to_syllables('веткахорошо')}\nZinc:", True, False
        elif self.awaiting_clarify and low in bad_w: prompt, is_st, self.awaiting_clarify = f"User: {self.to_syllables('веткаплохо')}\nZinc:", True, False
        elif self.asked_mood and low not in (good_w + bad_w + ["привет", "здравствуй", "приветик", "хай", "ку", "здарова", "салют"]) and not is_logic and not wiki_fact and len(low.split()) <= 2 and not self.is_gibberish(text):
            self.custom_word, self.awaiting_clarify = low, True
            prompt, is_st = f"User: {self.to_syllables('веткауточни')}\nZinc:", True
        elif low in (good_w + bad_w):
            self.awaiting_clarify = False; prompt, is_st = f"User: {self.to_syllables(low)} {'[ПОСЛЕ_ВОПРОСА]' if self.asked_mood else '[БЕЗ_ВОПРОСА]'}\nZinc:", True
        if not is_logic and not foll and not known_q and re.match(r'^(загугли|найди|поищи|объясни|расскажи про|что такое|кто такой|кто такая|почему|зачем|как работает|когда появился)', low) and "ты" not in low:
            wf = self.search_kb_55k(text)
            if wf:
                tn, tb = wf; self.last_wiki_topic = tn
                _, a = self.run_gen(f"User: {self.to_syllables('темаинфо')}\nZinc:", True)
                return a.replace("[TOPICNAME]", tn).replace("[TOPIC_NAME]", tn).replace("[TOPICTEXT]", tb).replace("[TOPIC_TEXT]", tb)
            return "Не удалось найти определение по этому запросу — попробуй задать вопрос другими словами!"
        else:
            q_s, self.awaiting_clarify = self.syll_safe(text), False
            words_det = [w for w in re.findall(r'[а-яА-ЯёЁ]{4,}', text) if w.lower() not in ["сегодня","вчера","очень","просто","потому","когда","потом","меня","тебя","один","было","были"]]
            if not is_logic and not foll and not known_q and len(words_det) >= 2 and "играю в" not in low and not any(w in low for w in ["сделай","создай","игр","симулятор"]) and "шахмат" not in low and "ютуб" not in low and "когда было" not in low:
                topic_w = " ".join(words_det[-2:])
                _, ans = self.run_gen(f"User: {self.to_syllables('свободныйподхват')}\nZinc:", True)
                return ans.replace("[TOPICWORD]", topic_w).replace("[TOPIC_WORD]", topic_w)
            prompt, is_st = (f"{self.last_dialog_turn}\nUser: {q_s}\nZinc:" if foll else f"User: {q_s}\nZinc:"), (is_logic or foll)
        raw, pretty = self.run_gen(prompt, is_st, temp, max_new)
        if is_logic: self.last_task_turn = f"User: {self.syll_safe(text)}\nZinc: {raw} <EOS>"
        self.last_dialog_turn = f"User: {self.syll_safe(text)}\nZinc: {raw} <EOS>"
        self.asked_mood = any(q in pretty.lower() for q in ["как у тебя дела", "как проходит твой день", "как твоё настроение", "как твои дела", "а у тебя как"])
        pretty = re.sub(r'\[REV:(\d+)\]', lambda m: m.group(1)[::-1], pretty).replace("[MOOD_W]", self.custom_word)
        if "[AGE]" in text and self.memory["age"]: return f"Отлично, запомнил, что тебе {self.memory['age']}! Буду иметь в виду в нашей беседе."
        if "[AGE]" in text and ("[MEM_QUOTE]" in pretty or "нанил" in pretty or "тепомнил" in pretty): pretty = f"Отлично, запомнил, что тебе {self.memory['age']}! Буду иметь в виду в нашей беседе."
        if "[CALC_LAST]" in pretty and self.last_raw_expr:
            a, b = map(int, re.split(r'[+-]', self.last_raw_expr))
            pretty = pretty.replace("[CALC_LAST]", f"\n[Калькулятор]: {a} {'+' if '+' in self.last_raw_expr else '-'} {b} = {a + b if '+' in self.last_raw_expr else a - b}")
        active = task_name or self.memory["name"]
        pretty = (pretty.replace("ххххх", active) if active else pretty.replace(", ххххх", "").replace("ххххх", "друг")).replace("[AGE]", self.memory["age"] or "")
        if wiki_fact: return wiki_fact
        if bool(re.match(r"^(загугли|найди|поищи|что такое|кто такой|кто такая|объясни)", low)) and "ты" not in low: return "Не удалось подключиться к Википедии по этому запросу — попробуй уточнить название!"
        if self.memory["name"] and self.memory["name"] not in pretty and not is_logic and not pretty.endswith("?"):
            self.name_turn_cd += 1
            if self.name_turn_cd % 2 == 0: pretty = pretty.rstrip(".!") + f", {self.memory['name']}!"
        if "| Числа |" not in pretty and "[Калькулятор]" not in pretty:
            if self.smile_streak == 0 and self.heart_streak == 0: pretty = pretty.replace(" :)", ".").replace(":)", "")
            elif self.heart_streak >= 1: pretty = (pretty.rstrip(".!") + " <3" if "<3" not in pretty else pretty) + " ❤️"
            elif self.smile_streak >= 2: pretty = (pretty.rstrip(".!") + " ))" if not pretty.endswith("))") else pretty) + " 😊"
        m_cd = re.search(r'\[CODER:(space|clicker|race|io|3d)\]', pretty)
        if m_cd and ZINC_CODER is not None:
            g_html = ZINC_CODER.generate_game(m_cd.group(0))
            pretty = pretty.replace(m_cd.group(0), f"```html\n{g_html}\n```")
        return re.sub(r"[.,\s]+Не!$", ".", pretty).replace("..", ".")


class MathNet(Net):
    def gen(self, prompt, n):
        ids = self.encode(prompt)
        out = ""; cache = self.new_cache()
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
        out = ""; cache = self.new_cache()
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


GEN_TRIGGERS = ("сгенер", "нарису", "нарисов", "generate", "draw")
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



class NickelNet(Net):
    def __init__(self, allw):
        super().__init__(allw, "nickel.", n_layer=6, n_head=6, act="gelu")
        self.bpe_vocab = sorted([c for c in self.chars if isinstance(c, str) and c], key=len, reverse=True)
    @staticmethod
    def _to_bpe(s): return s.replace(" ", "Ġ").replace("\n", "Ċ")
    @staticmethod
    def _from_bpe(s): return s.replace("Ġ", " ").replace("Ċ", "\n")
    def encode(self, s):
        s = self._to_bpe(s); ids, i = [], 0
        while i < len(s):
            for tok in self.bpe_vocab:
                if tok and s.startswith(tok, i):
                    ids.append(self.stoi[tok]); i += len(tok); break
            else: i += 1
        return ids
    def generate_game(self, query):
        ids = self.encode(f"<user>{query.lower().strip()}</user>\n<think>\n")
        cache = self.new_cache(); out, thinking = [], True
        for step in range(950):
            lg = self.next_logits(ids, cache, self.block)
            p = softmax(lg / ((0.2 if step < 20 else 0.85) if thinking else 0.15))
            nxt = int(np.random.choice(len(p), p=p)); tok = self.chars[nxt]
            if tok == "<eos>": break
            ids.append(nxt)
            if tok == "</think>": thinking = False; continue
            out.append(tok)
            if "</script>" in self._from_bpe("".join(out)): break
        raw = self._from_bpe("".join(out))
        if "<canvas" in raw:
            th, cd = raw.split("<canvas", 1)
            cd = "<canvas" + cd[:cd.find("</script>") + 9]
        else: th, cd = "", raw
        html = f"<!DOCTYPE html><html lang='ru'><head><meta charset='UTF-8'><style>body{{margin:0;background:#09090b;display:flex;justify-content:center;align-items:center;height:100vh}}canvas{{border:2px solid #38bdf8;border-radius:8px}}</style></head><body>\n{cd.strip()}\n</body></html>"
        return th.strip(), html

NICKEL = None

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
_zw = load_pkl("zinc_weights.pkl")
if _zw and "coder.chars" in _zw: ZINC_CODER = ZincCoderNet(_zw)
_nw = load_pkl("nickel_weights.pkl")
if _nw and "nickel.chars" in _nw: NICKEL = NickelNet(_nw)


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


def kb_answer(text):
    """Режим 'Поиск в базе данных': ищем по eurix_kb.json.gz, без нейросети."""
    r = ZincChat.search_kb_55k(text)
    if r is None:
        return {"pre": "Ищу в базе...", "text": "В базе ничего не нашёл. Попробуй другое слово, например: шахматы, ютуб, смартфон."}
    title, desc = r
    return {"pre": "Ищу в базе...", "text": title + " — " + desc}


def answer(text, model_name, history=None, mode=None, name=None):
    if mode == "kb":
        return kb_answer(text)
    if mode == "game":
        if NICKEL is None: return {"pre": None, "text": "Положи nickel_weights.pkl рядом с сервером!"}
        th, html = NICKEL.generate_game(text)
        return {"pre": th or "Проектирую игру...", "text": f"```html\n{html}\n```"}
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
