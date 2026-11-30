<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Eurix</title>
<style>
:root{--bg:#fff;--surface:#f4f6f8;--hover:#ebeff3;--border:#e5e7eb;--text:#111827;--muted:#6b7280;--accent:#2563eb;--soft:#eff6ff;--accb:#93c5fd}
html,body,div,span,button,textarea,input,header,main,aside,form,p,label{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);min-height:100dvh;display:flex;justify-content:center}
.app{width:100%;max-width:480px;height:100dvh;display:flex;flex-direction:column;position:relative;overflow:hidden}
.topbar{position:relative;z-index:25;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:10px 12px}
.left{display:flex;align-items:center;gap:4px}
.icon-btn{width:38px;height:38px;border-radius:12px;border:1px solid transparent;background:transparent;color:var(--text);display:inline-flex;align-items:center;justify-content:center;cursor:pointer}
.icon-btn:active{transform:scale(.95)}
.picker{position:relative}
.models-btn{display:inline-flex;align-items:center;gap:5px;padding:7px 10px;border-radius:10px;border:none;background:transparent;color:var(--text);font-size:15px;font-weight:600;cursor:pointer}
.models-btn:active{background:var(--surface)}
.chev{display:inline-flex;transition:transform .2s}
.picker.open .chev{transform:rotate(180deg)}
.menu{position:absolute;top:calc(100% + 6px);left:0;width:240px;padding:6px;border-radius:14px;background:var(--bg);border:1px solid var(--border);box-shadow:0 12px 30px rgba(0,0,0,.08);opacity:0;visibility:hidden;transform:translateY(-5px);transition:opacity .15s,transform .15s,visibility .15s;z-index:35}
.picker.open .menu{opacity:1;visibility:visible;transform:none}
.opt{width:100%;display:flex;align-items:center;justify-content:space-between;gap:10px;padding:10px 12px;border-radius:10px;border:1px solid transparent;background:transparent;color:var(--text);font-size:14px;font-weight:600;text-align:left}
.opt.active{background:var(--soft);border-color:var(--accb);color:#1d4ed8;cursor:pointer}
.opt.soon{color:var(--muted);font-weight:500;cursor:default}
.opt small{font-size:11.5px;color:var(--muted);font-weight:400}
.check{width:20px;height:20px;border-radius:6px;display:inline-flex;align-items:center;justify-content:center;font-size:13px;font-weight:700;background:var(--accent);color:#fff}
.backdrop{position:fixed;inset:0;background:rgba(15,23,42,.28);opacity:0;visibility:hidden;transition:opacity .2s,visibility .2s;z-index:40}
.backdrop.open{opacity:1;visibility:visible}
.drawer{position:fixed;top:0;left:0;width:min(300px,82vw);height:100dvh;background:var(--bg);border-right:1px solid var(--border);transform:translateX(-100%);transition:transform .22s;z-index:50;display:flex;flex-direction:column;padding:14px 12px}
.drawer.open{transform:none}
.dhead{display:flex;align-items:center;justify-content:space-between;padding:4px 6px 12px;border-bottom:1px solid var(--border);margin-bottom:10px}
.dtitle{font-size:14px;font-weight:700}
.dnew{padding:6px 10px;border-radius:10px;border:1px solid var(--border);background:var(--surface);color:var(--text);font-size:12.5px;font-weight:600;cursor:pointer}
.list{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:4px}
.item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:9px 10px;border-radius:11px;cursor:pointer}
.item:active{background:var(--surface)}
.item.active{background:var(--soft);color:#1d4ed8;font-weight:600}
.item-title{flex:1;font-size:13.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.rename-input{flex:1;min-width:0;padding:4px 8px;font-size:13.5px;font-family:inherit;border:1px solid var(--accent);border-radius:8px;outline:none}
.rename-btn{width:26px;height:26px;border-radius:8px;border:none;background:transparent;color:var(--muted);display:inline-flex;align-items:center;justify-content:center;cursor:pointer}
.stage{flex:1;position:relative;display:flex;flex-direction:column;min-height:0}
.fade{position:sticky;top:0;height:44px;margin-bottom:-44px;background:linear-gradient(to bottom,#fff 0%,rgba(255,255,255,.88) 45%,rgba(255,255,255,0) 100%);pointer-events:none;z-index:10}
.chat{flex:1;overflow-y:auto;padding:16px 16px 24px;display:flex;flex-direction:column;gap:18px}
.msg{font-size:15px;line-height:1.55;word-wrap:break-word;white-space:pre-wrap;animation:in .16s ease}
@keyframes in{from{opacity:0;transform:translateY(3px)}to{opacity:1;transform:none}}
.msg.user{align-self:flex-end;max-width:82%;padding:10px 14px;border-radius:18px;background:var(--surface)}
.msg.bot{align-self:flex-start;width:100%;color:#0f172a}
.msg.bot.wait{color:var(--muted)}
.down{position:absolute;right:16px;bottom:12px;width:36px;height:36px;border-radius:50%;border:1px solid var(--border);background:rgba(255,255,255,.96);color:var(--text);box-shadow:0 4px 14px rgba(0,0,0,.08);display:inline-flex;align-items:center;justify-content:center;cursor:pointer;opacity:0;visibility:hidden;transition:opacity .16s,visibility .16s;z-index:15}
.down.visible{opacity:1;visibility:visible}
.cwrap{position:relative;z-index:20;padding:8px 14px 14px;background:#fff}
.composer{display:flex;align-items:flex-end;gap:8px;padding:7px 7px 7px 14px;border-radius:22px;background:var(--surface);border:1px solid var(--border)}
.composer:focus-within{background:#fff;border-color:#cbd5e1}
.input{flex:1;border:none;outline:none;background:transparent;color:var(--text);font-family:inherit;font-size:15px;line-height:1.4;max-height:120px;resize:none;padding:5px 0}
.input::placeholder{color:var(--muted)}
.send{width:36px;height:36px;border-radius:50%;border:none;background:#e2e6ec;color:#111827;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;flex-shrink:0}
.send.has-text{background:#3b82f6;color:#000}
.send:disabled{opacity:.6}

@media (min-width:900px){
  .app{max-width:820px}
  .msg{font-size:16px}
  .msg.user{max-width:75%}
}
</style>
</head>
<body>
<div class="backdrop" id="backdrop"></div>

<aside class="drawer" id="drawer">
  <div class="dhead"><span class="dtitle">Чаты</span><button class="dnew" id="dnew" type="button">+ Новый</button></div>
  <div class="list" id="list"></div>
</aside>

<div class="app">
  <header class="topbar">
    <div class="left">
      <button class="icon-btn" id="burger" type="button" aria-label="Чаты">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
      </button>
      <div class="picker" id="picker">
        <button class="models-btn" id="modelsBtn" type="button"><span>Eurix</span>
          <span class="chev"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg></span>
        </button>
        <div class="menu">
          <div class="opt active"><span>Ferrumein 0.2.9</span><span class="check">✓</span></div>
          <div class="opt soon"><span>Cobalt</span><small>скоро</small></div>
          <div class="opt soon"><span>Zinc</span><small>скоро</small></div>
          <div class="opt soon"><span>Silver</span><small>скоро</small></div>
          <div class="opt soon"><span>Tungsten</span><small>скоро</small></div>
        </div>
      </div>
    </div>
    <button class="icon-btn" id="newChat" type="button" aria-label="Новый чат">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>
    </button>
  </header>

  <div class="stage">
    <div class="fade"></div>
    <main class="chat" id="chat"></main>
    <button class="down" id="down" type="button" aria-label="Вниз">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
    </button>
  </div>

  <div class="cwrap">
    <form class="composer" id="composer">
      <textarea class="input" id="prompt" rows="1" placeholder="Спросите что-нибудь..." autocomplete="off"></textarea>
      <button class="send" id="send" type="submit" aria-label="Отправить">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>
      </button>
    </form>
  </div>
</div>

<script>
var KEY = "eurix_chats_v1";
var $ = function (id) { return document.getElementById(id); };
var chatEl = $("chat"), promptEl = $("prompt"), sendBtn = $("send");
var busy = false, editingId = null, pendingHistory = [];

function store(k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

function newChat() {
  return {
    id: "c" + Date.now() + Math.random().toString(36).slice(2, 6),
    title: "Новый чат", custom: false,
    messages: [{ role: "bot", text: "Привет! Я Ferrumein 0.2.9. Можешь поговорить со мной, спросить пример (73 x 23, 399393 + 202) или сказать: меня зовут ... Я запомню." }]
  };
}

var state = (function () {
  try {
    var p = JSON.parse(load(KEY));
    if (p && p.chats && p.chats.length) return p;
  } catch (e) {}
  var f = newChat();
  return { chats: [f], active: f.id };
})();

function save() { store(KEY, JSON.stringify(state)); }
function active() {
  for (var i = 0; i < state.chats.length; i++) if (state.chats[i].id === state.active) return state.chats[i];
  return state.chats[0];
}

function toBottom(smooth) { chatEl.scrollTo({ top: chatEl.scrollHeight, behavior: smooth ? "smooth" : "auto" }); }
function updDown() { $("down").classList.toggle("visible", chatEl.scrollHeight - chatEl.scrollTop - chatEl.clientHeight > 80); }
chatEl.addEventListener("scroll", updDown);
$("down").addEventListener("click", function () { toBottom(true); });

function renderMessages() {
  chatEl.innerHTML = "";
  active().messages.forEach(function (m) {
    var el = document.createElement("div");
    el.className = "msg " + m.role + (m.wait ? " wait" : "");
    el.textContent = m.text;
    chatEl.appendChild(el);
  });
  toBottom(false);
  updDown();
}

function openDrawer(on) {
  $("drawer").classList.toggle("open", on);
  $("backdrop").classList.toggle("open", on);
  if (!on) { editingId = null; renderList(); }
}
$("burger").addEventListener("click", function () { openDrawer(true); });
$("backdrop").addEventListener("click", function () { openDrawer(false); });

function addChat() {
  var f = newChat();
  state.chats.unshift(f);
  state.active = f.id;
  save(); renderAll(); openDrawer(false); promptEl.focus();
}
$("newChat").addEventListener("click", addChat);
$("dnew").addEventListener("click", addChat);

$("modelsBtn").addEventListener("click", function (e) { e.stopPropagation(); $("picker").classList.toggle("open"); });
document.addEventListener("click", function (e) { if (!$("picker").contains(e.target)) $("picker").classList.remove("open"); });

function renderList() {
  var box = $("list");
  box.innerHTML = "";
  state.chats.forEach(function (c) {
    var item = document.createElement("div");
    item.className = "item" + (c.id === state.active ? " active" : "");
    if (editingId === c.id) {
      var inp = document.createElement("input");
      inp.className = "rename-input"; inp.value = c.title;
      var done = function () {
        var v = inp.value.trim();
        if (v) { c.title = v; c.custom = true; }
        editingId = null; save(); renderList();
      };
      inp.addEventListener("keydown", function (e) { if (e.key === "Enter") { e.preventDefault(); done(); } });
      inp.addEventListener("blur", done);
      item.appendChild(inp); box.appendChild(item);
      setTimeout(function () { inp.focus(); inp.select(); }, 0);
      return;
    }
    var t = document.createElement("span");
    t.className = "item-title"; t.textContent = c.title;
    item.addEventListener("click", function () { state.active = c.id; save(); renderAll(); openDrawer(false); });
    var rb = document.createElement("button");
    rb.className = "rename-btn"; rb.type = "button"; rb.setAttribute("aria-label", "Переименовать");
    rb.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>';
    rb.addEventListener("click", function (e) { e.stopPropagation(); editingId = c.id; renderList(); });
    item.appendChild(t); item.appendChild(rb); box.appendChild(item);
  });
}

function renderAll() { renderMessages(); renderList(); updSend(); }
function updSend() { sendBtn.classList.toggle("has-text", promptEl.value.trim().length > 0); }

/* ---------- связь с моделью ---------- */
/* Если сайт открыт с твоего сервера, адрес берётся автоматически.
   Для APK / локального файла подставляется адрес ниже. */
var DEFAULT_API = "https://eurix.onrender.com";
var apiUrl = (location.protocol.indexOf("http") === 0 ? location.origin : DEFAULT_API);

function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

function askOnce(text) {
  var ctrl = new AbortController();
  var timer = setTimeout(function () { ctrl.abort(); }, 90000);
  return fetch(apiUrl + "/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: text, model: "ferrumein14", history: pendingHistory }),
    signal: ctrl.signal
  }).then(function (r) {
    clearTimeout(timer);
    if (!r.ok) throw new Error("http " + r.status);
    return r.json();
  }).catch(function (e) { clearTimeout(timer); throw e; });
}

function askModel(text, onWake, tries) {
  var wt = onWake ? setTimeout(onWake, 8000) : null;
  var left = tries || 3;
  function attempt() {
    return askOnce(text).catch(function (e) {
      left -= 1;
      if (left <= 0) throw e;
      return sleep(3000).then(attempt);
    });
  }
  return attempt().then(function (d) { clearTimeout(wt); return d; },
                        function (e) { clearTimeout(wt); throw e; });
}

function send(text) {
  if (busy) return;
  var chat = active();
  var first = !chat.messages.some(function (m) { return m.role === "user"; });
  pendingHistory = chat.messages.filter(function (m) { return m.role === "user"; }).map(function (m) { return m.text; }).slice(-30);
  chat.messages.push({ role: "user", text: text });
  if (first && !chat.custom) chat.title = text.length > 36 ? text.slice(0, 36) + "…" : text;
  var bot = { role: "bot", text: "Думаю...", wait: true };
  chat.messages.push(bot);
  save(); renderAll();

  busy = true; sendBtn.disabled = true;
  askModel(text, function () { bot.text = "Думаю, это может занять до минуты..."; renderMessages(); }).then(function (d) {
    if (d.pre) {
      bot.text = d.pre; renderMessages();
      return sleep(2000).then(function () { return d; });
    }
    return d;
  }).then(function (d) {
    bot.text = d.text || "(пустой ответ)";
    bot.wait = false;
  }).catch(function () {
    bot.text = "Не получилось достучаться до модели. Попробуй ещё раз через минуту.";
    bot.wait = false;
  }).then(function () {
    busy = false; sendBtn.disabled = false;
    save(); renderMessages();
  });
}

promptEl.addEventListener("input", function () {
  promptEl.style.height = "auto";
  promptEl.style.height = Math.min(promptEl.scrollHeight, 120) + "px";
  updSend();
});
promptEl.addEventListener("keydown", function (e) {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("composer").requestSubmit(); }
});
$("composer").addEventListener("submit", function (e) {
  e.preventDefault();
  var text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = ""; promptEl.style.height = "auto"; updSend();
  send(text);
});

fetch(apiUrl + "/ping").catch(function () {});
renderAll();
</script>
</body>
</html>
