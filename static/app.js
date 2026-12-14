(() => {
  const $ = (id) => document.getElementById(id);
  const chat = $("chat"), input = $("input"), sendBtn = $("sendBtn");
  let sessionId = localStorage.getItem("docmind_sid") || null;
  let busy = false;

  /* ---------- helpers ---------- */
  const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function toast(msg) {
    const t = $("toast"); t.textContent = msg; t.classList.add("show");
    setTimeout(() => t.classList.remove("show"), 2800);
  }
  function setStatus(text, isBusy) {
    $("statusText").textContent = text;
    $("statusPill").classList.toggle("busy", isBusy);
  }
  async function api(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) {
      let detail = r.statusText;
      try { detail = (await r.json()).detail || detail; } catch {}
      throw new Error(detail);
    }
    return r.json();
  }

  /* Minimal safe markdown: escape first, then format */
  function renderMarkdown(text, msgId) {
    const lines = esc(text).split("\n");
    let html = "", list = null;
    const inline = (s) => s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>")
      .replace(/\[(\d+)\]/g, `<button class="cite" data-msg="${msgId}" data-n="$1">$1</button>`);
    const close = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const raw of lines) {
      const line = raw.trim();
      let m;
      if ((m = line.match(/^[-*•]\s+(.*)/))) {
        if (list !== "ul") { close(); html += "<ul>"; list = "ul"; }
        html += `<li>${inline(m[1])}</li>`;
      } else if ((m = line.match(/^\d+[.)]\s+(.*)/))) {
        if (list !== "ol") { close(); html += "<ol>"; list = "ol"; }
        html += `<li>${inline(m[1])}</li>`;
      } else if (!line) { close(); }
      else { close(); html += `<p>${inline(line.replace(/^#{1,6}\s*/, "**") + (/^#{1,6}\s/.test(line) ? "**" : ""))}</p>`; }
    }
    close();
    return html;
  }

  /* ---------- documents ---------- */
  async function loadDocs() {
    const docs = await api("/api/docs");
    $("docCount").textContent = docs.length;
    const list = $("docList");
    list.innerHTML = docs.length ? "" : '<div class="no-docs">No documents yet</div>';
    docs.forEach((d) => {
      const el = document.createElement("div");
      el.className = "doc";
      el.innerHTML = `<div class="doc-ico">PDF</div>
        <div class="doc-info"><div class="doc-name" title="${esc(d.name)}">${esc(d.name)}</div>
        <div class="doc-meta">${d.pages} pages · ${d.chunks} chunks</div></div>
        <button class="doc-del" title="Delete">✕</button>`;
      el.querySelector(".doc-del").onclick = async () => {
        if (!confirm(`Delete "${d.name}" from the index?`)) return;
        await api("/api/docs/" + encodeURIComponent(d.name), { method: "DELETE" });
        toast("Document removed"); loadDocs();
      };
      list.appendChild(el);
    });
    const scope = $("scope"), cur = scope.value;
    scope.innerHTML = '<option value="">All documents</option>' +
      docs.map((d) => `<option value="${esc(d.name)}">${esc(d.name)}</option>`).join("");
    scope.value = docs.some((d) => d.name === cur) ? cur : "";
  }

  async function uploadFiles(files) {
    const pdfs = [...files].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (!pdfs.length) return toast("Please choose PDF files");
    const fd = new FormData(); pdfs.forEach((f) => fd.append("files", f));
    $("progress").hidden = false; $("progressText").textContent = `Indexing ${pdfs.length} file(s)…`;
    setStatus("Indexing", true);
    try {
      const res = await api("/api/upload", { method: "POST", body: fd });
      const ok = res.filter((r) => !r.error).length;
      toast(`${ok} document(s) indexed` + (ok < res.length ? `, ${res.length - ok} failed` : ""));
      await loadDocs();
    } catch (e) { toast("Upload failed: " + e.message); }
    $("progress").hidden = true; setStatus("Ready", false);
  }

  const dz = $("dropzone"), fi = $("fileInput");
  dz.onclick = () => fi.click();
  fi.onchange = () => { uploadFiles(fi.files); fi.value = ""; };
  ["dragover", "dragenter"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (ev) => uploadFiles(ev.dataTransfer.files));

  /* ---------- chat ---------- */
  let msgCounter = 0;
  function addMessage(role, html, extra = "") {
    $("empty")?.remove();
    const id = ++msgCounter;
    const wrap = document.createElement("div");
    wrap.className = "msg " + role; wrap.id = "msg" + id;
    wrap.innerHTML = `<div class="avatar">${role === "user" ? "U" : "D"}</div><div class="bubble ${extra}">${html}</div>`;
    chat.appendChild(wrap); chat.scrollTop = chat.scrollHeight;
    return { id, wrap, bubble: wrap.querySelector(".bubble") };
  }

  function sourcesHtml(sources, id) {
    return `<details class="details" open><summary>📎 ${sources.length} source(s)</summary><div class="sources">` +
      sources.map((s, i) => `<div class="src" id="src-${id}-${i + 1}">
        <div class="src-head"><span class="src-n">${i + 1}</span>${esc(s.source)} <span>· page ${s.page}</span>
        <span class="src-score">relevance ${s.score.toFixed(2)}</span></div>
        <div class="src-text">${esc(s.text)}</div></div>`).join("") + "</div></details>";
  }

  async function send(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true; sendBtn.disabled = true; input.value = ""; autosize();
    addMessage("user", `<p>${esc(text)}</p>`);
    const bot = addMessage("bot", '<div class="typing"><span></span><span></span><span></span></div>');
    setStatus("Thinking", true);
    try {
      const res = await api("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text, session_id: sessionId, top_k: +$("topk").value,
          multi_query: $("multi").checked, source: $("scope").value || null,
        }),
      });
      sessionId = res.session_id; localStorage.setItem("docmind_sid", sessionId);
      let html = renderMarkdown(res.answer, bot.id);
      if (res.sources.length) html += sourcesHtml(res.sources, bot.id);
      html += `<details class="details"><summary>⚙️ Pipeline details</summary>
        <div class="meta-row"><b>Standalone question:</b> ${esc(res.standalone_question)}</div>
        <div class="meta-row"><b>Search queries:</b><br>${res.queries.map((q) => `<span class="tag">${esc(q)}</span>`).join("")}</div></details>`;
      bot.bubble.innerHTML = html;
    } catch (e) {
      bot.bubble.classList.add("error-bubble");
      bot.bubble.innerHTML = `<p>⚠️ ${esc(e.message)}</p>`;
    }
    busy = false; sendBtn.disabled = false; setStatus("Ready", false);
    chat.scrollTop = chat.scrollHeight; input.focus();
  }

  /* citation click -> highlight source card */
  chat.addEventListener("click", (e) => {
    const c = e.target.closest(".cite");
    if (c) {
      const el = $(`src-${c.dataset.msg}-${c.dataset.n}`);
      if (el) {
        el.closest("details").open = true;
        el.scrollIntoView({ behavior: "smooth", block: "center" });
        el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 1600);
      }
    }
    const t = e.target.closest(".src-text");
    if (t) t.classList.toggle("open");
    const s = e.target.closest(".chip-btn");
    if (s) send(s.textContent);
  });

  /* ---------- composer ---------- */
  function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; }
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); }
  });
  sendBtn.onclick = () => send(input.value);

  /* ---------- sidebar controls ---------- */
  $("topk").oninput = (e) => ($("topkVal").textContent = e.target.value);
  $("clearBtn").onclick = async () => {
    if (sessionId) await api("/api/reset/" + sessionId, { method: "POST" }).catch(() => {});
    chat.innerHTML = ""; msgCounter = 0; toast("Conversation cleared");
    chat.innerHTML = `<div class="empty" id="empty"><div class="empty-icon">📚</div><h1>Chat with your PDFs</h1><p>Upload documents, then ask questions.</p></div>`;
  };
  $("menuBtn").onclick = () => $("sidebar").classList.toggle("open");
  chat.addEventListener("click", () => $("sidebar").classList.remove("open"));

  const applyTheme = (t) => {
    document.documentElement.dataset.theme = t; localStorage.setItem("docmind_theme", t);
    $("themeBtn").textContent = t === "dark" ? "☀️ Light mode" : "🌙 Dark mode";
  };
  $("themeBtn").onclick = () => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  applyTheme(localStorage.getItem("docmind_theme") ||
    (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));

  /* ---------- init ---------- */
  (async () => {
    try {
      const info = await api("/api/info");
      $("modelInfo").textContent = `${info.provider} · ${info.model}`;
      await loadDocs();
    } catch (e) { toast("Cannot reach server: " + e.message); setStatus("Offline", false); }
  })();
})();
