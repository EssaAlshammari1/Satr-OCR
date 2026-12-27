const $ = (s, el = document) => el.querySelector(s);
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const percent = (n) => (n * 100).toFixed(1) + "%";

async function api(url, options) {
  let r;
  try { r = await fetch(url, options); } catch { throw new Error("The website program is not running. Start it again with start_website.bat."); }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || "Something went wrong. Check the start_website window for details.");
  return body;
}
let toastTimer;
function toast(text) {
  const t = $("#toast"); t.textContent = text; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 4500);
}

/* ---------- pages ---------- */
function show(view) {
  for (const b of document.querySelectorAll("nav button")) b.dataset.view === view ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current");
  $("#read").hidden = view !== "read"; $("#teach").hidden = view !== "teach";
}
for (const b of document.querySelectorAll("nav button")) b.onclick = () => show(b.dataset.view);

function dropzone(zone, onFiles) {
  const input = $("input", zone);
  input.onchange = () => { const files = [...input.files]; input.value = ""; if (files.length) onFiles(files); };
  zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("over"); };
  zone.ondragleave = () => zone.classList.remove("over");
  zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("over"); if (e.dataTransfer.files.length) onFiles([...e.dataTransfer.files]); };
}
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => e.preventDefault());

/* ---------- read pictures and PDFs ---------- */
let doc = null;      // {id, pages, name, at, read: {page: result}}
let stopReading = false;
const doubt = 0.8;   // below this, a letter is marked as doubtful

async function openFiles(files) {
  $("#drop").classList.add("busy"); $("#drop strong").textContent = "Opening…";
  try {
    const form = new FormData(); for (const f of files) form.append("files", f, f.name || "picture.png");
    const d = await api("/api/documents", { method: "POST", body: form });
    doc = { ...d, at: 0, read: {} };
    $("#drop strong").textContent = "Reading…";
    await showPage(0);
    $("#drop").hidden = $("#samples").hidden = $("#blank").hidden = true;
    $("#photo").hidden = $("#result").hidden = false;
  } catch (e) { toast(e.message); }
  $("#drop").classList.remove("busy"); $("#drop strong").textContent = "Drop a picture or PDF here";
}

async function readPage(d, n) {
  return d.read[n] ??= await api(`/api/documents/${d.id}/pages/${n}`, { method: "POST" });
}

async function showPage(n) {
  const d = doc; d.at = n;
  $("#pager").hidden = d.pages < 2; $("#pages").textContent = d.pages; $("#page").value = n + 1;
  $("#before").disabled = n === 0; $("#after").disabled = n === d.pages - 1;
  $(".stage").classList.add("waiting"); $("#lines").classList.add("waiting");
  try {
    const r = await readPage(d, n);
    if (doc === d && d.at === n) showResult(r);
  } finally {
    if (doc === d && d.at === n) { $(".stage").classList.remove("waiting"); $("#lines").classList.remove("waiting"); }
  }
}
const turn = (n) => showPage(Math.min(doc.pages - 1, Math.max(0, n))).catch((e) => toast(e.message));
$("#before").onclick = () => turn(doc.at - 1);
$("#after").onclick = () => turn(doc.at + 1);
$("#page").onchange = (e) => turn((parseInt(e.target.value, 10) || 1) - 1);

/* Everything the reader found is a block: a line of text, a table, a chart or a picture. */
const cellsOf = (b) => b.kind === "table" ? b.cells : b.kind === "chart" ? b.cells ??= [b.columns, ...b.rows].flatMap((row, r) => row.map((v, c) => ({ row: r, column: c, rows: 1, columns: 1, text: String(v) }))) : [];
const now = (x) => x.fixed ?? x.text;

function showResult(r) {
  $("#photo img").src = r.picture;
  const svg = $("#photo svg"); svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${r.width} ${r.height}`);
  const written = r.blocks.flatMap((b) => b.kind === "line" ? [b] : cellsOf(b)), empty = !written.length;
  $("#copy").textContent = doc.pages > 1 ? "Copy this page" : "Copy text"; $("#save").textContent = doc.pages > 1 ? "Save all pages" : "Save as file";
  $("#copy").hidden = empty; $("#save").hidden = doc.pages < 2 && empty;
  const doubtful = written.some((l) => l.sure?.some((s) => s < doubt));
  $("#hint").textContent = empty ? "No text found on this page. If there should be some, try a sharper picture."
    : (doubtful ? "Words underlined in red are doubtful. " : "") + "Click any text to fix it, then save it to teach the model.";
  $("#lines").replaceChildren(...r.blocks.map((b) => {
    const mark = outline(svg, b.box);
    return b.kind === "line" ? lineItem(b, mark) : b.kind === "picture" ? hover(make("li", { className: "block" }, make("img", { src: b.picture, alt: "Picture on this page" })), mark) : tableItem(b, mark, svg);
  }));
}

function outline(svg, box, kind = "") {
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  ["x", "y", "width", "height"].forEach((k, i) => rect.setAttribute(k, box[i]));
  if (kind) rect.setAttribute("class", kind);
  svg.append(rect); return rect;
}
function hover(el, rect) {
  el.onmouseenter = el.onfocusin = () => rect.classList.add("on");
  el.onmouseleave = el.onfocusout = () => rect.classList.remove("on");
  return el;
}

/* Text that can be corrected. Whole words are marked, because splitting a word into pieces would break its joined letters. */
function fill(el, x) {
  if (x.fixed != null || !x.sure) { el.textContent = now(x); return; }
  let at = 0;
  for (const word of x.text.split(/( )/)) {
    const unsure = word.trim() && x.sure.slice(at, at + word.length).some((s) => s < doubt);
    el.append(unsure ? make("u", {}, word) : word); at += word.length;
  }
}
const editable = (el, label) => {
  el.contentEditable = "true"; el.spellcheck = false; el.setAttribute("aria-label", label);
  el.onpaste = (e) => { e.preventDefault(); document.execCommand("insertText", false, e.clipboardData.getData("text/plain").replace(/\s+/g, " ")); };
};
const teachWith = async (x) => {
  await api("/api/examples", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ picture: x.picture, text: now(x) }) });
  x.saved = true; refresh();
};

function lineItem(line, mark) {
  const words = make("div", { className: "words", dir: line.rtl ? "rtl" : "ltr", lang: line.rtl ? "ar" : "en" });
  words.setAttribute("role", "textbox"); editable(words, "Text of this line"); fill(words, line);
  const keep = make("button", { className: "keep quiet", textContent: line.saved ? "Saved to your examples" : line.fixed != null ? "Save correction" : "Save as example" });
  const li = make("li", { className: "line " + (line.rtl ? "" : "ltr ") + (line.saved ? "done" : line.fixed != null ? "changed" : "") }, make("img", { src: line.picture, alt: "" }), words, keep);
  words.oninput = () => { line.fixed = words.textContent; line.saved = false; li.classList.remove("done"); li.classList.add("changed"); keep.textContent = "Save correction"; };
  words.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); keep.click(); } };
  keep.onclick = async () => {
    try { await teachWith(line); li.classList.remove("changed"); li.classList.add("done"); keep.textContent = "Saved to your examples"; } catch (e) { toast(e.message); }
  };
  return hover(li, mark);
}

function tableItem(b, mark, svg) {
  const chart = b.kind === "chart", cells = cellsOf(b), table = make("table", { dir: b.rtl ? "rtl" : "ltr" });
  const keep = make("button", { textContent: "Save correction", hidden: true }); let last = null;
  const offer = (c) => { last = c; keep.hidden = !(c.fixed != null && c.single && !c.saved); };
  for (const c of cells) {
    while (table.rows.length <= c.row) table.insertRow();
    const td = make(chart && c.row === 0 ? "th" : "td", { rowSpan: c.rows, colSpan: c.columns, dir: "auto" });
    editable(td, `Row ${c.row + 1}, column ${c.column + 1}`); fill(td, c);
    td.oninput = () => { c.fixed = td.textContent; c.saved = false; offer(c); };
    td.onfocus = () => offer(c);
    td.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); if (!keep.hidden) keep.click(); else td.blur(); } };
    if (c.box) hover(td, outline(svg, c.box, "cell"));
    table.rows[c.row].append(td);
  }
  keep.onclick = async () => { try { await teachWith(last); keep.hidden = true; toast("Saved to your examples"); } catch (e) { toast(e.message); } };
  const copy = make("button", { textContent: "Copy table" }), excel = make("button", { textContent: "Save for Excel" });
  copy.onclick = async () => {
    try {
      const html = table.cloneNode(true); for (const c of html.querySelectorAll("*")) for (const a of ["contenteditable", "spellcheck", "aria-label"]) c.removeAttribute(a);
      await navigator.clipboard.write([new ClipboardItem({ "text/plain": new Blob([tableText(b)], { type: "text/plain" }), "text/html": new Blob([html.outerHTML], { type: "text/html" }) })]);
      toast("Table copied. You can paste it into Excel or Word.");
    } catch { toast("The browser did not allow copying. Use Save for Excel."); }
  };
  excel.onclick = async () => {
    try {
      const r = await fetch("/api/sheet", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tables: [{ rtl: b.rtl, cells: cells.map((c) => ({ row: c.row, column: c.column, rows: c.rows, columns: c.columns, text: now(c) })) }] }) });
      if (!r.ok) throw new Error((await r.json()).error); download(await r.blob(), doc.name.replace(/\.[^.]+$/, "") + (chart ? " chart" : " table") + ".xlsx");
    } catch (e) { toast(e.message); }
  };
  const li = make("li", { className: "block" });
  if (chart) {
    li.append(make("img", { src: b.picture, alt: b.title || "Chart" }));
    if (b.title) li.append(make("p", { className: "title", dir: "auto", textContent: b.title }));
    li.append(make("small", { textContent: b.exact ? "These values are printed in the chart." : "These values were measured from the picture, so they are close but not exact." }));
  }
  li.append(make("div", { className: "wide", dir: table.dir }, table), make("div", { className: "tools" }, make("div", {}, copy, excel, keep)));
  return hover(li, mark);
}

function tableText(b) {
  const rows = [];
  for (const c of cellsOf(b)) (rows[c.row] ??= [])[c.column] = now(c).replace(/\s+/g, " ");
  return Array.from(rows, (r) => Array.from(r ?? [], (v) => v ?? "").join("\t")).join("\n");
}
const pageText = (r) => r.blocks.filter((b) => b.kind !== "picture").map((b) => b.kind === "line" ? now(b) : "\n" + (b.title ? b.title + "\n" : "") + tableText(b) + "\n").join("\n").trim();
function download(blob, name) {
  const url = URL.createObjectURL(blob); make("a", { href: url, download: name }).click(); setTimeout(() => URL.revokeObjectURL(url), 5000);
}
$("#copy").onclick = async () => { await navigator.clipboard.writeText(pageText(doc.read[doc.at])); toast("Text copied"); };
$("#halt").onclick = () => { stopReading = true; };
$("#save").onclick = async () => {
  const d = doc, bar = $("#reading"), parts = [];
  stopReading = false; $("#save").disabled = true;
  try {
    for (let n = 0; n < d.pages && !stopReading && doc === d; n++) {
      bar.hidden = d.pages < 2; $("progress", bar).value = n / d.pages; $("span", bar).textContent = `Reading page ${n + 1} of ${d.pages}`;
      parts.push((d.pages > 1 ? `Page ${n + 1}\n\n` : "") + pageText(await readPage(d, n)));
    }
    if (doc === d && parts.length) {
      download(new Blob(["\ufeff" + parts.join("\n\n\n")], { type: "text/plain" }), d.name.replace(/\.[^.]+$/, "") + ".txt");
      toast(parts.length < d.pages ? `Saved the first ${parts.length} of ${d.pages} pages` : "Text saved to your downloads");
    }
  } catch (e) { toast(e.message); }
  bar.hidden = true; $("#save").disabled = false;
};
$("#another").onclick = () => { doc = null; $("#photo").hidden = $("#result").hidden = true; $("#drop").hidden = $("#samples").hidden = $("#blank").hidden = false; };
dropzone($("#drop"), openFiles);
addEventListener("paste", (e) => {
  const file = [...e.clipboardData.files].find((f) => f.type.startsWith("image/"));
  if (!file) return;
  if ($("#teach").hidden) openFiles([file]); else queue([file]);
});
for (const [name, alt] of [["news", "A short Arabic news paragraph"], ["sign", "An Arabic shop sign"], ["letter", "A short English letter"], ["guide", "A two-page PDF in Arabic and English"]]) {
  const file = name === "guide" ? "guide.pdf" : name + ".png";
  const b = make("button", {}, make("img", { src: `/static/samples/${name}.png`, alt }));
  b.onclick = async () => openFiles([new File([await (await fetch("/static/samples/" + file)).blob()], file)]);
  $("#samples div").append(b);
}

/* ---------- teach ---------- */
async function bring(body, headers) {
  $("#dropmany").classList.add("busy"); $("#bring button").disabled = true;
  try { await api("/api/datasets", { method: "POST", body, headers }); $("#source").value = ""; } catch (e) { toast(e.message); }
  $("#dropmany").classList.remove("busy"); $("#bring button").disabled = false; refresh();
}
$("#bring").onsubmit = (e) => { e.preventDefault(); bring(JSON.stringify({ source: $("#source").value }), { "Content-Type": "application/json" }); };

/* Everything inside a dropped folder, with its path */
async function inside(entry) {
  if (entry.isFile) return [[entry.fullPath.slice(1), await new Promise((ok, no) => entry.file(ok, no))]];
  const reader = entry.createReader(), found = [];
  for (;;) {
    const some = await new Promise((ok, no) => reader.readEntries(ok, no));
    if (!some.length) return found;
    for (const e of some) found.push(...await inside(e));
  }
}
async function addFolders(folders) {
  $("#dropmany").classList.add("busy");
  try {
    for (const folder of folders) {
      const files = (await inside(folder)).filter(([, f]) => f.size), form = new FormData();
      if (!files.length) throw new Error("This folder is empty.");
      form.append("title", folder.name);
      for (const [path, f] of files) form.append("files", f, path.slice(folder.name.length + 1));
      await bring(form);
    }
  } catch (e) { toast(e.message || "This folder can't be read. Paste its location instead."); }
  $("#dropmany").classList.remove("busy");
}

const waiting = () => { const n = $("#queue").children.length; $("#check").hidden = !n; $("#all").hidden = n < 2; };
$("#all").onclick = async () => { $("#all").disabled = true; for (const li of [...$("#queue").children]) if ($("input", li).value.trim()) await li.save(); $("#all").disabled = false; };

let guesses = Promise.resolve();  // one at a time
async function queue(files) {
  for (const file of files) {
    if (/\.pdf$/i.test(file.name)) { toast("Open PDFs under Read, then save the lines you want as examples."); continue; }
    if (/\.zip$/i.test(file.name)) {
      const form = new FormData(); form.append("files", file, file.name);
      await bring(form); continue;
    }
    const url = URL.createObjectURL(file);
    const text = make("input", { dir: "auto", placeholder: "اكتب النص / Type the text", autocomplete: "off" }); text.setAttribute("aria-label", "Text in this picture");
    const form = make("form", {}, text, make("button", { type: "submit", textContent: "Save" }));
    const wrong = make("p", { className: "wrong", hidden: true });
    const li = make("li", {}, make("img", { src: url, alt: file.name }), form, wrong);
    form.onsubmit = (e) => { e.preventDefault(); li.save(); };
    li.save = async () => {
      try {
        const body = new FormData(); body.append("picture", file); body.append("text", text.value);
        await api("/api/examples", { method: "POST", body });
        const next = $("input", li.nextElementSibling || li.previousElementSibling || document.createElement("i"));
        li.remove(); URL.revokeObjectURL(url); next?.focus(); waiting(); refresh();
      } catch (err) { wrong.textContent = err.message; wrong.hidden = false; }
    };
    $("#queue").append(li); waiting();
    if ($("#queue").children.length === 1) text.focus();
    guesses = guesses.then(async () => {
      const body = new FormData(); body.append("picture", file);
      const g = await api("/api/guess", { method: "POST", body }).catch(() => null);
      if (g && !text.value) { text.value = g.text; if (document.activeElement === text) text.select(); }
    });
  }
}
dropzone($("#dropmany"), queue);
$("#dropmany").ondrop = (e) => {
  e.preventDefault(); $("#dropmany").classList.remove("over");
  const folders = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry?.()).filter((x) => x?.isDirectory);
  const names = new Set(folders.map((f) => f.name)), files = [...e.dataTransfer.files].filter((f) => !names.has(f.name));
  if (files.length) queue(files);
  if (folders.length > 1) toast("Drop one folder at a time."); else if (folders.length) addFolders(folders);
};

function outcome(t) {
  const el = $("#outcome"); el.hidden = !["done", "failed"].includes(t.state); if (el.hidden) return;
  el.replaceChildren(make("p", { textContent: t.message, className: t.state === "failed" ? "wrong" : "" }));
  if (!t.rows) return;
  const table = make("table", {}, make("thead", {}, make("tr", {}, make("th", { textContent: "Characters read wrong" }), make("th", { textContent: "Before" }), make("th", { textContent: "After" }))));
  for (const row of t.rows)
    table.append(make("tr", {}, make("th", { textContent: row.name }), make("td", { textContent: percent(row.before) }), make("td", { textContent: percent(row.after) })));
  el.append(table, make("small", { textContent: t.held_back ? "Your new data is scored on a tenth of it that was kept out of training."
    : "There were too few new examples to keep some out of training, so the score on them is flattering." }));
}

let shown = "";
async function refresh() {
  let s; try { s = await api("/api/status"); } catch { return; }
  const { pictures, sets, new: fresh, minutes } = s.data, t = s.training, running = t.state === "running";
  const total = pictures.length + sets.length, number = (n) => n.toLocaleString("en");
  $("#count").hidden = !fresh; $("#count").textContent = number(fresh);
  $("#ready").textContent = s.model && !s.teachable ? "Run train_from_scratch.bat once first. After that you can teach the model here."
    : !total ? "Add some data first. Ten or more pictures of the same kind make a real difference."
    : !fresh ? "The model has learned all of your data. Add more to teach it something new."
    : `${number(fresh)} new ${fresh === 1 ? "example" : "examples"} to learn, about ${Math.max(1, Math.round(minutes))} min. The model keeps what it knows, and the current one stays in use unless the new one is better.`;
  $("#go").disabled = running || !fresh || !s.teachable; $("#bring button").disabled = running; $("#go").hidden = running;
  $("#progress").hidden = !running; $("#stop").hidden = !t.can_stop;
  if (running) {
    $("#stage").textContent = t.stage + "."; $("#progress progress").value = t.fraction || 0;
    $("#left").textContent = t.left == null ? "" : t.left < 60 ? "Less than a minute left." : `About ${Math.round(t.left / 60)} min left.`;
    if (t.left > 5400) $("#left").textContent = `About ${(t.left / 3600).toFixed(1)} hours left.`;
  }
  outcome(t);
  const key = JSON.stringify(s.data);
  if (key !== shown) {
    shown = key;
    const removable = (li, url) => { const b = make("button", { className: "quiet", textContent: "Remove" }); b.onclick = async () => { try { await api(url, { method: "DELETE" }); } catch (e) { toast(e.message); } refresh(); }; li.append(b); return li; };
    $("#saved").replaceChildren(
      ...sets.map((d) => {
        const li = removable(make("li", { className: "set" }, make("span", { className: "zip" }, make("strong", { dir: "auto", textContent: d.title }), make("small", { textContent: `${number(d.count)} pictures, ${d.new ? (d.new === d.count ? "all new" : number(d.new) + " new") : "learned"}` }))), "/api/datasets/" + encodeURIComponent(d.slug));
        li.append(make("div", { className: "peek" }, ...d.examples.map((text, n) => make("figure", {}, make("img", { src: `/api/datasets/${encodeURIComponent(d.slug)}/${n}.png?${encodeURIComponent(d.added)}`, alt: "", loading: "lazy" }), make("figcaption", { dir: "auto", textContent: text })))));
        return li;
      }),
      ...pictures.slice(0, 200).map((p) => removable(make("li", {}, make("img", { src: "/api/examples/" + p.file, alt: "", loading: "lazy" }), make("span", { dir: "auto", textContent: p.text }), make("small", { textContent: p.new ? "new" : "learned" })), "/api/examples/" + p.file)));
    if (!total) $("#saved").append(make("li", { textContent: "Nothing saved yet. Corrections you save while reading also show up here." }));
  }
}
$("#go").onclick = async () => { try { $("#go").disabled = true; await api("/api/train", { method: "POST" }); } catch (e) { toast(e.message); } refresh(); };
$("#stop").onclick = async () => { try { await api("/api/train/stop", { method: "POST" }); toast("Stopped. The model did not change."); } catch (e) { toast(e.message); } refresh(); };
refresh(); setInterval(refresh, 2000);
