// The private AI in the page. It is drawn again and again while the app runs,
// so everything that must last is kept in one object of the page, not here.
const STORED = "docuask-private-ai"; // remembers which models are in this browser

const ai = (window.__docuaskPrivateAI ??= {
  phase: "checking", // no | absent | stored | loading | ready
  models: [], model: null, lists: null, chip: null, why: "", progress: 0, copy: null, engine: null, worker: null, job: null, last: Promise.resolve(),
});

const address = (file) => `${document.baseURI.replace(/[^/]*$/, "")}private-ai/${file}?v=${ai.library}`;

// What every model needs. Asked before the download: Firefox on a Mac, for one, has too little.
const strong = (chip) => chip.features.has("shader-f16")
  && chip.limits.maxStorageBuffersPerShaderStage >= 10
  && chip.limits.maxComputeWorkgroupStorageSize >= 32768
  && chip.limits.maxStorageBufferBindingSize >= 2 ** 27;

const remember = (name, value) => {
  try {
    if (value === null) localStorage.removeItem(`${STORED}${name}`);
    else localStorage.setItem(`${STORED}${name}`, value);
  } catch { /* storage is off: asks again next time */ }
};
const recall = (name) => { try { return localStorage.getItem(`${STORED}${name}`); } catch { return null; } };
// Before there was a choice, the standard model was remembered without its name.
const has = (model) => (recall(`:${model.key}`) ?? (model.key === "standard" ? recall("") : null)) === model.files;

// Browsers tell the memory only roughly, and Safari and Firefox not at all.
const memory = () => navigator.deviceMemory || 0;
const possible = (model) => ai.chip.maxStorageBufferBindingSize >= model.chip * 2 ** 20;

function fits(model) { // "yes", "slow" or "no"
  if (!possible(model)) return "no";
  return memory() && memory() < model.memory ? "slow" : "yes";
}

function advised() {
  const known = memory();
  const good = ai.models.filter((m) => fits(m) === "yes" && (known || m.key !== "strong"));
  return good.at(-1) || ai.models[0];
}

function choose(model) {
  if (ai.copy || ai.phase === "loading" || ai.phase === "no" || (ai.job && !ai.job.done && ai.job.started)) return;
  if (model !== ai.model) drop();
  else if (ai.phase === "ready") return;
  Object.assign(ai, { model, phase: has(model) ? "stored" : "absent", why: "", note: "" });
  if (has(model)) remember(":chosen", model.key);
  ai.draw?.();
  begin();
}

async function check() {
  if (ai.phase !== "checking") return;
  const phone = navigator.userAgentData?.mobile || /Android|iPhone|iPad|iPod/.test(navigator.userAgent);
  let chip = null;
  try { chip = phone ? null : await navigator.gpu?.requestAdapter(); } catch { /* no chip */ }
  if (ai.phase !== "checking") return;
  if (!chip || !strong(chip)) {
    ai.phase = "no";
    ai.why = phone
      ? "Private AI needs a laptop or desktop computer. Phones don't have enough memory."
      : "This browser can't run private AI. Try a new version of Chrome, Edge or Safari, on a newer computer.";
    return;
  }
  ai.chip = chip.limits;
  let kept = false;
  try { kept = (await caches.keys()).some((name) => name.startsWith("webllm/model")); } catch { /* no storage */ }
  const stored = kept ? ai.models.filter(has) : [];
  if (!kept) for (const model of ai.models) remember(`:${model.key}`, null);
  ai.model = stored.find((m) => m.key === recall(":chosen")) || stored.at(-1) || advised();
  ai.phase = stored.length ? "stored" : "absent";
}

function settings(library) {
  const known = library.prebuiltAppConfig.model_list.find((m) => m.model_id === ai.model.id);
  return { ...library.prebuiltAppConfig, model_list: [{
    ...known, model: ai.model.files, model_lib: ai.model.program, integrity: ai.model.integrity,
  }] };
}

// "Not enough space" is often not the disk: a private window gets only a little of it.
const FULL = "The browser has no room for the model. If this is a private window, open this page in a normal one. Otherwise free some space on this computer.";

function explain(error) {
  console.warn("Private AI:", error); // the exact reason, for whoever looks into it
  const text = String(error?.message || error);
  if (/quota|space/i.test(text)) return FULL;
  if (/fetch|network|load failed|cache\.add/i.test(text)) return "The download stopped. Check your internet, then try again.";
  if (/memory|device|buffer|adapter|disposed/i.test(text)) return "This computer's graphics chip ran out of memory. Close other tabs, or choose a smaller model under Manage.";
  return `Private AI stopped: ${text.slice(0, 160)}`;
}

function drop() { // the next question starts with a fresh one
  ai.worker?.terminate();
  ai.worker = ai.engine = null;
}

// ---- One file in Downloads, so that another browser needs no download ----
// It holds the files of the model one after the other, in the order of the list.

const place = (name) => (name.endsWith(".wasm") ? ["webllm/wasm", ai.model.program]
  : [name === "mlc-chat-config.json" ? "webllm/config" : "webllm/model", ai.model.files + name]);

const weight = (list) => list.reduce((sum, [, size]) => sum + size, 0);

async function lists() { // the files of each model, with their sizes and checksums
  if (!ai.lists) {
    const answer = await fetch(address("model-files.json"));
    if (!answer.ok) throw problem("The list of files could not be read. Check your internet, then try again.");
    ai.lists = await answer.json();
  }
  return ai.lists;
}

async function copying(what, work) {
  if (ai.copy) return;
  Object.assign(ai, { copy: { what, progress: 0 }, why: "", note: "" });
  ai.draw?.();
  try {
    const list = (await lists())[ai.model.key];
    const total = weight(list);
    for (const file of list) {
      await work(...file);
      ai.copy.progress += file[1] / total;
      ai.draw?.();
    }
    return true;
  } catch (error) {
    ai.why = error.plain || (/quota|space/i.test(String(error?.name) + error?.message)
      ? FULL : `That didn't work: ${error?.message || error}`);
  } finally {
    ai.copy = null;
    ai.draw?.();
  }
}

const problem = (plain) => Object.assign(new Error(plain), { plain });

async function save() {
  ai.manage = false;
  const parts = [];
  const done = await copying("Saving the file", async (name, size) => {
    const [cache, url] = place(name);
    const stored = await (await caches.open(cache)).match(url, { ignoreVary: true });
    const part = await stored?.blob();
    if (part?.size !== size) throw problem("The model in this browser isn't complete. Remove it, then download it again.");
    parts.push(part);
  });
  if (!done) return;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob(parts, { type: "application/octet-stream" }));
  link.download = ai.model.file;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 600_000); // the browser is still writing it
  ai.note = `Look for "${ai.model.file}" in your Downloads folder. In another browser, click "I already have it" and choose that file. If it isn't there, click Manage to save it again.`;
  ai.draw?.();
}

async function bring(file) {
  if (ai.copy) return;
  try { // the size says which model it is
    const all = await lists();
    const model = ai.models.find((m) => weight(all[m.key]) === file.size);
    if (!model) throw problem(`This isn't the right file, or it isn't complete. Its name starts with "DocuAsk private AI", and it is usually in your Downloads folder.`);
    if (!possible(model)) throw problem(`This computer can't run the ${model.name} model. Choose a smaller one.`);
    if (model !== ai.model) { drop(); ai.model = model; }
  } catch (error) {
    ai.why = error.plain || "The file could not be read.";
    return void ai.draw?.();
  }
  let start = 0;
  const done = await copying("Copying and checking the file", async (name, size, sha256) => {
    const bytes = await file.slice(start, start + size).arrayBuffer();
    start += size;
    const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))]
      .map((byte) => byte.toString(16).padStart(2, "0")).join("");
    if (hash !== sha256) throw problem("This file is damaged or has been changed, so it isn't used. Download private AI instead.");
    const [cache, url] = place(name);
    const type = name.endsWith(".json") ? "application/json" : name.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
    await (await caches.open(cache)).put(url, new Response(bytes, { headers: { "Content-Type": type } }));
  });
  if (!done) return;
  installed();
  ai.phase = "stored";
  keep();
  ai.draw?.();
  begin();
}

function installed() {
  remember(`:${ai.model.key}`, ai.model.files);
  remember(":chosen", ai.model.key);
}

function keep() { // ask the browser not to delete the model when the disk gets full
  navigator.storage?.persist?.().catch(() => {});
}

async function load() {
  if ((ai.phase !== "absent" && ai.phase !== "stored") || ai.copy || !possible(ai.model)) return;
  const before = ai.phase;
  Object.assign(ai, { phase: "loading", first: before === "absent", progress: 0, why: "", note: "" });
  if (ai.first) keep();
  ai.draw?.();
  try {
    const library = await import(address("web-llm.js"));
    ai.worker = new Worker(address("worker.js"), { type: "module" });
    const broken = new Promise((_ok, fail) => {
      ai.worker.onerror = () => fail(new Error("its program could not start"));
    });
    ai.engine = await Promise.race([broken, library.CreateWebWorkerMLCEngine(ai.worker, ai.model.id, {
      appConfig: settings(library),
      initProgressCallback: (now) => { ai.progress = now.progress; ai.draw?.(); },
    })]);
    installed();
    ai.phase = "ready";
  } catch (error) {
    drop();
    ai.phase = before;
    ai.why = explain(error);
    if (ai.job) finish(ai.job, ai.why);
  }
  ai.draw?.();
  begin();
  if (ai.phase === "ready" && ai.first) { // once, for the other browsers
    ai.first = false;
    save();
  }
}

async function forget() {
  drop();
  const library = await import(address("web-llm.js"));
  await library.deleteModelAllInfoInCache(ai.model.id, settings(library));
  remember(`:${ai.model.key}`, null);
  if (ai.model.key === "standard") remember("", null);
  const other = ai.models.find(has);
  Object.assign(ai, { phase: other ? "stored" : "absent", why: "", note: "", manage: false, model: other || ai.model });
  ai.draw?.();
}

function finish(job, error = "") {
  if (job.done) return;
  job.done = { id: job.id, text: error ? "" : job.text, error };
  if (ai.job === job) ai.send?.(job.done);
}

function begin() {
  const job = ai.job;
  if (!job || job.started || job.done) return;
  if (ai.phase === "stored") return void load();
  if (ai.phase !== "ready") return;
  job.started = true;
  ai.last = ai.last.then(() => write(job)); // one answer at a time
}

async function write(job) {
  if (job.done || ai.job !== job) return;
  try {
    await ai.engine.resetChat();
    const parts = await ai.engine.chat.completions.create({
      messages: job.messages, stream: true, temperature: 0, max_tokens: 600,
      ...(job.long ? { frequency_penalty: 0.4 } : {}), // or it says things twice
      extra_body: { enable_thinking: false },
    });
    for await (const part of parts) {
      job.text += part.choices[0]?.delta?.content || "";
      if (ai.job === job) ai.draw?.();
      const end = job.text.slice(-1500); // stuck: the same line three times, or the same word six times
      if (/(^|\n)(.{6,})\n(\s*\2\n){2}/.test(end) || /(\S{2,})(\s+\1){5}/.test(end)) ai.engine.interruptGenerate();
    }
    finish(job);
  } catch (error) {
    drop();
    ai.phase = "stored";
    // The browser takes the graphics chip away when the computer sleeps or runs
    // short of memory. The model is then loaded again and starts over, once.
    if (!job.done && ai.job === job && !job.again && !/context|prompt tokens/i.test(String(error?.message))) {
      console.warn("Private AI starts again:", error);
      Object.assign(job, { again: true, started: false, text: "" });
      ai.draw?.();
      setTimeout(begin, 2000); // the browser needs a moment to get the chip back
      return;
    }
    finish(job, explain(error));
  }
  ai.draw?.();
}

function stop(job) {
  if (job.started && !job.done) ai.engine?.interruptGenerate();
  finish(job, "You stopped this answer.");
}

function take(job) {
  if (!job || job.id !== ai.job?.id) {
    const old = ai.job;
    ai.job = job ? { ...job, text: "", started: false, done: null } : null;
    if (job) Object.assign(ai, { note: "", manage: false });
    if (old?.started && !old.done) { old.done = {}; ai.engine?.interruptGenerate(); }
  } else if (ai.job.done) {
    ai.send(ai.job.done); // the app didn't get it the first time
  }
}

const shown = (text) => text.replace(/^\s*<think>[\s\S]*?(<\/think>\s*|$)/, "");

// Shows the text with its headings, lists and bold words while it is written.
// Only makes elements and text, so nothing in an answer can run as code.
function format(text, box) {
  box.replaceChildren();
  let list = null;
  const words = (line, parent) => line.split("**").forEach((part, i) => {
    if (part) parent.append(i % 2 ? Object.assign(document.createElement("strong"), { textContent: part }) : part);
  });
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:([-*•])|(\d+)[.)])\s+(.*)/);
    const heading = line.match(/^#{1,4}\s+(.*)/);
    if (!line.trim()) continue;
    if (item) {
      const kind = item[1] ? "ul" : "ol";
      if (list?.localName !== kind) list = element(kind, box);
      words(item[3], element("li", list));
      continue;
    }
    list = null;
    words(heading ? heading[1] : line, element(heading ? "h3" : "p", box));
  }
}

function element(tag, parent, name = "", text = "") {
  const made = document.createElement(tag);
  made.className = name;
  made.textContent = text;
  parent.append(made);
  return made;
}

export default function ({ parentElement, data, setTriggerValue }) {
  if (!ai.models.length) ai.models = data.models;
  ai.library = data.library;
  ai.send = (answer) => setTriggerValue("answer", answer);
  const box = parentElement.querySelector(".box");
  if (!box.firstChild) {
    const line = element("div", box, "line"); // first, so that Stop doesn't move as text comes
    const cards = element("div", box, "cards");
    cards.setAttribute("role", "radiogroup");
    cards.setAttribute("aria-label", "Model");
    for (const model of ai.models) {
      const card = element("button", cards, "card");
      card.setAttribute("role", "radio");
      element("span", card, "tag");
      element("strong", card, "", model.name);
      element("span", card, "size", `${model.gb} download`);
      element("span", card, "", model.quality);
      element("span", card, "computer", model.computer);
      card.onclick = () => choose(model);
      card.model = model;
    }
    const answer = element("div", box, "answer");
    const state = element("p", line);
    state.setAttribute("role", "status");
    const main = element("button", line);
    const file = element("button", line, "quiet");
    const other = element("button", line, "quiet");
    const manage = element("button", line, "quiet");
    manage.onclick = () => { ai.manage = !ai.manage; ai.draw?.(); };
    const input = element("input", line);
    Object.assign(input, { type: "file", hidden: true });
    input.setAttribute("aria-label", "File with private AI");
    input.onchange = () => {
      const [chosen] = input.files;
      if (chosen) bring(chosen).finally(() => { input.value = ""; });
    };
    const bar = element("progress", line);
    bar.max = 1;
    bar.setAttribute("aria-label", "Getting private AI ready");
    main.onclick = () => load();
    file.onclick = () => (ai.phase === "absent" ? input.click() : save());
    other.onclick = () => {
      if (ai.job && !ai.job.done) return stop(ai.job);
      if (ai.sure) { ai.sure = false; return void forget(); }
      ai.sure = true; // a second click within 5 seconds removes it
      setTimeout(() => { ai.sure = false; ai.draw?.(); }, 5000);
      ai.draw?.();
    };
    box.parts = { answer, cards, state, main, file, other, manage, bar };
  }
  const { answer, cards, state, main, file, other, manage, bar } = box.parts;

  const draw = () => {
    const open = ai.job && !ai.job.done;
    const text = ai.job ? shown(ai.job.text) : "";
    if (answer.source !== text) format(answer.source = text, answer);
    answer.hidden = !text;
    const here = ai.phase === "stored" || ai.phase === "ready";
    cards.hidden = !ai.chip || Boolean(ai.copy) || !(ai.phase === "absent" || (here && !open && ai.manage));
    box.classList.toggle("choosing", !cards.hidden); // the cards come first, then the button
    if (!cards.hidden) for (const card of cards.children) {
      const how = fits(card.model);
      card.setAttribute("aria-checked", String(card.model === ai.model));
      card.disabled = how === "no";
      card.firstChild.textContent = has(card.model) ? "In this browser"
        : how === "no" ? "Not possible on this computer"
        : card.model === advised() ? "Recommended for this computer"
        : how === "slow" ? "May be slow on this computer" : "";
      card.firstChild.className = `tag ${how === "yes" || has(card.model) ? "good" : ""}`;
    }
    const say = ai.copy ? `${ai.copy.what} … ${Math.round(ai.copy.progress * 100)}%. Keep this page open.` : {
      checking: "Checking this browser …",
      no: ai.why,
      absent: ai.why || `${open ? "To get your answer, choose" : "Choose"} a model and download it once, from Hugging Face. A copy goes to your Downloads folder, so your other browsers don't have to download it.`,
      stored: ai.why || ai.note || `Private AI (${ai.model?.name}) is on this computer. It starts with your next question.`,
      loading: `${ai.first ? "Downloading" : "Starting"} private AI … ${Math.round(ai.progress * 100)}%${ai.first ? ". Keep this page open." : ""}`,
      ready: open ? (text ? "Writing on this computer …" : "Reading the passages on this computer …")
        : ai.why || ai.note || `Private AI (${ai.model?.name}) is ready on this computer.`,
    }[ai.phase];
    if (state.textContent !== say) state.textContent = say;
    state.className = ai.why && !ai.copy && ai.phase !== "loading" ? "wrong" : "";
    main.hidden = ai.phase !== "absent" || Boolean(ai.copy);
    main.textContent = `Download ${ai.model?.name} (${ai.model?.gb})`;
    file.hidden = Boolean(ai.copy) || !(ai.phase === "absent" || (here && !open && ai.manage));
    file.textContent = ai.phase === "absent" ? "I already have it" : "Save to Downloads";
    file.title = ai.phase === "absent" ? "Choose the file that starts with DocuAsk private AI" : "For your other browsers";
    other.hidden = !open && (!here || !ai.manage || Boolean(ai.copy));
    manage.hidden = !here || Boolean(open) || Boolean(ai.copy);
    manage.textContent = ai.manage ? "Close" : "Manage";
    other.textContent = open ? "Stop" : ai.sure ? "Click again to remove" : "Remove";
    bar.hidden = ai.phase !== "loading" && !ai.copy;
    bar.value = ai.copy ? ai.copy.progress : ai.progress;
  };
  ai.draw = draw;
  take(data.job);
  draw();
  check().then(() => {
    if (ai.phase === "no" && ai.job) finish(ai.job, ai.why);
    begin();
    ai.draw?.();
  });
  return () => { if (ai.draw === draw) ai.draw = null; };
}
