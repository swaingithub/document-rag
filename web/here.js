// Keeps the workspace of someone without an account in this browser.
// It is one sealed file for each workspace: only the server can open it.
const page = (window.__docuaskHere ??= { saved: {}, gone: {}, busy: false, asked: "" });
const address = (path) => `${document.baseURI.replace(/[^/]*$/, "")}${path}`;
const HEADERS = { "X-DocuAsk": "1" };

const database = () => new Promise((resolve, reject) => {
  const opening = indexedDB.open("docuask", 1);
  opening.onupgradeneeded = () => opening.result.createObjectStore("workspaces", { keyPath: "id" });
  opening.onsuccess = () => resolve(opening.result);
  opening.onerror = () => reject(opening.error);
});

async function stored(mode, action) {
  const db = await database();
  try {
    return await new Promise((resolve, reject) => {
      const change = db.transaction("workspaces", mode);
      const asked = action(change.objectStore("workspaces"));
      change.oncomplete = () => resolve(asked.result);
      change.onerror = change.onabort = () => reject(change.error);
    });
  } finally { db.close(); }
}

const cookie = (yes) => {
  document.cookie = `docuask_here=1; path=/; max-age=${yes ? 365 * 86400 : 0}; SameSite=Lax`;
};

async function save({ id, code, version }) {
  if (page.busy || page.gone[id] || page.saved[id] === version) return null;
  if (page.large && Date.now() - page.large < 30000) return null; // not again and again
  page.busy = true;
  try {
    const reply = await fetch(address(`here/${code}`), { headers: HEADERS, cache: "no-store" });
    if (!reply.ok) return null; // closed meanwhile: the page finds out by itself
    const copy = await reply.arrayBuffer();
    page.large = copy.byteLength > 5e6 ? Date.now() : 0;
    if (page.gone[id]) return null; // deleted while this was on its way
    await stored("readwrite", (all) => all.put({ id, copy, at: Date.now() }));
    if (!Object.keys(page.saved).length) {
      cookie(true);
      // Asks the browser not to clear it by itself. Firefox would show a question.
      if (!/firefox/i.test(navigator.userAgent)) navigator.storage?.persist?.().catch(() => {});
    }
    page.saved[id] = reply.headers.get("X-Version");
    return page.failed ? ((page.failed = false), { kind: "saved" }) : null;
  } catch (error) {
    if (page.failed || error instanceof TypeError) return null; // no connection: tries again
    page.failed = true;
    return { kind: "unsaved" };
  } finally { page.busy = false; }
}

async function open() {
  const all = await stored("readonly", (kept) => kept.getAll());
  const latest = all.sort((a, b) => b.at - a.at)[0];
  if (!latest) { cookie(false); return { kind: "none" }; }
  const reply = await fetch(address("here"), { method: "POST", headers: HEADERS, body: latest.copy });
  const answer = await reply.json();
  if (answer.ticket) return { kind: "open", ticket: answer.ticket };
  if (answer.moved) await forget(latest.id); // it is in an account now
  return { kind: "failed", id: latest.id, text: answer.error || "" };
}

async function forget(id) {
  page.gone[id] = true;
  await stored("readwrite", (all) => all.delete(id));
  delete page.saved[id];
  const left = await stored("readonly", (all) => all.count());
  cookie(left > 0);
  return { kind: "gone", left };
}

async function look() {
  const count = await stored("readonly", (all) => all.count());
  if (count) cookie(true);
  return count ? { kind: "found" } : null;
}

export default function ({ data, setTriggerValue }) {
  const tell = (news) => { if (news) setTriggerValue("news", { ...news, at: Date.now() }); };
  if (data.task === "save") { page.asked = ""; save(data).then(tell); return; }
  // Drawn many times, done once.
  const asked = `${data.task} ${data.id} ${data.version}`;
  if (page.asked === asked) return;
  page.asked = asked;
  const work = { open, look, forget: () => forget(data.id) }[data.task];
  work().then(tell).catch(() => {
    if (data.task === "open") tell({ kind: "failed", id: "", text: "" });
  });
}
