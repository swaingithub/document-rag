// Adds documents. The browser reads PDFs itself and sends only their text.
// PDFs it would read wrongly (Hindi, Odia ...) and other files go to the server.
const page = (window.__docuaskPick ??= { working: false });
const address = (path) => `${document.baseURI.replace(/[^/]*$/, "")}${path}`;

async function reader(version) {
  page.pdfjs ??= import(address(`pdf/pdf.mjs?v=${version}`)).then((pdfjs) => {
    pdfjs.GlobalWorkerOptions.workerSrc = address(`pdf/pdf.worker.mjs?v=${version}`);
    return pdfjs;
  });
  try { return await page.pdfjs; } catch (error) { page.pdfjs = null; throw error; }
}

const LETTER = /\p{L}/gu;
const EASY = /[\p{Script=Latin}\p{Script=Greek}\p{Script=Common}]/u; // as pdf.py decides it
const BROKEN = /[\x00-\x08\x0e-\x1f\ufffd]/g;

function unsure(text) { // whether the server reads this page better
  const letters = text.match(LETTER) || [];
  const other = letters.filter((letter) => !EASY.test(letter)).length;
  return other > 0.05 * Math.max(1, letters.length)
    || (text.match(BROKEN) || []).length > 0.05 * Math.max(1, text.length);
}

async function oldFont(sheet, content, pattern) { // draws Hindi, but the text is unrelated letters
  await sheet.getOperatorList();
  return Object.keys(content.styles).some((id) => {
    try { return pattern.test(sheet.commonObjs.get(id)?.name || ""); } catch { return false; }
  });
}

class Server extends Error {} // let the server read this one

async function readPdf(file, data, tell) {
  const pdfjs = await reader(data.version);
  const task = pdfjs.getDocument({
    data: new Uint8Array(await file.arrayBuffer()), verbosity: 0, useWasm: false, stopAtErrors: false,
  });
  try {
    const book = await task.promise;
    const pattern = new RegExp(data.oldFonts, "i");
    const pages = [];
    let doubts = 0;
    for (let number = 1; number <= book.numPages; number++) {
      const sheet = await book.getPage(number);
      const content = await sheet.getTextContent();
      const text = content.items.map((item) => (item.str || "") + (item.hasEOL ? "\n" : "")).join("");
      if (number <= 3 && await oldFont(sheet, content, pattern)) throw new Server();
      doubts += unsure(text);
      if (number === 12 && doubts > 6) throw new Server(); // no need to read on
      pages.push(text);
      sheet.cleanup();
      tell(number / book.numPages, `page ${number.toLocaleString()} of ${book.numPages.toLocaleString()}`);
    }
    if (!pages.some((text) => text.trim().length >= 20)) throw new Server(); // pictures, it seems
    return { pages, doubts };
  } finally { task.destroy(); }
}

async function send(file, kind, body, code) {
  const reply = await fetch(address(`here/file/${code}`), {
    method: "POST", body,
    headers: { "X-DocuAsk": "1", "X-Name": encodeURIComponent(file.name), "X-Kind": kind },
  });
  if (!reply.ok) throw new Error("The connection was lost. Refresh the page and try again.");
  const answer = await reply.json();
  if (answer.error) throw new Error(answer.error);
  return answer.ticket;
}

async function add(file, data, tell) {
  let text = null;
  if (/\.pdf$/i.test(file.name)) {
    try {
      text = await readPdf(file, data, tell);
    } catch (error) {
      if (error?.name === "PasswordException") throw new Error("is locked with a password");
      // Anything else: the server tries.
    }
  }
  tell(null, "saving");
  if (text && !text.doubts) return send(file, "text", JSON.stringify(text.pages), data.code);
  try {
    return await send(file, "file", file, data.code);
  } catch (error) { // too large for the server: most of the text may still be right
    if (text && text.doubts < 0.1 * text.pages.length) {
      return send(file, "text", JSON.stringify(text.pages), data.code);
    }
    throw error;
  }
}

const right = (file, data) => data.types.some((type) => file.name.toLowerCase().endsWith(`.${type}`));

async function start(files) {
  if (page.working || !files.length) return;
  page.working = true;
  const data = page.data;
  const results = [];
  for (const [i, file] of files.entries()) {
    const which = files.length > 1 ? `${i + 1} of ${files.length}: ` : "";
    const tell = (share, words) => {
      Object.assign(page, { share, words: `${which}${file.name}, ${words}` });
      page.draw?.();
    };
    tell(null, "opening");
    try {
      if (!right(file, data)) throw new Error("this kind of file can't be read");
      results.push({ name: file.name, ticket: await add(file, data, tell) });
    } catch (error) { results.push({ name: file.name, error: String(error?.message || error).slice(0, 300) }); }
  }
  Object.assign(page, { working: false, words: "" });
  page.draw?.();
  page.send?.({ files: results, at: Date.now() });
}

export default function ({ parentElement, data, setTriggerValue }) {
  page.data = data;
  page.send = (news) => setTriggerValue("picked", news);
  const box = parentElement.querySelector(".pick");
  const [button, input, bar] = ["button", "input", "progress"].map((name) => box.querySelector(name));
  const now = box.querySelector(".now");
  input.accept = data.types.map((type) => `.${type}`).join(",");
  button.onclick = () => input.click();
  input.onchange = () => { const files = [...input.files]; input.value = ""; start(files); };
  box.ondragover = (event) => { event.preventDefault(); box.classList.add("over"); };
  box.ondragleave = () => box.classList.remove("over");
  box.ondrop = (event) => {
    event.preventDefault();
    box.classList.remove("over");
    start([...event.dataTransfer.files]);
  };
  page.draw = () => {
    button.disabled = page.working;
    button.textContent = page.working ? "Adding ..." : "Choose files";
    now.hidden = bar.hidden = !page.working;
    now.textContent = page.words || "";
    if (page.share == null) bar.removeAttribute("value"); else bar.value = page.share;
  };
  page.draw();
}
