// Closes a forgotten window, so that the server can sleep. An open page keeps
// a connection that is never quiet; the paused page has none.
const rest = (window.__docuaskRest ??= { used: Date.now() });
Object.assign(rest, SETTINGS); // minutes, and the chat that is open

if (!rest.timer) {
  const used = () => { rest.used = Date.now(); };
  for (const what of ["pointerdown", "pointermove", "keydown", "wheel", "touchstart"]) {
    window.addEventListener(what, used, { passive: true, capture: true });
  }
  document.addEventListener("visibilitychange", used);
  const busy = () => {
    const ai = window.__docuaskPrivateAI; // a download, or an answer being written
    return window.__docuaskPick?.working || document.querySelector('[data-test-script-state="running"]')
      || ai && (ai.copy || ai.phase === "loading" || ai.job && !ai.job.done)
      || [...document.querySelectorAll("textarea, [role=dialog] input")].some((field) => field.value);
  };
  rest.timer = setInterval(() => {
    if (Date.now() - rest.used < rest.minutes * 60000 || busy()) return;
    const back = new URL(location.href);
    if (rest.chat) back.searchParams.set("c", rest.chat);
    try { sessionStorage.setItem("docuask-back", back.href); } catch { return; }
    location.replace(new URL("paused", document.baseURI));
  }, Math.min(15000, rest.minutes * 15000));
}
