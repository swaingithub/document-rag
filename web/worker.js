// The private AI works here, so the page itself never freezes.
const version = new URL(self.location).searchParams.get("v");
const ready = import(`./web-llm.js?v=${version}`).then(
  ({ WebWorkerMLCEngineHandler }) => new WebWorkerMLCEngineHandler());
self.onmessage = (message) => ready.then((handler) => handler.onmessage(message));
