// Live risk from the JSON API as the form is filled in; the form still works without JavaScript.
const form = document.getElementById("assess-form");
const panel = document.getElementById("risk-live");
const empty = panel.querySelector(".risk-live__empty");
const result = panel.querySelector(".risk-live__result");
const count = document.getElementById("risk-live-count");
const names = new Set([...form.querySelectorAll("input[name]")].map((input) => input.name));

let timer;
let controller;

function showEmpty(message) {
  result.hidden = true;
  empty.hidden = false;
  panel.className = "risk-live";
  count.textContent = message;
  count.hidden = !message;
}

function showResult(r) {
  const cut = Math.round(r.threshold * 100);
  document.getElementById("risk-live-value").textContent = `${Math.round(r.percent)}%`;
  document.getElementById("risk-live-band").textContent = `${r.risk} risk`;
  document.getElementById("risk-live-marker").style.left = `${r.percent}%`;
  document.getElementById("risk-live-flag").textContent = r.flagged ? "Flagged:" : "Not flagged:";
  document.getElementById("risk-live-cut").textContent = `${r.flagged ? "at or above" : "below"} the ${cut}% cut-off.`;
  panel.className = `risk-live risk-${r.risk}`;
  empty.hidden = true;
  result.hidden = false;
}

async function update() {
  // Radios always have a value; a number input matches :valid once it holds a number within its range.
  const filled = new Set([...form.querySelectorAll("input:valid")].map((input) => input.name)).size;
  if (filled < names.size) {
    showEmpty(filled ? `${filled} of ${names.size} values entered` : "");
    return;
  }
  controller?.abort();
  controller = new AbortController();
  try {
    const response = await fetch(form.dataset.api, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(form))),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(response.statusText);
    showResult(await response.json());
  } catch (error) {
    if (error.name !== "AbortError") showEmpty("The estimate is not available right now.");
  }
}

form.addEventListener("input", () => {
  clearTimeout(timer);
  timer = setTimeout(update, 250);
});
update();
