// Live risk analysis on the assessment form.
// As values are entered, the form asks the JSON API for a prediction and shows it
// in the "Risk analysis" panel. Without JavaScript the form still works as before.
(function () {
  "use strict";

  var form = document.getElementById("assess-form");
  var panel = document.getElementById("risk-live");
  if (!form || !panel || !window.fetch) return;

  var empty = panel.querySelector(".risk-live__empty");
  var result = panel.querySelector(".risk-live__result");
  var count = document.getElementById("risk-live-count");
  var value = document.getElementById("risk-live-value");
  var band = document.getElementById("risk-live-band");
  var marker = document.getElementById("risk-live-marker");
  var flag = document.getElementById("risk-live-flag");

  var names = [];
  form.querySelectorAll("input[name]").forEach(function (input) {
    if (names.indexOf(input.name) === -1) names.push(input.name);
  });

  var timer = null;
  var latest = 0;

  function collect() {
    var data = {};
    var filled = 0;
    names.forEach(function (name) {
      var inputs = form.querySelectorAll('input[name="' + name + '"]');
      var input = inputs[0];
      if (input.type === "radio") {
        var checked = form.querySelector('input[name="' + name + '"]:checked');
        if (checked) { data[name] = Number(checked.value); filled += 1; }
      } else if (input.value.trim() !== "" && input.checkValidity()) {
        data[name] = Number(input.value);
        filled += 1;
      }
    });
    return { data: data, filled: filled };
  }

  function showEmpty(message) {
    result.hidden = true;
    empty.hidden = false;
    panel.className = "risk-live";
    if (message) { count.textContent = message; count.hidden = false; } else { count.hidden = true; }
  }

  function showResult(r) {
    var pct = Math.round(r.percent);
    var cut = Math.round(r.threshold * 100);
    value.textContent = pct + "%";
    band.textContent = r.risk + " risk";
    marker.style.left = Math.min(100, Math.max(0, r.percent)) + "%";
    flag.innerHTML = r.flagged
      ? "<strong>Flagged:</strong> at or above the " + cut + "% cut-off."
      : "<strong>Not flagged:</strong> below the " + cut + "% cut-off.";
    panel.className = "risk-live risk-" + r.risk;
    empty.hidden = true;
    result.hidden = false;
  }

  function update() {
    var state = collect();
    if (state.filled < names.length) {
      showEmpty(state.filled ? state.filled + " of " + names.length + " values entered" : "");
      return;
    }
    var request = ++latest;
    fetch(form.dataset.api, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.data)
    })
      .then(function (response) { return response.json().then(function (body) { return { ok: response.ok, body: body }; }); })
      .then(function (reply) {
        if (request !== latest) return; // a newer request is on its way
        if (reply.ok) { showResult(reply.body); return; }
        var fields = reply.body && reply.body.fields ? Object.keys(reply.body.fields).length : 0;
        showEmpty(fields ? "Check " + fields + " value" + (fields > 1 ? "s" : "") + " that are out of range." : "The estimate is not available right now.");
      })
      .catch(function () { if (request === latest) showEmpty("The estimate is not available right now."); });
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(update, 250);
  }

  form.addEventListener("input", schedule);
  form.addEventListener("change", schedule);
  update();
})();
