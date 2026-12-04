// Thin UI over the OCaml function exported by js_of_ocaml.
// window.runDiffCaml("architecture|epochs|lr|seed") -> JSON string

const $ = (id) => document.getElementById(id);

function drawLoss(history) {
  const canvas = $("loss");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = 24;
  ctx.clearRect(0, 0, w, h);

  if (history.length === 0) return;

  const values = history.map((point) => point[1]);
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (min === max) max = min + 1;

  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad);
  ctx.lineTo(pad, h - pad);
  ctx.lineTo(w - pad, h - pad);
  ctx.stroke();

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((point, i) => {
    const x = pad + (i / Math.max(1, history.length - 1)) * (w - 2 * pad);
    const y = h - pad - ((point[1] - min) / (max - min)) * (h - 2 * pad);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.fillStyle = "#94a3b8";
  ctx.font = "12px sans-serif";
  ctx.fillText(`loss ${min.toFixed(4)}`, pad, pad - 8);
  ctx.fillText(`epochs ${history[history.length - 1][0]}`, w - pad - 70, h - 8);
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
  $("summary").textContent = "Run failed.";
  $("shapes").querySelector("tbody").innerHTML = "";
  $("predictions").textContent = "";
  drawLoss([]);
}

function run() {
  if (typeof window.runDiffCaml !== "function") {
    showError("The OCaml JavaScript module did not load. Did you run scripts/build-static.sh?");
    return;
  }

  $("error").hidden = true;

  const input = [
    $("architecture").value,
    $("epochs").value,
    $("lr").value,
    $("seed").value,
  ].join("|");

  let data;
  try {
    data = JSON.parse(window.runDiffCaml(input));
  } catch (e) {
    showError(String(e));
    return;
  }

  if (!data.verified) {
    showError(data.error);
    return;
  }

  const body = $("shapes").querySelector("tbody");
  body.innerHTML = "";
  data.table.forEach((row) => {
    const tr = document.createElement("tr");
    [row.layer, row.in, row.out, row.params].forEach((value) => {
      const td = document.createElement("td");
      td.textContent = value;
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });

  const finalLoss = data.loss_history[data.loss_history.length - 1][1];
  $("summary").textContent =
    `Verified | ${data.total_params} trainable parameters | ` +
    `output dim ${data.final_dim} | ${data.correct}/4 correct | ` +
    `final loss ${finalLoss.toFixed(5)}`;

  $("predictions").textContent = data.targets
    .map((target, i) => {
      const pred = data.final_predictions[i];
      const label = pred > 0.5 ? 1 : 0;
      const status = label === target ? "CORRECT" : "INCORRECT";
      return `target ${target.toFixed(0)} | final ${pred.toFixed(4)}  [${status}]`;
    })
    .join("\n");

  drawLoss(data.loss_history);
}

$("run").addEventListener("click", run);
$("epochs").addEventListener("input", (e) => {
  $("epochs-value").textContent = e.target.value;
});
$("lr").addEventListener("input", (e) => {
  $("lr-value").textContent = e.target.value;
});
