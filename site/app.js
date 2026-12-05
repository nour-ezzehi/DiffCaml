// Thin UI over the OCaml function exported by js_of_ocaml.
// The heavy computation runs in a Web Worker so the page stays responsive.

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

function esc(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function shortName(name) {
  if (name.startsWith("Activation(")) return name.slice("Activation(".length, -1);
  if (name.startsWith("Residual[")) return "Residual";
  return name;
}

function drawNetwork(table) {
  const svg = $("network");
  const boxW = 104;
  const boxH = 64;
  const gap = 26;
  const x0 = 20;
  const y = 70;
  const width = x0 * 2 + table.length * boxW + (table.length - 1) * gap;
  svg.setAttribute("viewBox", `0 0 ${width} 210`);

  let out = `<defs>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L7,3 z" fill="#38bdf8"></path>
    </marker>
    <marker id="skip-arrow" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
      <path d="M0,0 L0,6 L7,3 z" fill="#fbbf24"></path>
    </marker>
  </defs>`;

  table.forEach((row, i) => {
    const x = x0 + i * (boxW + gap);
    const color = row.layer.startsWith("Residual")
      ? "#fbbf24"
      : row.layer.startsWith("Activation")
      ? "#38bdf8"
      : row.layer.startsWith("Linear")
      ? "#4ade80"
      : "#94a3b8";

    out += `<g>
      <rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="8"
            fill="#1e293b" stroke="${color}" stroke-width="2"></rect>
      <text x="${x + 8}" y="${y + 20}" font-size="12" fill="${color}">${esc(shortName(row.layer))}</text>
      <text x="${x + 8}" y="${y + 38}" font-size="11" fill="#94a3b8">${row.in} → ${row.out}</text>
      <text x="${x + 8}" y="${y + 54}" font-size="10" fill="#64748b">${row.params} params</text>
    </g>`;

    if (i < table.length - 1) {
      const nextX = x0 + (i + 1) * (boxW + gap);
      out += `<line x1="${x + boxW}" y1="${y + boxH / 2}"
                    x2="${nextX}" y2="${y + boxH / 2}"
                    stroke="#38bdf8" stroke-width="2" marker-end="url(#arrow)"></line>`;
    }
  });

  const residualIndex = table.findIndex((row) => row.layer.startsWith("Residual["));
  if (residualIndex > 0) {
    const match = table[residualIndex].layer.match(/\[(\d+) layers\]/);
    const count = match ? parseInt(match[1], 10) : 0;
    const startIndex = Math.max(0, residualIndex - count - 1);
    const sx = x0 + startIndex * (boxW + gap) + boxW / 2;
    const ex = x0 + residualIndex * (boxW + gap) + boxW / 2;
    const mid = (sx + ex) / 2;
    const top = y - 28;
    out += `<path d="M ${sx} ${y} Q ${mid} ${top} ${ex} ${y}"
                  fill="none" stroke="#fbbf24" stroke-width="2"
                  stroke-dasharray="5 4" marker-end="url(#skip-arrow)"></path>
            <text x="${mid}" y="${top - 6}" text-anchor="middle"
                  font-size="11" fill="#fbbf24">skip</text>`;
  }

  svg.innerHTML = out;
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
  $("summary").textContent = "Run failed.";
  $("shapes").querySelector("tbody").innerHTML = "";
  $("predictions").textContent = "";
  $("network").innerHTML = "";
  drawLoss([]);
}

function render(data) {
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

  drawNetwork(data.table);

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

function compute(input, done) {
  // Worker keeps the main thread free, so Firefox never reports a frozen page.
  if (typeof Worker !== "undefined") {
    try {
      const worker = new Worker("worker.js");
      worker.onmessage = (event) => {
        worker.terminate();
        done(event.data);
      };
      worker.onerror = (event) => {
        worker.terminate();
        done({ ok: false, error: event.message || "Worker failed" });
      };
      worker.postMessage(input);
      return;
    } catch (error) {
      // Fall back to running on the main thread if Workers are unavailable.
    }
  }

  // Fallback: let the browser paint the "Running..." state first.
  setTimeout(() => {
    try {
      done({ ok: true, json: window.runDiffCaml(input) });
    } catch (error) {
      done({ ok: false, error: String(error) });
    }
  }, 0);
}

function run() {
  const button = $("run");
  button.disabled = true;
  button.textContent = "Running in background…";
  $("error").hidden = true;
  $("summary").textContent =
    "Verifying, compiling and training… the page stays responsive.";
  $("shapes").querySelector("tbody").innerHTML = "";
  $("predictions").textContent = "";
  $("network").innerHTML = "";
  drawLoss([]);

  const input = [
    $("architecture").value,
    $("epochs").value,
    $("lr").value,
    $("seed").value,
  ].join("|");

  compute(input, (result) => {
    button.disabled = false;
    button.textContent = "Verify, compile & train";
    if (!result.ok) {
      showError(result.error);
      return;
    }
    try {
      render(JSON.parse(result.json));
    } catch (error) {
      showError(String(error));
    }
  });
}

$("run").addEventListener("click", run);
$("epochs").addEventListener("input", (e) => {
  $("epochs-value").textContent = e.target.value;
});
$("lr").addEventListener("input", (e) => {
  $("lr-value").textContent = e.target.value;
});
