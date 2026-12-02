"use strict";
const data = JSON.parse(document.getElementById("payload").textContent);
const $ = (id) => document.getElementById(id);
const arms = ["hessian", "gradient"];
const armNames = { hessian: "Hessian", gradient: "Gradient" };
const proposalNames = { "saddle-free": "Saddle-free Newton", "trust-region": "Trust-region Newton" };
const colors = { hessian: "#006e63", gradient: "#b14a29" };
let study, iteration, plotted = [];
const fmt = (n, d = 4) => (n == null ? "—" : n.toFixed(d).replace("-", "−"));
const num = (n) => (n == null ? "—" : n.toLocaleString("en-GB"));
const small = (n) =>
  n == null
    ? "—"
    : n === 0
      ? "0"
      : Math.abs(n) < 0.0001
        ? n.toExponential(2)
        : fmt(n, Math.abs(n) < 0.01 ? 6 : 4);
const signed = (n) => (n == null ? "—" : (n > 0 ? "+" : "") + small(n));
const escapeHtml = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const table = (headers, rows) =>
  "<thead><tr>" +
  headers.map((h) => "<th scope='col'>" + h + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows.map((row) => "<tr>" + row.map((s) => "<td>" + s + "</td>").join("") + "</tr>").join("") +
  "</tbody>";
const runs = { ...data.runs };
const rank16Key = "block-krylov16";
const rank16SgdKey = "block-krylov16-sgd";
const directSgd = runs[rank16SgdKey];
const rank16 = runs[rank16Key];
const baselineKey = directSgd?.n && directSgd.n === rank16?.n ? rank16SgdKey : "backtrack60";
const baseline = runs[baselineKey];
if (rank16?.n && baseline?.n === rank16.n) {
  runs[rank16Key] = {
    ...rank16,
    rows: { ...rank16.rows, gradient: baseline.rows.gradient },
    stats: { ...rank16.stats, gradient: baseline.stats.gradient },
    armFounders: { gradient: baseline.founder },
    armArgmaxFounders: { gradient: baseline.argmaxFounder ?? null },
    sgdHardware: baseline.hardware,
    elapsed: rank16.elapsed + baseline.rows.gradient.reduce((sum, row) => sum + row.timing.total, 0),
  };
}
for (const pair of data.rateSweep) {
  const rows = Object.fromEntries(arms.map((arm) => [arm, []]));
  for (const row of pair.rows) {
    const history = rows[row.arm];
    const cumCalls = (history.at(-1)?.cumCalls ?? 0) + row.calls;
    history.push({ ...row, move: row.length, cumCalls });
  }
  runs[pair.key] = { ...pair, rows, title: "Uncapped · " + pair.target + " updates · SGD LR " + pair.rates.gradient };
}
const current = () => runs[study];
const runArms = (run = current()) => Object.keys(run.rows);
const armLabel = (arm) => arm === "hessian"
  ? proposalNames[current().hessian_proposal] ?? (current().krylov_rank ? "Rank-" + current().krylov_rank + " Krylov" : armNames[arm])
  : current().sgdHardware ? "SGD · " + current().sgdHardware.replace("NVIDIA ", "") : armNames[arm];
const statusLabel = (run) => run.n === run.target ? "Complete"
  : { RUN: "Running", PEND: "Queued", DONE: "Ended", EXIT: "Exited" }[run.scheduler] || "Status unconfirmed";
const parisTime = (date) =>
  new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Europe/Paris",
  }).format(date);
function renderOverview(run) {
  const rates = run.rates ?? run.backtrackedRates;
  const rate = run.hessian_proposal === "trust-region" ? " · Radius-constrained solve"
    : rates ? " · Hessian LR " + small(rates.hessian) : "";
  const terminal = runArms(run).map((arm) => {
    const loss = run.rows[arm].at(-1)?.loss ?? run.founder;
    return loss == null ? "" : " · " + armLabel(arm) + " " + fmt(loss, 5);
  });
  $("runOverview").textContent = statusLabel(run) + " · " + run.n + " / " + run.target + " updates" + rate
    + terminal.join("");
}
const curvature = new Set([
  "asymmetry_frobenius_ratio",
  "negative_eigenvalues",
  "diagonal_shift",
  "shifted_condition",
  "cosine_negative_gradient",
]);
const explanations = {
  loss: "Committed states include the founder at iteration 0. A stalled iteration retains its latent.",
  change:
    "Relaxed loss at the committed endpoint minus the rescored center. A stalled iteration has zero change.",
  first:
    "Relaxed loss at the first proposed endpoint minus its center. Positive values are uphill, including proposals later rejected.",
  move: "Actual latent L2 distance between successive committed states. Zero indicates a stall.",
  path: "Sum of realized latent L2 displacements since the founder.",
  calls: "Per-arm center, finite-difference probe and trial calls for this iteration.",
  radius: "Trust radius before backtracking. The accepted step can be much shorter.",
  build: "Measured wall time for curvature construction.",
  asymmetry_frobenius_ratio:
    "Relative Frobenius asymmetry of the raw finite-difference matrix before symmetrization.",
  negative_eigenvalues:
    "Number of negative eigenvalues in the symmetrized 256 × 256 Hessian before shifting.",
  diagonal_shift: "Scalar added to the diagonal for the safeguarded Newton solve.",
  shifted_condition: "Ratio of largest to smallest eigenvalue after the diagonal shift.",
  cosine_negative_gradient:
    "Cosine of the safeguarded Hessian direction with the negative gradient at that same Hessian center.",
};
function argmaxFounder(run, arm) {
  return run.armArgmaxFounders && arm in run.armArgmaxFounders
    ? run.armArgmaxFounders[arm] : run.argmaxFounder;
}

function trajectoryValue(row, metric) {
  if (metric === "argmax") return row.argmaxLoss;
  if (metric === "argmaxGap") return row.argmaxLoss == null ? null : row.argmaxLoss - row.loss;
  return curvature.has(metric) ? row.curvature[metric] : row[metric];
}

function chart() {
  const r = current(),
    metric = $("measure").value,
    axis = $("axis").value;
  const visible = curvature.has(metric) || metric === "build" ? ["hessian"] : runArms(r);
  const overlay = metric === "argmax", gap = metric === "argmaxGap";
  const w = Math.max($("plot").clientWidth, 260),
    h = $("plot").clientHeight,
    L = w < 480 ? 50 : 70,
    R = 15,
    T = 14,
    B = 43;
  const plotW = w - L - R,
    plotH = h - T - B;
  const windowSize = Number($("windowSize").value);
  const start = windowSize ? Math.max(1, r.n - windowSize + 1) : 0;
  const series = visible.flatMap(arm => (overlay ? ["loss", "argmax"] : [metric]).map(field => {
    const points = r.rows[arm]
      .filter((row) => row.step >= start)
      .map((row) => ({
        i: row.step,
        x: row[axis],
        y: trajectoryValue(row, field),
        invalid: (field === "argmax" || field === "argmaxGap") && row.argmaxValid === false,
      }));
    if (!start && ["loss", "argmax", "argmaxGap", "move", "path"].includes(field)) {
      const relaxed = r.armFounders?.[arm] ?? r.founder;
      const hard = argmaxFounder(r, arm);
      const initial = { loss: relaxed, argmax: hard, argmaxGap: hard == null ? null : hard - relaxed };
      points.unshift({ i: 0, x: 0, y: field in initial ? initial[field] : 0 });
    }
    const label = armLabel(arm) + (overlay ? field === "loss" ? " · Relaxed" : " · Argmax" : "");
    return { arm, label, points, dashed: overlay ? field === "argmax" : arm === "gradient" };
  }));
  $("legend").innerHTML = series.map(({arm, label, dashed}) =>
    "<span class='" + arm[0] + (dashed ? " dashed" : "") + "'>" + escapeHtml(label) + "</span>"
  ).join("");
  const all = series
    .flatMap(s => s.points)
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!all.length) {
    $("plot").textContent = r.n ? "No measured values for this selection." : "Waiting for saved updates.";
    $("plot").title = "";
    $("plotnote").textContent = "";
    plotted = [];
    return;
  }
  const xMin = start ? Math.min(...all.map((p) => p.x)) : 0;
  const xMax = Math.max(...all.map((p) => p.x), xMin + (axis === "step" ? 1 : 1e-9));
  const ys = all.map((p) => p.y);
  let lo = Math.min(...ys),
    hi = Math.max(...ys);
  const padding = (hi - lo) * 0.08 || Math.max(0.001, Math.abs(hi) * 0.05);
  lo -= padding;
  hi += padding;
  if (gap) {
    lo = Math.min(0, lo);
    hi = Math.max(0, hi);
  } else if (ys.every((y) => y >= 0)) lo = Math.max(0, lo);
  const X = (x) => L + ((x - xMin) / (xMax - xMin)) * plotW,
    Y = (y) => T + ((hi - y) / (hi - lo)) * plotH;
  function tick(n, span) {
    if (Math.abs(n) >= 10000 && span > 1000) return (n / 1000).toFixed(1) + "k";
    const digits = Math.max(0, Math.min(8, 1 - Math.floor(Math.log10(span))));
    return String(Number(n.toFixed(digits)));
  }
  let s =
    "<svg role='img' aria-label='" +
    escapeHtml($("measure").selectedOptions[0].text + " by " + $("axis").selectedOptions[0].text) +
    "' viewBox='0 0 " +
    w +
    " " +
    h +
    "'>";
  const line = (x1, y1, x2, y2, color, dash = "") =>
    "<line x1='" +
    x1 +
    "' y1='" +
    y1 +
    "' x2='" +
    x2 +
    "' y2='" +
    y2 +
    "' stroke='" +
    color +
    "' stroke-dasharray='" +
    dash +
    "'/>";
  for (let j = 0; j <= 4; j++) {
    const v = lo + ((hi - lo) * j) / 4,
      y = Y(v);
    s +=
      line(L, y, w - R, y, "#dce5df") +
      "<text x='" +
      (L - 7) +
      "' y='" +
      (y + 4) +
      "' text-anchor='end'>" +
      tick(v, (hi - lo) / 4) +
      "</text>";
  }
  const ticks = Math.min(w < 500 ? 3 : 5, axis === "step" ? xMax - xMin : Infinity);
  for (let j = 0; j <= ticks; j++) {
    const raw = xMin + ((xMax - xMin) * j) / ticks,
      v = axis === "step" ? Math.round(raw) : raw;
    s +=
      "<text x='" +
      X(v) +
      "' y='" +
      (h - 24) +
      "' text-anchor='middle'>" +
      tick(v, (xMax - xMin) / ticks) +
      "</text>";
  }
  s +=
    "<text x='" +
    (L + plotW / 2) +
    "' y='" +
    (h - 4) +
    "' text-anchor='middle'>" +
    escapeHtml($("axis").selectedOptions[0].text) +
    "</text>";
  if (lo <= 0 && hi >= 0) s += line(L, Y(0), w - R, Y(0), "#8d9f98", "3 4");
  plotted = [];
  for (const { arm, label, points: path, dashed } of series) {
    let points = "",
      pen = false;
    for (const p of path) {
      if (!Number.isFinite(p.y)) {
        pen = false;
        continue;
      }
      points += (pen ? "L" : "M") + X(p.x).toFixed(2) + "," + Y(p.y).toFixed(2) + " ";
      pen = true;
      plotted.push({ x: X(p.x), y: Y(p.y), label, step: p.i, value: p.y, invalid: p.invalid });
    }
    s +=
      "<path d='" +
      points +
      "' fill='none' stroke='" +
      colors[arm] +
      "' stroke-width='2.5' stroke-linejoin='round' " +
      (dashed ? "stroke-dasharray='6 3'" : "") +
      "/>";
    const selected = path.find((p) => p.i === iteration);
    if (selected && Number.isFinite(selected.y))
      s +=
        "<circle cx='" +
        X(selected.x) +
        "' cy='" +
        Y(selected.y) +
        "' r='4' fill='" +
        colors[arm] +
        "' stroke='white' stroke-width='1.5'/>";
  }
  $("plot").innerHTML = s + "</svg>";
  if (overlay || gap) {
    const selected = visible.map(arm => {
      const row = r.rows[arm][iteration - 1];
      const hard = row ? row.argmaxLoss : argmaxFounder(r, arm);
      const relaxed = row ? row.loss : r.armFounders?.[arm] ?? r.founder;
      const score = hard == null ? "score unavailable"
        : "argmax " + fmt(hard, 4) + ", relaxed " + fmt(relaxed, 4) + ", gap " + signed(hard - relaxed)
          + (row?.argmaxValid === false ? " (invalid decode)" : "");
      return armLabel(arm) + " · " + score;
    }).join(" | ");
    $("plotnote").textContent = "The same Protenix contact scorer evaluates the relaxed probabilities and the "
      + "one-hot argmax graph at each saved state. Positive gaps mean a worse loss after argmax. "
      + "Scores include raw graphs that fail chemical validation. Update " + iteration + " · " + selected;
    return;
  }
  const text = r.rates ? {
    loss: "Relaxed loss after each saved update. Uncapped runs keep uphill moves.",
    change: "Relaxed loss change from the previous saved point. Positive values are uphill.",
    move: "Actual latent L2 distance between successive saved states.",
    calls: "Per-arm center, Hessian probe and endpoint scorer calls.",
  }[metric] : null;
  const projected = r.krylov_rank ? {
    build: "Measured wall time for the directional gradient probes used to build the Krylov model.",
    asymmetry_frobenius_ratio: "Relative Frobenius asymmetry of the projected matrix before symmetrization.",
    negative_eigenvalues: "Number of negative eigenvalues in the symmetrized projected matrix before shifting.",
    diagonal_shift: "Scalar added to the projected Hessian for the safeguarded Newton solve.",
  }[metric] : null;
  $("plotnote").textContent = (text ?? projected ?? explanations[metric])
    + " Select a point or use the slider to see the molecules at that iteration.";
}
function nearest(e) {
  const box = $("plot").getBoundingClientRect(),
    x = e.clientX - box.left,
    y = e.clientY - box.top;
  return plotted.reduce((best, p) => {
    const d = (p.x - x) ** 2 + (p.y - y) ** 2;
    return !best || d < best.d ? { d, p } : best;
  }, null)?.p;
}
$("plot").onpointermove = (e) => {
  const p = nearest(e);
  if (p) $("plot").title = p.label + " · Iteration " + p.step + " · " + small(p.value)
    + (p.invalid ? " · Invalid decode" : "");
};
$("plot").onclick = (e) => {
  const p = nearest(e);
  if (p) setIteration(p.step);
};
function metrics() {
  const r = current(),
    s = r.stats;
  if (r.founder == null && !r.rates) {
    $("takeaway").textContent = statusLabel(r) + " · Waiting for the first saved state.";
    $("metrics").innerHTML = "";
    $("budget").textContent = "";
    return;
  }
  if (r.rates) {
    $("takeaway").textContent = r.n
      ? "Comparing " + r.n + " saved uncapped updates at SGD LR " + r.rates.gradient + " and Hessian LR " + small(r.rates.hessian) + "."
      : statusLabel(r) + " · Waiting for the first saved update.";
    const perArm = arms.map((arm) => {
      const rows = r.rows[arm], last = rows.at(-1);
      return [
        fmt(last?.loss, 6),
        last ? signed(last.loss - r.founder) : "—",
        last ? small(last.path / r.n) : "—",
        fmt(last?.path, 6),
        last ? num(rows.filter((row) => row.change > 0.01).length) : "—",
        num(last?.cumCalls),
      ];
    });
    const labels = ["Latest relaxed loss", "Change from founder", "Mean latent L2 step",
      "Cumulative latent L2", "Relaxed loss rises greater than 0.01", "Optimizer scorer calls"];
    $("metrics").innerHTML = table(["Metric", "Hessian", "Gradient"],
      labels.map((label, i) => [label, perArm[0][i], perArm[1][i]]));
    $("budget").textContent = "Each iteration scores one endpoint per arm. The Hessian arm uses 512 additional gradient probes.";
    return;
  }
  const gap = s.gradient ? s.gradient.loss - s.hessian.loss : null;
  $("takeaway").textContent = gap == null
    ? "Relaxed loss reached " + fmt(s.hessian.loss, 5) + " at iteration " + r.n + "."
    :
    "At iteration " +
    r.n +
    ", " +
    (gap === 0
      ? "the two arms have equal relaxed loss."
      : armLabel(gap > 0 ? "hessian" : "gradient") + " leads by " + fmt(Math.abs(gap), 5) + " in relaxed loss.") +
    " Cumulative latent L2 distance is " +
    fmt(s.hessian.path, 4) +
    " for " + armLabel("hessian") + " and " +
    fmt(s.gradient.path, 4) +
    " for gradient.";
  const backtracked = r.backtrackedRates;
  const first = backtracked ? "first capped trial" : "first proposal";
  const metrics = [
    ["Relaxed contact loss", (a) => fmt(s[a].loss, 6)],
    ["Change from founder", (a) => signed(s[a].loss - (r.armFounders?.[a] ?? r.founder))],
    ["Accepted / stalled iterations", (a) => s[a].accepted + " / " + (r.n - s[a].accepted)],
    ...(backtracked ? [
      ["Clipped proposals / iterations", (a) => num(s[a].clipped) + " / " + num(r.n)],
      ["Median proposal L2 before clipping", (a) => small(s[a].medianUnclipped)],
    ] : []),
    ["Median accepted L2 step", (a) => small(s[a].medianMove)],
    ["Cumulative latent L2 distance", (a) => fmt(s[a].path, 7)],
    ["Uphill " + first + "s / scored", (a) => s[a].uphill + " / " + s[a].scoredFirst],
    ...(backtracked ? [["Uphill first trials recovered by backtracking", (a) => num(s[a].recovered)]] : []),
    ["Relaxed loss rises > 0.01 on the " + first, (a) => num(s[a].spikes)],
    ["Rejected scored proposals", (a) => num(s[a].rejected)],
    ["Largest rejected relaxed loss rise", (a) => signed(s[a].maxRejected)],
    ["Optimizer scorer calls", (a) => num(s[a].calls)],
    ...(r.sgdHardware ? [["Optimizer minutes", (a) =>
      fmt(r.rows[a].reduce((sum, row) => sum + row.timing.total, 0) / 60, 2)]] : []),
    ...(backtracked ? [["Trial scoring share of optimizer time", (a) =>
      s[a].trialTimeShare == null ? "—" : fmt(100 * s[a].trialTimeShare, 1) + "%"]] : []),
  ];
  if (study === "matched") metrics.push(["Trials where only this arm qualified", (a) => num(r.oneSided[a])]);
  $("metrics").innerHTML = table(
    ["Metric", ...runArms(r).map(armLabel)],
    metrics.map(([name, fn]) => [name, ...runArms(r).map(fn)]),
  );
  $("budget").textContent =
    (backtracked ? "The optimizer caps moves at latent L2 " + r.clipRadius +
      " and halve rejected steps until relaxed loss decreases or the trial ladder ends. " : "") +
    "Optimizer calls include centers, " +
    (r.krylov_rank ? "up to " + (2 * r.krylov_rank) + " probes per Krylov build" : "512 probes per full Hessian") +
    ", and all scored trials. Setup and hard readouts are excluded. Recorded optimization time totals " +
    fmt(r.elapsed / 3600, 2) +
    " h, including " +
    fmt(r.construction / 3600, 2) +
    " h for curvature construction." +
    (study === "matched" && r.maxGap != null
      ? " Maximum realized length mismatch across accepted pairs was " +
        fmt(100 * r.maxGap, 4) +
        "% (limit 0.5%)."
      : "");
  if (r.eta && r.scheduler === "RUN")
    $("budget").textContent +=
      " The last " +
      Math.min(r.n - 1, 20) +
      " intervals averaged " +
      fmt(r.seconds_per_iteration / 60, 1) +
      " min. At that pace the final optimizer iteration is due around " +
      parisTime(new Date(r.eta * 1000)) +
      " (Paris).";
  if (r.krylov_rank === 16)
    $("budget").textContent += " Rank 16 uses four distinct probes per curvature batch and duplicates each center or trial across four lanes.";
  else if (r.nativeBatchWidth)
    $("budget").textContent += " Each scorer call uses " + r.nativeBatchWidth + " identical native batch lanes.";
}
function detail() {
  const r = current(),
    activeArms = runArms(r),
    rows = activeArms.map((a) => r.rows[a][iteration - 1]);
  $("decisionNote").textContent = "";
  if (r.rates && iteration > 0) {
    $("inspectTitle").textContent = "Scored endpoints · iteration " + iteration;
    $("localInfo").textContent = "";
    $("ladder").innerHTML = table(
      ["Arm", "Relaxed loss", "Loss change from previous point", "Realized L2", "Scorer calls"],
      rows.map((row, i) => [armNames[arms[i]], fmt(row.loss, 6), signed(row.change), small(row.move), num(row.calls)]),
    );
    return;
  }
  $("inspectTitle").textContent = "Trial ladder · iteration " + iteration;
  if (!rows[0]) {
    $("ladder").innerHTML = "";
    $("inspectTitle").textContent = r.founder == null ? "Iteration details" : "Starting molecule · iteration 0";
    $("localInfo").textContent = r.founder == null
      ? "Waiting for the first saved state." : "Starting relaxed loss " + fmt(r.founder, 6) + ".";
    return;
  }
  $("localInfo").textContent = activeArms
    .map(
      (a, j) =>
        armLabel(a) +
        " center " +
        fmt(rows[j].center, 6) +
        ", committed " +
        fmt(rows[j].loss, 6) +
        ", realized L2 " +
        small(rows[j].move) +
        (r.backtrackedRates ? ", proposed L2 " + small(rows[j].unclipped) + " → " + small(rows[j].nominal) : ""),
    )
    .join("   ·   ");
  const records = [];
  for (let k = 0; k < Math.max(...rows.map((row) => row.trials.length)); k++) {
    for (const [j, a] of activeArms.entries()) {
      const t = rows[j].trials[k];
      if (!t) continue;
      const reason =
        t.delta == null
          ? "Length unresolved"
          : t.accepted
            ? "Committed"
            : t.eligible && study === "matched"
              ? "Partner rejected"
              : t.valid === false && !r.backtrackedRates
                ? "Invalid endpoint"
                : t.delta >= -1e-7
                  ? "Insufficient descent"
                  : study !== "matched" && !r.backtrackedRates && t.predicted >= 0
                    ? "Prediction uphill"
                    : "Rejected";
      records.push([
        k + 1,
        "<span class='" + a[0] + "text'>" + armLabel(a) + "</span>",
        small(t.scale),
        small(t.length),
        signed(t.predicted),
        signed(t.delta),
        reason,
      ]);
    }
  }
  $("ladder").innerHTML = table(
    ["Trial", "Arm", "Scale", "Actual L2", "Predicted Δ", "Relaxed Δ", "Decision"],
    records,
  );
  $("decisionNote").textContent =
    r.backtrackedRates
      ? "Backtracking accepts a trial when its measured relaxed loss falls by more than 10⁻⁷."
      : "Negative Δ means improvement relative to the rescored center. Hessian uses a quadratic prediction and gradient uses a linear prediction.";
}
function panel() {
  const radius = +$("panelRadius").value;
  let hWins = 0,
    gWins = 0,
    maxCharge = 0;
  const rows = data.panel.centers.map((c) => {
    const s = c.slices.find((x) => x.radius === radius),
      f = s.features,
      d = s.contact_delta;
    hWins += Number(d.hessian < d.gradient);
    gWins += Number(d.gradient < d.hessian);
    maxCharge = Math.max(maxCharge, f.expected_charge.hessian_norm, f.expected_charge.gradient_norm);
    return [
      c.step,
      fmt(s.latent.cosine, 3),
      ...["element", "expected_charge", "bond_presence", "combined"].map((k) => fmt(f[k].cosine, 3)),
      small(f.combined.hessian_norm) + " / " + small(f.combined.gradient_norm),
      signed(d.hessian),
      signed(d.gradient),
    ];
  });
  $("cosines").innerHTML = table(
    [
      "Iteration",
      "Latent cos",
      "Element cos",
      "Charge cos",
      "Bond cos",
      "Combined cos",
      "Feature L2 · H / G",
      "Hessian relaxed Δ",
      "Gradient relaxed Δ",
    ],
    rows,
  );
  $("panelNote").textContent =
    "At L2 " +
    radius +
    ", Hessian reached lower loss at " +
    hWins +
    " of " +
    rows.length +
    " centers and gradient at " +
    gWins +
    ". Combined feature L2 uses the native units of element, expected charge and bond presence. The largest charge-change norm was " +
    small(maxCharge) +
    ". The two radii and five centers used " +
    data.panel.native_calls +
    " dedicated scorer calls.";
}
function setIteration(i) {
  if (!Number.isFinite(i)) return;
  iteration = Math.max(0, Math.min(current().n, Math.round(i)));
  if ($("moleculeMode").value === "changes" && !moleculeSteps.includes(iteration)) {
    $("moleculeMode").value = "all";
    updateMoleculeSteps();
  }
  const windowSize = Number($("windowSize").value);
  if (windowSize && iteration < current().n - windowSize + 1) $("windowSize").value = "0";
  $("step").value = iteration;
  $("stepNumber").value = iteration;
  chart();
  detail();
  drawMoleculePair();
}
function selectRun(key, recordSelection = true) {
  study = key;
  const r = current();
  syncRunPickers(key);
  if (recordSelection && !data.portable && location.protocol === "http:") {
    const url = new URL(location.href);
    url.searchParams.set("run", key);
    history.replaceState(null, "", url);
  }
  $("axis").value = "step";
  $("windowSize").value = "0";
  const uncappedMeasures = ["loss", "change", "move", "path", "calls"];
  const showArgmax = r.argmaxFounder != null;
  for (const option of $("measure").options) {
    const argmaxMeasure = ["argmax", "argmaxGap"].includes(option.value);
    option.hidden = argmaxMeasure && !showArgmax;
    option.disabled = option.hidden || (!!r.rates && !uncappedMeasures.includes(option.value));
  }
  const scored = showArgmax && Object.values(r.rows).some(rows => rows.some(row => row.argmaxLoss != null));
  $("measure").value = scored ? "argmax" : "loss";
  $("moleculeMode").value = "all";
  updateMoleculeSteps();
  renderOverview(r);
  const clipping = r.stepLimit != null;
  $("clippingStatus").dataset.enabled = clipping;
  $("clippingStatus").textContent = clipping ? "Clipping enabled · L2 cap " + r.stepLimit : "Clipping disabled";
  $("backtrackingStatus").dataset.enabled = r.backtracking;
  $("backtrackingStatus").textContent = r.backtracking ? "Backtracking enabled" : "Backtracking disabled";
  $("selectedTitle").textContent = r.title;
  $("auditStudy").textContent = r.title;
  $("moleculeTitle").textContent = r.title;
  $("moleculePair").querySelector("[data-arm='hessian'] h3").textContent = r.krylov_rank || r.hessian_proposal
    ? armLabel("hessian") : "Full Hessian";
  $("moleculePair").querySelector("[data-arm='gradient'] h3").textContent = r.sgdHardware ? armLabel("gradient") : "SGD";
  for (const id of ["step", "stepNumber"]) {
    $(id).max = r.n;
    $(id).disabled = r.n === 0;
  }
  metrics();
  setIteration(r.n);
}
$("axis").onchange = chart;
$("measure").onchange = chart;
$("windowSize").onchange = () =>
  setIteration(
    Math.max(iteration, Number($("windowSize").value) ? current().n - Number($("windowSize").value) + 1 : 0),
  );
$("step").oninput = (e) => setIteration(+e.target.value);
$("stepNumber").onchange = (e) => setIteration(e.target.valueAsNumber);
$("panelRadius").onchange = panel;
new ResizeObserver(() => chart()).observe($("plot"));
$("asof").textContent = "Snapshot · " + parisTime(new Date(data.captured)) + " (Paris)";
$("receipt").textContent =
  Object.values(data.runs)
    .map((r) => r.title + " · job " + r.job + (r.hardware ? " · " + r.hardware : "") + "\n" + r.source)
    .join("\n\n") +
  "\n\nEvidence SHA-256  " +
  data.sourceSha256;
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(data.paragraph);
    $("copy").textContent = "Copied results";
  } catch {
    window.prompt("Copy this results paragraph", data.paragraph);
  }
};
const live =
  !data.portable &&
  location.protocol === "http:" &&
  location.hostname === "127.0.0.1" &&
  ["8796", "8797"].includes(location.port);
if (live) {
  $("refresh").onclick = async () => {
    $("refresh").disabled = true;
    $("syncmsg").textContent = "Reading committed DTU records…";
    try {
      const resp = await fetch("/refresh", { method: "POST", headers: { "X-Mosaic-Refresh": "1" } });
      if (!resp.ok) throw new Error(await resp.text());
      location.reload();
    } catch (e) {
      if (location.port === "8796" && e.message.includes("Expected one cached prefix length per run")) {
        const next = new URL(location.href);
        next.port = "8797";
        const link = document.createElement("a");
        link.href = next.href;
        link.textContent = "Open the updated live report to refresh all runs.";
        $("syncmsg").replaceChildren(link);
      } else {
        $("syncmsg").textContent = "Refresh failed. " + e.message;
      }
      $("refresh").disabled = false;
    }
  };
} else {
  $("refresh").textContent = "How to refresh";
  $("refresh").onclick = () => {
    $("syncmsg").textContent = data.portable
      ? "Refresh the original Mosaic report and export a new snapshot."
      : "Double-click Refresh report.cmd in the report folder, then reload this page.";
  };
}
panel();

const repeats = Object.entries(data.runs).filter(([, run]) => run.initialization_seed && run.target === 75)
  .sort(([, a], [, b]) => a.initialization_seed - b.initialization_seed || (a.krylov_rank ?? 0) - (b.krylov_rank ?? 0));
if (repeats.length) {
  $("replication").hidden = false;
  $("replicationTable").innerHTML = table(
    ["Initialization", "Curvature method", "GPU", "Progress", "Curvature arm at 41", "SGD at 41",
      "Curvature arm at 75", "SGD at 75", "Mean build (s)"],
    [["original", data.runs.original], ...repeats].map(([key, run]) => [
      "<a href='?run=" + encodeURIComponent(key) + "#trajectory'>Seed " + (run.initialization_seed ?? 17) + "</a>",
      run.krylov_rank ? "Rank-" + run.krylov_rank + " Krylov" : "Full Hessian",
      escapeHtml(run.gpu_family ?? run.hardware ?? "—"),
      statusLabel(run) + " · " + run.n + " / " + run.target,
      ...[41, 75].flatMap((step) => arms.map((arm) => fmt(run.rows[arm][step-1]?.loss, 5))),
      run.n ? fmt(run.construction / run.n, 1) : "—",
    ]),
  );
  for (const link of $("replicationTable").querySelectorAll("a")) {
    link.onclick = (event) => {
      event.preventDefault();
      selectRun(new URL(link.href).searchParams.get("run"));
      $("trajectory").scrollIntoView();
    };
  }
}

const guardedStarts = ["backtrack60", "br601", "br602", "br603"].filter(key => runs[key]);
const proposalComparison = [["br603", "hessian", "Damped Newton"], ["br603", "gradient", "SGD"],
  ["saddle-free", "hessian", proposalNames["saddle-free"]], ["trust-region", "hessian", proposalNames["trust-region"]]]
  .filter(([key]) => runs[key]);
const runLink = (key, label) => "<a href='?run=" + encodeURIComponent(key) + "#trajectory'>" + label + "</a>";

if (guardedStarts.length) {
  $("lr60").hidden = false;
  if (rank16 && runs.backtrack60) {
    const shared = Math.min(rank16.n, runs.backtrack60.n);
    const comparisons = [[rank16, rank16Key, "hessian", "Rank-16 block Krylov"],
      [runs.backtrack60, "backtrack60", "hessian", "Full damped Newton"],
      [runs.backtrack60, "backtrack60", "gradient", "SGD reference"]];
    if (directSgd) comparisons.splice(2, 0, [directSgd, rank16Key, "gradient", "SGD (matched A100 scorer)"]);
    $("blockComparison").hidden = false;
    $("blockLosses").innerHTML = table(["Method", "GPU", "Progress", "Relaxed loss at update " + shared,
      "Latest relaxed loss", "Optimizer minutes through update " + shared],
      comparisons.map(([run, key, arm, label]) => {
        const rows = run.rows[arm], prefix = rows.slice(0, shared);
        const atShared = shared ? rows[shared - 1]?.loss : run.founder;
        return [runLink(key, label), escapeHtml(run.hardware ?? run.gpu_family ?? "—"), statusLabel(run) + " · " + run.n + " / " + run.target,
          fmt(atShared, 5), fmt(rows.at(-1)?.loss ?? run.founder, 5),
          shared && prefix.length === shared ? fmt(prefix.reduce((sum, row) => sum + row.timing.total, 0) / 60, 1) : "—"];
      }));
  }
  const rank16Repeats = Object.entries(runs).filter(([, run]) => run.krylov_rank === 16 && run.initialization_seed);
  if (rank16 && rank16Repeats.length) {
    $("blockRepeats").hidden = false;
    const referenceRuns = {17: runs.backtrack60, 18: runs.br601, 29: runs.br603};
    const comparisons = [[rank16Key, runs[rank16Key]], ...rank16Repeats];
    $("blockRepeatLosses").innerHTML = table(
      ["Seed", "Rank-16 GPU", "Progress", "Shared update", "Rank-16 loss", "Full-Hessian loss", "Paired SGD loss"],
      comparisons.map(([key, run]) => {
        const seed = run.initialization_seed ?? 17;
        const reference = referenceRuns[seed];
        const update = Math.min(run.n, reference?.n ?? 0);
        return [runLink(key, "Seed " + seed), escapeHtml(run.hardware ?? run.gpu_family ?? "—"),
          statusLabel(run) + " · " + run.n + " / " + run.target, update || "—",
          fmt(run.rows.hessian[update - 1]?.loss, 5), fmt(reference?.rows.hessian[update - 1]?.loss, 5),
          fmt(run.rows.gradient?.[update - 1]?.loss, 5)];
      }),
    );
  }
  $("guardedStarts").innerHTML = table(["Initialization", "GPU", "Progress", "Latest damped Newton loss", "Latest SGD loss"],
    guardedStarts.map(key => {
      const run = runs[key];
      return [runLink(key, "Seed " + (run.initialization_seed ?? 17)), escapeHtml(run.gpu_family ?? run.hardware ?? "—"),
        statusLabel(run) + " · " + run.n + " / " + run.target,
        ...arms.map(arm => fmt(run.rows[arm].at(-1)?.loss, 5))];
    }));
  const slider = $("curvatureStep");
  const common = proposalComparison.length === 4 ? Math.min(...proposalComparison.map(([key]) => runs[key].n)) : 0;
  slider.max = slider.value = common;
  slider.disabled = common === 0;
  const renderComparison = () => {
    const step = Number(slider.value);
    $("curvatureIndex").textContent = step + " / " + common;
    $("curvatureComparison").innerHTML = table(["Method", "GPU", "Progress", "Loss at update " + step, "Latest loss"],
      proposalComparison.map(([key, arm, label]) => {
        const run = runs[key];
        return [runLink(key, label), escapeHtml(run.gpu_family ?? run.hardware ?? "—"),
          statusLabel(run) + " · " + run.n + " / " + run.target,
          fmt(step ? run.rows[arm][step - 1]?.loss : run.founder, 5), fmt(run.rows[arm].at(-1)?.loss, 5)];
      }));
  };
  slider.oninput = renderComparison;
  renderComparison();
  $("lr60").onclick = event => {
    const link = event.target.closest("a");
    if (!link) return;
    event.preventDefault();
    selectRun(new URL(link.href).searchParams.get("run"));
    $("trajectory").scrollIntoView();
  };
}

function renderInitializationStudies() {
  const studies = data.initializationStudies;
  if (!studies?.noise.length && !studies?.recovery) return;
  $("initialization-pilots").hidden = false;
  if (studies.noise.length) {
    $("noisePilot").hidden = false;
    $("noiseResults").innerHTML = table(
      ["Draw", "Initial L2", "Method", "Progress", "Relaxed loss", "Distance ratio"],
      studies.noise.map(row => [row.draw, row.radius, row.arm === "hessian" ? "Full damped Newton" : "SGD",
        statusLabel(row) + " · " + row.n + " / " + row.target, fmt(row.loss, 5), fmt(row.distance_ratio, 2)]),
    );
  }
  const recovery = studies.recovery;
  if (recovery) {
    $("ligandPilot").hidden = false;
    const finished = recovery.rows.filter(row => row.n === recovery.target).length;
    $("ligandProgress").textContent = "DTU job " + recovery.job + " · "
      + statusLabel({ ...recovery, n: finished, target: recovery.rows.length }) + " · "
      + finished + " / " + recovery.rows.length + " trajectories complete";
    $("ligandResults").innerHTML = table(
      ["Start", "Initial L2", "Method", "Updates", "Starting decode", "First JQ1 match", "Latest decode", "Relaxed loss", "Latent L2"],
      recovery.rows.map(row => [
        row.draw || "Encoder mean", row.radius, row.arm === "hessian" ? "Rank-16 Krylov" : "SGD",
        row.n + " / " + recovery.target,
        row.start_valid == null ? "—" : row.starts_at_target ? "JQ1" : row.start_valid ? "Other graph" : "Invalid graph",
        row.first_match ?? "—", row.endpoint_match == null ? "—" : row.endpoint_match ? "JQ1" : "No JQ1 match",
        fmt(row.loss, 5), fmt(row.distance, 3),
      ]),
    );
  }
}
renderInitializationStudies();

const computeMethods = { rank16: "Rank-16 Krylov", dense: "Full Hessian", sgd: "SGD",
  lbfgs: "L-BFGS", "rank16-reuse": "Rank-16 Krylov, reuse" };
const computeColors = { rank16: "#006e63", dense: "#315c9b", sgd: "#b14a29",
  lbfgs: "#91457d", "rank16-reuse": "#7c650c" };
const computeLabel = run => computeMethods[run.method] + (run.width === 1 ? " · serial" : run.width ? " · batch " + run.width : "");

function computePlot(runs) {
  const series = runs.filter(run => run.settings).map(run => ({
    run, points: [[0, run.settings.founder_loss], ...run.points],
  }));
  if (!series.length) return '<p class="note">Waiting for the first saved scores.</p>';
  const scores = series.flatMap(s => s.points.map(point => point[1]));
  const bottom = Math.min(...scores), top = Math.max(...scores);
  const pad = .08 * (top - bottom) || .01;
  const low = bottom - pad, high = top + pad;
  const x = seconds => 70 + 464 * seconds / 1200;
  const y = loss => 220 - 198 * (loss - low) / (high - low);
  const grid = [0, 5, 10, 15, 20].map(minute => {
    const px = x(minute * 60);
    return `<path d="M${px} 22 V220" stroke="#e0e7e3"/><text x="${px}" y="241" text-anchor="middle">${minute}</text>`;
  }).join("") + Array.from({length: 5}, (_, i) => {
    const score = low + i * (high - low) / 4;
    const py = y(score);
    return `<path d="M70 ${py} H534" stroke="#e0e7e3"/><text x="63" y="${py + 4}" text-anchor="end">${fmt(score, 3)}</text>`;
  }).join("");
  const curves = series.map(({run, points}) => {
    const color = computeColors[run.method];
    const [time, loss] = points.at(-1);
    let segments = `M${x(0)} ${y(points[0][1])}`;
    for (const [seconds, value] of points.slice(1)) segments += ` H${x(seconds)} V${y(value)}`;
    if (run.status === "DONE") segments += ` H${x(1200)}`;
    return `<path d="${segments}" fill="none" stroke="${color}" stroke-width="2"/>
      <circle cx="${x(time)}" cy="${y(loss)}" r="3" fill="${color}"><title>${computeLabel(run)} at ${fmt(time/60, 1)} min, loss ${fmt(loss, 5)}</title></circle>`;
  }).join("");
  return `<svg viewBox="0 0 550 270" role="img" aria-label="Relaxed loss versus optimizer minutes">
    ${grid}${curves}<text x="302" y="263" text-anchor="middle">Optimizer minutes</text>
    <text x="-121" y="13" text-anchor="middle" transform="rotate(-90)">Relaxed loss</text></svg>`;
}

function renderComputeBenchmarks() {
  const dataSet = data.computeBenchmarks;
  if (!dataSet || !Object.keys(dataSet.timed).length) return;
  $("compute-time").hidden = false;
  const status = run => run.outcome ?? statusLabel({ n: run.status === "DONE" ? 1 : 0, target: 1, scheduler: run.status });
  for (const [name, runs] of Object.entries(dataSet.timed)) {
    const section = document.createElement("article");
    section.innerHTML = `<h3>${name === "nesso" ? "Nesso‑1 affinity loss" : "Protenix relaxed contact loss"}</h3>
      ${computePlot(runs)}<div class="tablescroll"><table>${table(
        ["Method", "GPU", "Status", "Updates", "Latest loss", "Best loss at valid decode"],
        runs.map(run => {
          const valid = run.points.filter(point => point[2]).map(point => point[1]);
          return [`<span style="color:${computeColors[run.method]}">${computeLabel(run)}</span>`,
            escapeHtml(run.settings?.hardware?.split(",")[0] ?? run.queued_gpu ?? "—"), status(run),
            run.points.length, fmt(run.points.at(-1)?.[1], 5), valid.length ? fmt(Math.min(...valid), 5) : "—"];
        }),
      )}</table></div>`;
    $("computePlots").append(section);
  }
  if (dataSet.standard.length) {
    $("nesso100").hidden = false;
    $("nesso100Results").innerHTML = table(
      ["Seed", "Method", "Status", "Updates", "Latest affinity loss", "LR multiplier"],
      dataSet.standard.map(run => [run.seed, computeLabel(run), status(run), run.points.length + " / 100",
        fmt(run.points.at(-1)?.[1], 5), fmt(run.settings?.loss_scale, 4)]),
    );
  }
}
renderComputeBenchmarks();

function learningRateSweep() {
  const levels = data.rateSweep;
  if (!levels.length) {
    $("fixedNote").textContent = "Refresh from DTU to collect the learning-rate sweep.";
    return;
  }
  const common = Math.min(...levels.map((r) => r.n));
  const shared = $("fixedPrefix").value === "common";
  const lines = [];
  for (const run of levels) {
    const n = shared ? common : run.n;
    const status = statusLabel(run);
    for (const arm of arms) {
      const records = run.rows.filter((row) => row.arm === arm && row.step <= n);
      const changes = records.map((row) => row.change);
      const meanLength = n ? records.reduce((v, row) => v + row.length, 0) / n : null;
      const meanAbsolute = n ? changes.reduce((v, d) => v + Math.abs(d), 0) / n : null;
      const largestRise = n ? Math.max(0, ...changes) : null;
      const bestLoss = n ? Math.min(run.founder, ...records.map((row) => row.loss)) : null;
      lines.push([
        small(run.rates[arm]),
        status + " · " + run.n + "/" + run.target,
        armNames[arm],
        n,
        fmt(meanLength, 6),
        fmt(records.at(-1)?.step_length_cv, 2),
        fmt(records.at(-1)?.loss, 6),
        fmt(bestLoss, 6),
        n ? changes.filter((d) => d > 0.01).length : "—",
        signed(largestRise),
        small(meanAbsolute),
      ]);
    }
  }
  $("fixedTable").innerHTML = table(
    [
      "Learning rate",
      "Run progress",
      "Arm",
      "Steps shown",
      "Mean realized L2",
      "Step-length CV",
      "Latest relaxed loss",
      "Best relaxed loss",
      "Spikes (>0.01)",
      "Largest rise",
      "Mean |Δloss|",
    ],
    lines,
  );
  $("fixedNote").textContent =
    "All " + levels.length + " pairs share " +
    common +
    " completed iterations. Each Hessian uses 512 fresh finite-difference probes. Seed 17 is the sole founder.";
  const cal = data.calibration;
  const profiles = [];
  for (const [study, p] of Object.entries(cal.profiles)) {
    for (const [key, label] of [["gradient", "Gradient"], ["newton", "Damped Newton"]]) {
      profiles.push([study, p.centers, label, ...["q10","median","q90","mean"].map(k=>fmt(p[key][k],4))]);
    }
  }
  $("calibrationTable").innerHTML = table(["Source trajectory","Centers","Direction","10th percentile","Median","90th percentile","Mean"],profiles);
  $("calibrationNote").textContent = "At each saved Hessian center we measured both unscaled direction norms. "
    + "Weighting the two trajectories equally gave means of "+fmt(cal.gradient_mean,4)+" for the gradient and "
    +fmt(cal.newton_mean,4)+" for damped Newton. Their ratio sets Hessian LR to "
    +fmt(cal.hessian_lr_over_sgd_lr,4)+" × SGD LR. Individual step lengths can differ.";
}
$("fixedPrefix").onchange = learningRateSweep;
learningRateSweep();

function renderVariation() {
  const run = data.rateSweep[$("variationRate").selectedIndex];
  if (!run || !data.calibrationVariation) {
    $("variationFinding").textContent = "Refresh from DTU to load the calibrated rate pairs.";
    return;
  }
  const group = data.calibrationVariation[$("variationStudy").value];
  const cv = (stats) => stats.sd / stats.mean;
  const difference = 100 * (cv(group.hessian) / cv(group.gradient) - 1);
  $("variationFinding").textContent = "Across " + group.centers + " saved-state observations, the Hessian’s " +
    "relative step-length variation was " + Math.abs(difference).toFixed(1) + "% " +
    (difference >= 0 ? "higher" : "lower") + " than SGD’s.";
  $("variationTable").innerHTML = table(
    ["Method", "Learning rate", "Projected mean L2", "Standard deviation", "CV", "Largest projected step"],
    ["gradient", "hessian"].map((arm) => {
      const stats = group[arm], rate = run.rates[arm];
      return [armNames[arm], small(rate), small(rate * stats.mean), small(rate * stats.sd),
        fmt(cv(stats), 2), small(rate * stats.maximum)];
    }),
  );
}
for (const run of data.rateSweep) {
  $("variationRate").add(new Option(String(run.rates.gradient)));
}
if (data.rateSweep.some((run) => run.rates.gradient === 60)) $("variationRate").value = "60";
$("variationStudy").onchange = renderVariation;
$("variationRate").onchange = renderVariation;
renderVariation();

function renderBenchmark() {
  const benchmark = data.benchmark;
  const headline = $("benchmarkHeadline");
  $("benchmarkTables").hidden = !benchmark;
  $("benchmarkDownload").hidden = !benchmark;
  if (!benchmark) {
    headline.textContent = "Refresh from DTU to collect the benchmark.";
    return;
  }
  const methods = {
    SGD: ["SGD", 0], sgd: ["SGD", 0], full_saved: ["Full Hessian (archived)", 512],
    k4: ["Krylov rank 4", 8], k8: ["Krylov rank 8", 16], k16: ["Krylov rank 16", 32],
    reuse_4: ["Reuse Hessian after four iterations", 0],
  };
  $("benchmarkScreen").innerHTML = table(
    ["Method", "Centers", "Gradient probes for new direction", "Median cosine", "Minimum cosine"],
    Object.entries(benchmark.screen.summary).map(([method, row]) => [
      methods[method][0], row.centers, methods[method][1], fmt(row.median_cosine, 6), fmt(row.min_cosine, 3),
    ]),
  );
  const native = benchmark.native;
  for (const id of ["benchmarkBuilds", "benchmarkFresh"]) $(id).closest("details").hidden = !native;
  if (!native) {
    headline.textContent = "The archived-matrix screen is available. The native benchmark is awaiting results.";
    return;
  }
  const {serial, batch2, batch4} = native.builds;
  const percent = (value, digits = 2) => fmt(value * 100, digits) + "%";
  headline.textContent = "Batches of four built the Hessian in " + fmt(batch4.seconds, 1) + " s versus "
    + fmt(serial.seconds, 1) + " s serially on the same A100. The batched matrix differed from the L40S reference by "
    + percent(batch4.relative_matrix_error_vs_archive, 1) + ".";
  $("benchmarkBuilds").innerHTML = table(
    ["A100 path", "Probes", "Build (s)", "First batch (s)", "Throughput vs serial",
      "Probe gradient error", "Matrix error vs L40S", "Direction cosine vs L40S"],
    [["Serial", serial], ["Batch of 2", batch2], ["Batch of 4", batch4]].map(([label, row]) => [
      label, row.probes, fmt(row.seconds, 2), fmt(row.first_batch_seconds, 2),
      fmt(row.speedup ?? 1, 2) + "×", percent(row.diagonal_probe_vjp_vs_loss_fd_relative_error),
      percent(row.relative_matrix_error_vs_archive), fmt(row.direction_cosine_vs_archive_same_gradient, 6),
    ]),
  );
  $("benchmarkValidation").textContent = "Every batch was evaluated on a single " + native.device
    + " (DTU job " + native.job + "). The scalar path produced large gradient errors. "
    + "Timings describe the tested paths with their observed accuracy.";
  const rank8 = Object.values(native.centers).flatMap((row) => Object.values(row.comparison.k8.trials));
  const lowered = rank8.filter((trial) => trial.delta < 0).length;
  $("benchmarkFreshNote").textContent = "The live Krylov panel used the affected scalar A100 gradients. "
    + "Rank 8 lowered relaxed loss in " + lowered + " of " + rank8.length
    + " trials. The approximation’s performance with accurate fresh gradients remains open.";
  const centers = $("benchmarkCenter");
  const lengths = $("benchmarkLength");
  for (const center of Object.keys(native.centers)) centers.add(new Option(center));
  for (const length of Object.keys(native.centers[centers.value].comparison.sgd.trials).sort((a, b) => a - b)) {
    lengths.add(new Option(length));
  }
  function draw() {
    const selected = native.centers[centers.value];
    $("benchmarkFresh").innerHTML = table(
      ["Method", "Direction cosine vs full", "Fresh gradient probes", "Direction time (s)",
        "Actual step length", "Relaxed loss change"],
      ["sgd", "full_saved", "k4", "k8", "k16"].map((method) => {
        const row = selected.comparison[method];
        const trial = row.trials[lengths.value];
        return [methods[method][0], fmt(row.cosine, 3), method === "full_saved" ? "—" : row.probes,
          method === "sgd" ? "—" : fmt(row.seconds, 2), fmt(trial.displacement, 5), signed(trial.delta)];
      }),
    );
  }
  centers.onchange = lengths.onchange = draw;
  draw();
}
renderBenchmark();

const moleculeStudies = data.moleculeView.studies;
if (runs[rank16Key]?.sgdHardware) {
  moleculeStudies[rank16Key].arms.gradient = moleculeStudies[baselineKey].arms.gradient;
}
const structures = data.moleculeView.structures;
const moleculeSlider = $("moleculeStep");
let moleculeSteps = [];

function drawMoleculePair() {
  const {arms: frames, replayed} = moleculeStudies[study];
  const hasFrames = frames.hessian.length > 0;
  $("moleculePair").hidden = !hasFrames;
  $("moleculeScrub").hidden = !hasFrames;
  $("moleculeMode").disabled = !hasFrames;
  if (!hasFrames) {
    $("moleculeNote").textContent = "Waiting for the first saved molecule from this run.";
    return;
  }
  const i = iteration;
  moleculeSlider.value = moleculeSteps.indexOf(i);
  $("moleculeIndex").textContent = i + " / " + (frames.hessian.length - 1);
  moleculeSlider.setAttribute("aria-valuetext", "Iteration " + i);
  const navigation = $("moleculeMode").value === "changes"
    ? "The slider includes the starting molecule and each iteration with a decoded structure change."
    : "Iteration 0 is the starting molecule. Relaxed loss can change while the decoded structure stays the same.";
  $("moleculeNote").textContent = navigation + (replayed
    ? " These structures were decoded from saved latents with frozen VAE checkpoint 633116." : "");
  for (const card of $("moleculePair").querySelectorAll("article")) {
    const history = frames[card.dataset.arm];
    card.hidden = !history;
    if (!history) continue;
    const [id, loss] = history[i];
    const structure = structures[id];
    const img = card.querySelector("img");
    const url = $("molecules").dataset.assets + "/" + structure.image;
    if (img.getAttribute("src") !== url) img.setAttribute("src", url);
    const change = i === 0 ? "Starting molecule" : id === history[i - 1][0] ? "Same structure" : "Structure changed";
    card.querySelector(".moleculeCaption").textContent = change + " · Relaxed loss " + fmt(loss, 5)
      + (structure.reason ? " · Raw graph (" + structure.reason + ")" : "");
    card.querySelector("code").textContent = structure.smiles || "No valid canonical SMILES. The drawing shows the raw decoded graph.";
  }
}

function updateMoleculeSteps() {
  const frames = moleculeStudies[study].arms;
  const onlyChanges = $("moleculeMode").value === "changes";
  moleculeSteps = frames.hessian.map((_, i) => i).filter((i) =>
    !onlyChanges || i === 0 || Object.values(frames).some(history => history[i][0] !== history[i - 1][0]));
  moleculeSlider.max = Math.max(0, moleculeSteps.length - 1);
  moleculeSlider.disabled = moleculeSteps.length < 2;
}
const uncapped = data.rateSweep.map((pair) => pair.key).sort((a, b) =>
  runs[b].target - runs[a].target || runs[a].rates.gradient - runs[b].rates.gradient);
const runKeys = Object.keys(data.runs);
const runGroups = [
  ["Matched step lengths", ["matched"]],
  ["Backtracking", ["backtrack60", ...runKeys.filter(key => key.startsWith("br60") || key in proposalNames)]],
  ["Low-rank approximations", runKeys.filter(key => runs[key].krylov_rank)],
  ["Learning-rate sweep", uncapped],
  ["Independent starts", ["original", ...runKeys.filter(key => key.startsWith("init"))]],
].map(([label, keys]) => ({ label, keys: keys.filter(key => Object.hasOwn(runs, key)) })).filter(group => group.keys.length);
const runPickers = [$("runPicker"), $("moleculeStudy")];
let activeGroup;
for (const group of runGroups) {
  group.button = document.createElement("button");
  group.button.type = "button";
  group.button.textContent = group.label;
  group.button.setAttribute("aria-pressed", "false");
  group.button.onclick = () => {
    if (activeGroup !== group) selectRun(group.last ?? group.keys[0]);
  };
  $("experimentButtons").append(group.button);
}
for (const picker of runPickers) picker.onchange = () => selectRun(picker.value);
function syncRunPickers(key) {
  const group = runGroups.find(group => group.keys.includes(key));
  if (group !== activeGroup) {
    activeGroup?.button.setAttribute("aria-pressed", "false");
    group.button.setAttribute("aria-pressed", "true");
    for (const picker of runPickers) {
      picker.replaceChildren(...group.keys.map(id => new Option(runs[id].title, id)));
    }
    activeGroup = group;
  }
  group.last = key;
  for (const picker of runPickers) picker.value = key;
}
$("moleculeMode").onchange = () => {
  updateMoleculeSteps();
  setIteration(moleculeSteps.findLast((i) => i <= iteration) ?? 0);
};
moleculeSlider.oninput = () => setIteration(moleculeSteps[Number(moleculeSlider.value)]);
const linkedRun = new URLSearchParams(location.search).get("run");
selectRun(runGroups.some(group => group.keys.includes(linkedRun)) ? linkedRun : "matched", false);
