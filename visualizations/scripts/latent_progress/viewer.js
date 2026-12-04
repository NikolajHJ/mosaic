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
    gradientMetricFounders: { argmaxLoss: baseline.argmaxFounder, vina: baseline.vinaFounder,
      ipsae: baseline.ipsaeFounder, pae: baseline.paeFounder },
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
  : current().pair ? "SGD" : current().sgdHardware ? "SGD · " + current().sgdHardware.replace("NVIDIA ", "") : armNames[arm];
const statusLabel = (run) => run.n === run.target ? "Complete"
  : { RUN: "Running", PEND: "Queued", DONE: "Ended", EXIT: "Exited" }[run.scheduler] || "Status unconfirmed";
const parisTime = (date) =>
  new Intl.DateTimeFormat("en-GB", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Europe/Paris",
  }).format(date);
function renderOverview(run) {
  if (run.pair) {
    $("runOverview").textContent = run.objective + " · " + arms.map(a => {
      const rows = run.rows[a], last = rows.at(-1);
      return armLabel(a) + " " + rows.length + "/100 · " +
        statusLabel({n: rows.length, target: 100, scheduler: run.pair[a].status ?? run.scheduler}) +
        (last ? " · " + fmt(last.loss, 5) + (last.valid ? " (valid)" : " (invalid)") : "");
    }).join("  |  ");
    return;
  }
  const rates = run.rates ?? run.backtrackedRates;
  const rate = run.hessian_proposal === "trust-region" ? " · Radius-constrained solve"
    : rates ? " · Hessian LR " + small(rates.hessian) : "";
  const terminal = runArms(run).map((arm) => {
    const loss = run.rows[arm].at(-1)?.loss ?? run.founder;
    return loss == null ? "" : " · " + armLabel(arm) + " " + fmt(loss, 5);
  });
  const resume = run.resume_at == null ? "" : " · Resumes after update " + run.resume_at;
  $("runOverview").textContent = statusLabel(run) + " · " + run.n + " / " + run.target + " updates" + resume + rate
    + terminal.join("");
}
const measureNotes = {
  loss: "Relaxed contact loss at each saved state.",
  argmaxLoss: "Protenix contact loss for the one-hot argmax graph. Raw scores may include chemically invalid graphs.",
  vina: "AutoDock Vina screening scores in the archived BRD4/JQ1 pocket (exhaustiveness 1). Lower is better. Gaps mark unavailable scores.",
  ipsae: "Interface predicted score from aligned errors.",
  pae: "BRD4–ligand interface predicted aligned error in ångströms.",
};
const confidenceMissing = {
  ipsae: "ipSAE needs paired structural confidence data. These contact-scoring runs did not produce it.",
  pae: "Interface PAE needs a confidence prediction for a BRD4–ligand structure. These runs saved no PAE matrices.",
};

function graphFounder(run, arm, metric) {
  if (run.pair) return run.initial[arm]?.[metric];
  if (metric === "loss") return run.armFounders?.[arm] ?? run.founder;
  if (arm === "gradient" && run.gradientMetricFounders) return run.gradientMetricFounders[metric];
  return {argmaxLoss: run.argmaxFounder, vina: run.vinaFounder, ipsae: run.ipsaeFounder, pae: run.paeFounder}[metric];
}

function chart() {
  const r = current(), metric = $("measure").value;
  const note = !r.pair ? measureNotes[metric] : metric === "loss" ? r.objective + ". Lower is better."
    : metric === "argmaxLoss" && !["blend","dock"].includes(r.kind) ? "No argmax loss trajectory was recorded for this objective."
    : metric === "vina" && r.kind === "dock" ? "Actual Vina redocking of valid molecules · " + r.source.dockStatus +
      ". Proxy estimates are in Diagnostics. Missing values indicate pending, invalid or failed docking."
    : measureNotes[metric];
  const visible = runArms(r);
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
  const series = visible.map(arm => {
    const points = r.rows[arm]
      .filter(row => row.step >= start)
      .map(row => ({i: row.step, x: row.step, y: row[metric],
        invalid: metric === "argmaxLoss" && row.argmaxValid === false}));
    if (!start) points.unshift({i: 0, x: 0, y: graphFounder(r, arm, metric)});
    return {arm, label: armLabel(arm), points, dashed: arm === "gradient"};
  });
  $("legend").innerHTML = series.map(({arm, label, dashed}) =>
    "<span class='" + arm[0] + (dashed ? " dashed" : "") + "'>" + escapeHtml(label) + "</span>"
  ).join("");
  const all = series
    .flatMap(s => s.points)
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!all.length) {
    $("plot").textContent = r.n ? "No measured values for this selection." : "Waiting for saved updates.";
    $("plot").title = "";
    $("plotnote").textContent = confidenceMissing[metric] ?? note;
    plotted = [];
    return;
  }
  const xMin = start ? Math.min(...all.map((p) => p.x)) : 0;
  const xMax = Math.max(...all.map((p) => p.x), xMin + 1);
  const ys = all.map((p) => p.y);
  let lo = Math.min(...ys),
    hi = Math.max(...ys);
  const padding = (hi - lo) * 0.08 || Math.max(0.001, Math.abs(hi) * 0.05);
  lo -= padding;
  hi += padding;
  if (ys.every((y) => y >= 0)) lo = Math.max(0, lo);
  const X = (x) => L + ((x - xMin) / (xMax - xMin)) * plotW,
    Y = (y) => T + ((hi - y) / (hi - lo)) * plotH;
  function tick(n, span) {
    if (Math.abs(n) >= 10000 && span > 1000) return (n / 1000).toFixed(1) + "k";
    const digits = Math.max(0, Math.min(8, 1 - Math.floor(Math.log10(span))));
    return String(Number(n.toFixed(digits)));
  }
  let s =
    "<svg role='img' aria-label='" +
    escapeHtml($("measure").selectedOptions[0].text + " by iteration") +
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
  const ticks = Math.min(w < 500 ? 3 : 5, xMax - xMin);
  for (let j = 0; j <= ticks; j++) {
    const raw = xMin + ((xMax - xMin) * j) / ticks,
      v = Math.round(raw);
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
    "Iteration" +
    "</text>";
  if (lo <= 0 && hi >= 0) s += line(L, Y(0), w - R, Y(0), "#8d9f98", "3 4");
  plotted = [];
  for (const { arm, label, points: path, dashed } of series) {
    let points = "",
      pen = false;
    for (const [index, p] of path.entries()) {
      if (!Number.isFinite(p.y)) {
        pen = false;
        continue;
      }
      points += (pen ? "L" : "M") + X(p.x).toFixed(2) + "," + Y(p.y).toFixed(2) + " ";
      if (!pen && !Number.isFinite(path[index + 1]?.y)) {
        s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="2.5" fill="${colors[arm]}"/>`;
      }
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
  const summaries = visible.map(arm => {
    const row = r.rows[arm][iteration - 1];
    const value = iteration ? row?.[metric] : graphFounder(r, arm, metric);
    const invalid = (r.pair || metric === "argmaxLoss") && row?.argmaxValid === false;
    return armLabel(arm) + " · " + (value == null ? "score unavailable" : fmt(value, 4))
      + (invalid ? " (invalid decode)" : "");
  });
  $("plotnote").textContent = note + " Update " + iteration + " · " + summaries.join(" | ");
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
  if (r.pair) {
    const n = Math.min(...arms.map(a => r.rows[a].length));
    $("takeaway").textContent = n ? "At shared update " + n + ", SGD minus Newton loss is " +
      signed(r.rows.gradient[n-1].loss - r.rows.hessian[n-1].loss) + ". Positive favors Newton."
      : "Waiting for a shared update.";
    $("metrics").innerHTML = table(["Method", "Job", "Probe batch", "Valid updates", "Accepted", "Best relaxed loss at valid update"],
      arms.map(a => {
        const history = r.rows[a], valid = history.filter(x => x.valid);
        return [armLabel(a), escapeHtml(r.pair[a].job ?? "—"), a === "hessian" ? r.pair[a].width : "—",
          valid.length + " / " + history.length, history.length && history[0].accepted != null
            ? history.filter(x => x.accepted).length : "—", valid.length ? fmt(Math.min(...valid.map(x => x.loss)), 5) : "—"];
      }));
    const validation = r.source.validation?.soft;
    $("budget").textContent = r.kind === "dock"
      ? "The loss chart shows raw Protenix. The Vina chart shows fresh docking only. " +
        (r.source.policy === "control" ? "Protenix-only control. " :
          "Adaptive weights for updates 1–10. Locked Protenix / proxy weights from 11 · " +
          (r.source.locked?.map(small).join(" / ") ?? "pending") + ". ") +
        (validation ? "Held-out soft proxy MAE " + fmt(validation.mae,3) + " kcal/mol, median baseline " +
          fmt(validation.baseline_mae,3) + ", Spearman " + fmt(validation.spearman,3) + "." : "Validation pending.")
      : r.kind === "joint"
      ? "Weights are fixed per seed. The starting Nesso‑1 to Protenix gradient norm ratio is 2.5. Compare joint losses within a seed."
      : r.kind === "blend" ? "Both policies share updates 1–30. Compare valid argmax scores as the blend weight changes."
      : "The chart reports unscaled Nesso‑1 affinity loss. Validity refers to the decoded molecule. A relaxed loss is not a discrete affinity measurement.";
    return;
  }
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
    ", and all scored trials. Each completed trial ladder counts as one attempted update." +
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
  if (r.pair) {
    $("inspectTitle").textContent = "Selected update · " + iteration;
    $("localInfo").textContent = "";
    const extra = r.kind === "dock" ? ["Hard Protenix", "Soft Vina proxy", "Hard Vina proxy", "Docked Vina",
      "Input norm ratio V/P", "Input gradient cosine", "Proxy weight"]
      : r.kind === "joint" ? ["Protenix", "Nesso‑1", "Weighted norm ratio"]
      : r.kind === "blend" ? ["Argmax", "Original soft", "Hard fraction"] : [];
    const flag = x => x == null ? "—" : x ? "Yes" : "No";
    $("ladder").innerHTML = table(["Method", "Relaxed loss", "Valid", "Accepted", "Clipped", ...extra],
      arms.map(a => {
        const x = iteration ? r.rows[a][iteration-1] : r.initial[a];
        return [armLabel(a), fmt(x?.loss, 5), flag(x?.valid), flag(x?.accepted), flag(x?.clipped),
          ...extra.map((_, i) => fmt(x?.extra?.[i], 5))];
      }));
    return;
  }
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
  $("windowSize").value = "0";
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
$("measure").onchange = () => {
  if (!data.portable && location.protocol === "http:") {
    const url = new URL(location.href);
    url.searchParams.set("measure", $("measure").value);
    history.replaceState(null, "", url);
  }
  chart();
};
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
  ["8796", "8797", "8798", "8799"].includes(location.port);
if (live) {
  $("refresh").onclick = async () => {
    if (["8796", "8797"].includes(location.port)) {
      const currentViewer = new URL(location.href);
      currentViewer.port = "8798";
      location.assign(currentViewer);
      return;
    }
    $("refresh").disabled = true;
    $("syncmsg").textContent = "Reading committed DTU records…";
    try {
      const resp = await fetch("/refresh", { method: "POST", headers: { "X-Mosaic-Refresh": "1" } });
      if (!resp.ok) throw new Error(await resp.text());
      location.reload();
    } catch (e) {
      $("syncmsg").textContent = "Refresh failed. " + e.message;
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
    const comparisons = [[rank16, rank16Key, "hessian", "Rank-16 block Krylov"],
      [runs.backtrack60, "backtrack60", "hessian", "Full damped Newton"],
      [runs.backtrack60, "backtrack60", "gradient", "SGD reference"]];
    if (directSgd) comparisons.splice(2, 0, [directSgd, rank16Key, "gradient", "SGD (matched A100 scorer)"]);
    const shared = Math.min(...comparisons.map(([run, , arm]) => run.rows[arm].length));
    $("blockComparison").hidden = false;
    $("blockLosses").innerHTML = table(["Method", "GPU", "Progress", "Relaxed loss at update " + shared],
      comparisons.map(([run, key, arm, label]) => {
        const atShared = shared ? run.rows[arm][shared - 1].loss : run.founder;
        return [runLink(key, label), escapeHtml(run.hardware ?? run.gpu_family ?? "—"), statusLabel(run) + " · " + run.n + " / " + run.target,
          fmt(atShared, 5)];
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

const comparisonTarget = 100;

function computePlot(runs, selected) {
  const series = runs.filter(run => run.settings).map(run => ({
    run, points: [[0, run.settings.founder_loss], ...run.points],
  }));
  if (!series.length) return '<p class="note">Waiting for the first saved scores.</p>';
  const scores = series.flatMap(s => s.points.map(point => point[1]));
  const bottom = Math.min(...scores), top = Math.max(...scores);
  const pad = .08 * (top - bottom) || .01;
  const low = bottom - pad, high = top + pad;
  const x = update => 70 + 464 * update / comparisonTarget;
  const y = loss => 220 - 198 * (loss - low) / (high - low);
  const grid = [0, 25, 50, 75, 100].map(update => {
    const px = x(update);
    return `<path d="M${px} 22 V220" stroke="#e0e7e3"/><text x="${px}" y="241" text-anchor="middle">${update}</text>`;
  }).join("") + Array.from({length: 5}, (_, i) => {
    const score = low + i * (high - low) / 4;
    const py = y(score);
    return `<path d="M70 ${py} H534" stroke="#e0e7e3"/><text x="63" y="${py + 4}" text-anchor="end">${fmt(score, 3)}</text>`;
  }).join("");
  const curves = series.map(({run, points}) => {
    const color = computeColors[run.method];
    const [last, loss] = points.at(-1);
    let segments = `M${x(0)} ${y(points[0][1])}`;
    for (const [update, value] of points.slice(1)) segments += ` L${x(update)} ${y(value)}`;
    const selectedPoint = points[selected];
    return `<path d="${segments}" fill="none" stroke="${color}" stroke-width="2"/>
      <circle cx="${x(last)}" cy="${y(loss)}" r="2" fill="${color}"><title>${computeLabel(run)}, update ${last}, loss ${fmt(loss, 5)}</title></circle>
      ${selectedPoint ? `<circle cx="${x(selected)}" cy="${y(selectedPoint[1])}" r="4" fill="${color}"/>` : ""}`;
  }).join("");
  return `<svg viewBox="0 0 550 270" role="img" aria-label="Relaxed loss by attempted update">
    ${grid}<path d="M${x(selected)} 22 V220" stroke="#62716a" stroke-dasharray="3 4"/>${curves}
    <text x="302" y="263" text-anchor="middle">Attempted update</text>
    <text x="-121" y="13" text-anchor="middle" transform="rotate(-90)">Relaxed loss</text></svg>`;
}

function renderComputeBenchmarks() {
  const dataSet = data.computeBenchmarks;
  if (!dataSet || !Object.keys(dataSet.timed).length) return;
  $("optimizer-updates").hidden = false;
  const status = run => run.outcome ?? statusLabel({ n: run.status === "DONE" ? 1 : 0, target: 1, scheduler: run.status });
  for (const [name, archived] of Object.entries(dataSet.timed)) {
    const runs = archived.map(old => {
      const fresh = old.replacement;
      const useFresh = fresh?.points.length > 0 && fresh.points.length >= Math.min(comparisonTarget, old.points.length);
      const source = useFresh ? fresh : old;
      return {...source, points: source.points.slice(0, comparisonTarget),
        origin: useFresh ? "100-update run" : "Archived run", fresh};
    });
    const lengths = runs.map(run => run.points.length).filter(n => n > 0);
    const shared = lengths.length ? Math.min(...lengths) : 0;
    const section = document.createElement("article");
    section.innerHTML = `<h3>${name === "nesso" ? "Nesso‑1 affinity loss" : "Protenix relaxed contact loss"}</h3>
      <label>Compare at update <select>${Array.from({length: comparisonTarget + 1}, (_, i) =>
        `<option value="${i}" ${i === shared ? "selected" : ""}>${i}${i === shared && lengths.length ? " · latest shared" : ""}</option>`).join("")}</select></label>
      <div class="comparisonChart"></div><div class="tablescroll"><table></table></div>`;
    const selector = section.querySelector("select");
    const render = () => {
      const selected = Number(selector.value);
      section.querySelector(".comparisonChart").innerHTML = computePlot(runs, selected);
      section.querySelector("table").innerHTML = table(
        ["Method", "Loss at " + selected, "Updates shown", "Trajectory", "100-update run"],
        runs.map(run => {
          const loss = selected === 0 ? run.settings?.founder_loss : run.points[selected - 1]?.[1];
          const gpu = run.settings?.hardware?.split(",")[0];
          const trajectory = run.points.length || run.settings ? run.origin + (gpu ? " · " + gpu : "") : status(run);
          const progress = run.fresh ? status(run.fresh) + " · " + run.fresh.points.length + "/100 · " + run.fresh.queued_gpu
            : run.points.length === comparisonTarget ? "100 saved" : "—";
          return [`<span style="color:${computeColors[run.method]}">${computeLabel(run)}</span>`, fmt(loss, 5),
            run.points.length, escapeHtml(trajectory), escapeHtml(progress)];
        }));
    };
    selector.addEventListener("change", render);
    render();
    $("computePlots").append(section);
  }
  const pairs = Object.entries(dataSet.replicationPairs ?? {});
  if (pairs.length) {
    $("nessoPairs").hidden = false;
    const shared = ({newton, sgd}) => Math.min(newton.points.length, sgd.points.length);
    const progress = run => `${status(run)} · ${run.points.length}/100`;
    $("nessoPairResults").innerHTML = table(
      ["Seed", "Rank-16 probes", "Newton progress", "SGD progress", "Shared update", "Newton loss", "SGD loss", "Gap"],
      pairs.map(([seed, pair]) => {
        const {newton, sgd} = pair, count = shared(pair);
        const a = newton.points[count - 1]?.[1], b = sgd.points[count - 1]?.[1];
        const probes = (newton.width === 1 ? "Serial" : "Batch " + newton.width) +
          (newton.serial_retry ? " after batch OOM" : "") + " · " +
          (newton.settings?.hardware?.split(",")[0] ?? newton.queued_gpu);
        return [seed, escapeHtml(probes), progress(newton), progress(sgd), count || "—",
          fmt(a, 5) + (newton.points[count-1]?.[2] === false ? " (invalid)" : ""),
          fmt(b, 5) + (sgd.points[count-1]?.[2] === false ? " (invalid)" : ""), count ? signed(b - a) : "—"];
      }));
    const select = $("nessoPairSeed");
    select.innerHTML = pairs.map(([seed]) => `<option value="${seed}">${seed}</option>`).join("");
    const plot = () => {
      const pair = dataSet.replicationPairs[select.value];
      $("nessoPairChart").innerHTML = computePlot([pair.newton, pair.sgd], shared(pair));
    };
    select.addEventListener("change", plot);
    plot();
  }
  const joint = dataSet.jointPairs ?? {};
  if (Object.keys(joint).length) {
    $("jointPairs").hidden = false;
    const seedSelect = $("jointSeed"), stepSelect = $("jointUpdate");
    seedSelect.innerHTML = Object.keys(joint).map(seed => `<option>${seed}</option>`).join("");
    stepSelect.innerHTML = Array.from({length: 101}, (_, i) => `<option>${i}</option>`).join("");
    const render = () => {
      const pair = joint[seedSelect.value], arms = [pair.rank16, pair.sgd], at = Number(stepSelect.value);
      $("jointChart").innerHTML = computePlot(arms, at);
      $("jointResults").innerHTML = table(["Method", "Updates", "Joint loss", "Protenix loss", "Nesso‑1 loss",
        "Nesso‑1 / Protenix gradient norm"], arms.map(arm => {
        const f = arm.settings?.founder_metrics;
        const row = at ? arm.points[at - 1] : [0, arm.settings?.founder_loss, null, f?.protenix_loss,
          f?.nesso_loss, f?.weighted_nesso_to_protenix];
        return [computeLabel(arm), arm.points.length + "/100", fmt(row?.[1], 5), fmt(row?.[3], 5),
          fmt(row?.[4], 5), fmt(row?.[5], 3)];
      }));
      $("jointStatus").textContent = status({status: pair.status}) + " · " + pair.gpu +
        ". The ratio at the latest point becomes available when its gradient is measured.";
    };
    const chooseSeed = () => {
      const pair = joint[seedSelect.value];
      stepSelect.value = String(Math.min(pair.sgd.points.length, pair.rank16.points.length));
      render();
    };
    seedSelect.addEventListener("change", chooseSeed);
    stepSelect.addEventListener("change", render);
    chooseSeed();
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
  const size = Math.max(...Object.values(frames).map(x => x.length));
  const hasFrames = size > 0;
  $("moleculePair").hidden = !hasFrames;
  $("moleculeScrub").hidden = !hasFrames;
  $("moleculeMode").disabled = !hasFrames;
  if (!hasFrames) {
    $("moleculeNote").textContent = "Waiting for the first saved molecule from this run.";
    return;
  }
  const i = iteration;
  moleculeSlider.value = moleculeSteps.indexOf(i);
  $("moleculeIndex").textContent = i + " / " + (size - 1);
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
    const [id, loss] = history[i] ?? [];
    const structure = structures[id];
    const img = card.querySelector("img");
    img.hidden = !structure;
    if (!structure) {
      const invalid = current().rows[card.dataset.arm][i-1]?.valid === false;
      card.querySelector(".moleculeCaption").textContent = !history[i] ? "Update unavailable"
        : (invalid ? "Invalid decode" : "Structure unavailable") + " · Relaxed loss " + fmt(loss, 5);
      card.querySelector("code").textContent = "No drawable structure in this snapshot.";
      continue;
    }
    const url = $("molecules").dataset.assets + "/" + structure.image;
    if (img.getAttribute("src") !== url) img.setAttribute("src", url);
    const change = i === 0 ? "Starting molecule" : !history[i-1]?.[0] ? "Valid structure"
      : id === history[i - 1][0] ? "Same structure" : "Structure changed";
    card.querySelector(".moleculeCaption").textContent = change + " · Relaxed loss " + fmt(loss, 5)
      + (structure.reason ? " · Raw graph (" + structure.reason + ")" : "");
    card.querySelector("code").textContent = structure.smiles || "No valid canonical SMILES. The drawing shows the raw decoded graph.";
  }
}

function updateMoleculeSteps() {
  const frames = moleculeStudies[study].arms;
  const onlyChanges = $("moleculeMode").value === "changes";
  const size = Math.max(...Object.values(frames).map(x => x.length));
  moleculeSteps = Array.from({length:size}, (_, i) => i).filter((i) =>
    !onlyChanges || i === 0 || Object.values(frames).some(history => history[i]?.[0] !== history[i - 1]?.[0]));
  moleculeSlider.max = Math.max(0, moleculeSteps.length - 1);
  moleculeSlider.disabled = moleculeSteps.length < 2;
}
const uncapped = data.rateSweep.map((pair) => pair.key).sort((a, b) =>
  runs[b].target - runs[a].target || runs[a].rates.gradient - runs[b].rates.gradient);
const runKeys = Object.keys(data.runs);
function registerPairs(group, kind, objective, name) {
  return Object.entries(data.computeBenchmarks?.[group] ?? {}).filter(([id]) =>
    moleculeStudies[kind + "-" + id]).map(([id, source]) => {
    const key = kind + "-" + id;
    const pair = {hessian: source.newton ?? source.rank16, gradient: source.sgd};
    const initial = {}, rows = {};
    for (const arm of arms) {
      const {settings: s, points, identities} = pair[arm];
      const frames = moleculeStudies[key].arms[arm];
      const point = ([step, loss, valid, ...extra]) => ({
        step, loss, valid, extra, argmaxValid: valid, vina: kind === "dock" ? extra[3] : frames[step]?.[2],
        argmaxLoss: ["blend","dock"].includes(kind) ? extra[0] : null,
        accepted: identities?.[step]?.[1], clipped: identities?.[step]?.[2]
      });
      if (s) {
        const f = s.founder_metrics;
        initial[arm] = point(s.initial_point ?? [0, s.founder_loss, frames[0]?.[0] ? true : null,
          ...(f ? [f.protenix_loss, f.nesso_loss, f.weighted_nesso_to_protenix]
                : kind === "blend" ? [s.founder_hard, s.founder_loss, 0] : [])]);
      }
      rows[arm] = points.map(point);
    }
    const s = pair.hessian.settings ?? pair.gradient.settings;
    const policy = {fixed:" · Soft control", blended:" · Ramp to 80% argmax",
      joint:" · Balanced gradients", control:" · Protenix only"}[source.policy] ?? "";
    runs[key] = {pair, source, kind, objective, initial, rows, krylov_rank:16, target:100,
      title: name + " · Seed " + (source.seed ?? id) + policy, scheduler: source.status,
      n: Math.max(...arms.map(a => rows[a].length)),
      stepLimit: s?.clipping === false ? null : s?.radius ?? s?.trust_radius ?? .5,
      backtracking: s?.backtracking ?? ((s?.backtracking_scales?.length ?? 9) > 1)};
    return key;
  });
}
const runGroups = [
  ["Nesso‑1", registerPairs("replicationPairs", "nesso", "Nesso‑1 affinity loss", "Nesso‑1")],
  ["Protenix + Nesso‑1", registerPairs("jointPairs", "joint", "Weighted joint loss", "Protenix + Nesso‑1")],
  ["Argmax blending", registerPairs("blendPairs", "blend", "Protenix contact loss at scheduled blend", "Protenix")],
  ["Protenix + Vina", registerPairs("vinaPairs", "dock", "Raw Protenix contact loss", "Vina pilot")],
  ["Matched step lengths", ["matched"]],
  ["Backtracking", ["backtrack60", ...runKeys.filter(key =>
    key.startsWith("br60") || runs[key].hessian_proposal in proposalNames)]],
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
const linkedMeasure = new URLSearchParams(location.search).get("measure");
if ([...$("measure").options].some(o => o.value === linkedMeasure)) $("measure").value = linkedMeasure;
const linkedRun = new URLSearchParams(location.search).get("run");
selectRun(runGroups.some(group => group.keys.includes(linkedRun)) ? linkedRun : "matched", false);
