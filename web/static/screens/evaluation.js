import { api, app, html, number } from "../ui.js";

const cell = (v) => typeof v === "number" ? html`<td class="right num">${number(v, 3)}</td>` : html`<td>${v ?? ""}</td>`;

export async function load() {
  const d = await api("evaluation", { run: app.run });
  return {
    title: "Evaluation",
    markup: html`<div class="rise"><h1>How well do the checks rank?</h1><p class="lead">For the project team. This page uses technical terms.</p>
        <p class="caution"><strong>The labels leak, so these results test the pipeline, not detection ability.</strong> Simple rules reproduce this dataset’s labels almost completely, as the leakage check below shows.</p></div>
      ${d.sets.length ? "" : html`<p class="lead">These results have no evaluation, because their files have no labels or they haven’t been evaluated on this computer.</p>`}
      ${d.sets.map((s) => html`<section class="section rise" style="--i: 2"><div class="head"><h2>${{ val: "Validation set", test: "Test set" }[s.split] ?? s.split}</h2><span class="soft num">${s.records ? `${number(s.records)} invoices` : ""}</span></div>
        <div class="scroll"><table><thead><tr><th>Measure</th>${s.columns.map((c) => html`<th class="right">${c}</th>`)}</tr></thead><tbody>${s.rows.map((r) => html`<tr>${r.map(cell)}</tr>`)}</tbody></table></div>
        ${s.chart ? html`<img class="curves" src="/api/curves?${new URLSearchParams({ run: d.run, split: s.split })}" alt="Precision and recall curves for every detector. The table above has the main figures.">` : ""}
        <p class="small soft" style="margin-top: 1rem">Run ${d.run} · seed ${s.seed ?? "unknown"} · dataset ${s.version ?? "uploaded files"} · code ${s.code || "unknown"}</p></section>`)}
      <section class="section"><div class="head"><h2>Leakage check (E2)</h2></div>${d.leakage ? html`<p style="margin-top: 1rem">Agreed threshold: an F1 of ${d.threshold} or more counts as reproducing the labels. Run on the project’s Kaggle dataset, not on uploaded files.</p>
        <div class="scroll"><table class="small"><thead><tr>${d.leakage.columns.map((c) => html`<th>${c.replace(/_/g, " ")}</th>`)}</tr></thead><tbody>${d.leakage.rows.map((r) => html`<tr>${r.map((v) => html`<td class="num">${typeof v === "number" && !Number.isInteger(v) ? number(v, 3) : v ?? ""}</td>`)}</tr>`)}</tbody></table></div>`
        : html`<p class="lead">The leakage check hasn’t been run. Run: python scripts/run_leakage_check.py</p>`}</section>`,
  };
}
