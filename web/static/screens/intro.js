import { api, arrow, day, html, mark, money } from "../ui.js";
import { loop } from "../chart.js";

const page = (rows) => html`<ul>${rows.map((r) => html`<li><span class="num">${day(r.date)}</span><span>${r.id}</span>
  <span class="amount num">${money(r.amount, r.currency)}${r.marked ? html`<svg class="ringed" viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
    <path class="ring" vector-effect="non-scaling-stroke" pathLength="1" d="${loop(50, 20, 44, 14)}"/></svg>` : ""}</span></li>`)}</ul>
  <figcaption class="note">One supplier’s invoices. One is worth a closer look.</figcaption>`;

export async function load() {
  return {
    title: "", markup: html`<div class="intro"><div>
      <div class="rise">${mark}</div>
      <h1 class="rise">Vendraudit</h1>
      <p class="tagline rise" style="--i: 1">Detect the risk, protect the ledger.</p>
      <p class="soft rise" style="--i: 2">Finds the invoices and suppliers most worth checking, and tells you why. Everything stays on this computer.</p>
      <a class="button rise" style="--i: 4" href="/overview">Open Vendraudit ${arrow}</a></div><div class="beside"></div></div>`,
    // The records can take a few seconds the first time, so the page of figures arrives after the words.
    after(view) {
      api("ledger").then((rows) => {
        const beside = view.querySelector(".beside");
        if (beside && rows.length > 1) beside.innerHTML = html`<figure class="ledger draw rise" style="--i: 3; --wait: 900ms">${page(rows)}</figure>`;
      }, () => {});       // without results the intro is just its words
    },
  };
}
