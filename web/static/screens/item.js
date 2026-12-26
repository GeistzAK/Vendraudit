import { go } from "../app.js";
import { drawChart } from "../chart.js";
import { NOTE, api, app, arrow, day, html, invoiceHead, invoiceRows, money, number, points, post, reasonText, tags, tick } from "../ui.js";

const words = (text) => { const t = text.replace(/_/g, " "); return t[0].toUpperCase() + t.slice(1); };

export async function load({ url, match }) {
  const invoice = match[1] === "invoice", entity = invoice ? "invoice" : "vendor", id = decodeURIComponent(match[2]);
  const query = new URLSearchParams(url.search), word = invoice ? "invoice" : "supplier", list = `/${word}s${url.search}`;
  const fetchItem = () => api("item", { run: app.run, entity, id, budget: app.budget, concern: query.getAll("concern"), check: query.getAll("check"),
    status: query.get("status"), q: query.get("q"), least: query.get("least") });
  let d = await fetchItem();
  const link = (other) => `/${word}/${encodeURIComponent(other)}${url.search}`;

  // "Amount is 5.6 times ... (R 1 against R 2)" reads better as a headline and a line below it.
  const parts = d.reason.match(/^(.*?) \(([^()]*)\)(.*)$/) ?? [null, d.reason, "", ""];
  const flagged = d.checks.filter((c) => c.flagged), quiet = d.checks.filter((c) => !c.flagged);
  const reasons = (list) => html`<ul>${list.map((r) => html`<li>${reasonText(r)}</li>`)}</ul>`;
  const step = (name, to, before) => html`<a class="button plain" ${to ? html`href="${link(to)}"` : html`aria-disabled="true"`}>${before ? html`<span aria-hidden="true">←</span> ` : ""}${name}${before ? "" : html` <span aria-hidden="true">→</span>`}</a>`;
  const status = () => html`<dd class="${d.status === "Not reviewed" ? "" : "status-on"}">${d.status}</dd>`;

  const form = () => html`<h2>Your decision</h2><form novalidate style="margin-top: 1rem">
    <div class="field"><label for="reviewer">Your name</label><input type="text" id="reviewer" autocomplete="name" value="${localStorage.getItem("reviewer") ?? ""}"></div>
    <fieldset><legend>Decision</legend><div class="choice">${["investigate", "dismiss"].map((v) => html`<label><input type="radio" name="decision" value="${v}"><span>${words(v)}</span></label>`)}</div></fieldset>
    <div class="field" id="why-field" hidden><label for="why">Why dismiss it?</label><select id="why"><option value="">Choose a reason</option>${app.start.dismiss_reasons.map((r) => html`<option value="${r}">${words(r)}</option>`)}</select></div>
    <div class="field"><label for="note">Note (optional)</label><textarea id="note"></textarea></div>
    <p class="error small" role="alert" hidden></p><button class="button">Save decision</button></form>`;
  const saved = () => html`<div class="done"><h2 tabindex="-1" style="display: flex; gap: .625rem; align-items: center">${tick} Saved as ${d.status}</h2>
    ${d.place?.next_waiting ? html`<a class="button" href="${link(d.place.next_waiting)}">Review next ${word} ${arrow}</a>` : html`<a class="button" href="${list}">Back to the list</a>`}
    <button type="button" class="link" data-change style="justify-self: start">Change the decision</button></div>`;
  const history = () => d.history.length ? html`<div class="history"><h3>Earlier decisions</h3><ul>${d.history.map((h) => html`<li><strong>${h.status}</strong>${h.why ? ` (${words(h.why).toLowerCase()})` : ""} by ${h.reviewer},
    ${new Date(h.when).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}${h.note ? html`<br><span class="soft">${h.note}</span>` : ""}</li>`)}</ul></div>` : "";

  return {
    title: `${words(word)} ${d.name}`,
    markup: html`<div class="trail"><a class="link" href="${list}"><span aria-hidden="true">←</span> All ${word}s</a>
        ${d.place ? html`<span class="place soft num">${number(d.place.at)} of ${number(d.place.of)} in your list</span>${step("Previous", d.place.previous, true)}${step("Next", d.place.next)}` : ""}</div>
      <div class="rise record"><span class="kicker">${words(word)} ${d.id}</span><h1>${reasonText(parts[1] + parts[3])}</h1>${parts[2] ? html`<p class="lead num">${reasonText(parts[2])}</p>` : ""}
        <div style="margin-top: 1.25rem">${invoice ? tags(d.concerns) : d.blacklisted ? html`${tags(["Blacklisted supplier"])}<p class="small soft">It is blacklisted in the source data, so the rule checks flag all its invoices.</p>` : ""}</div></div>
      <dl class="figures rise" style="--i: 1"><div><dt>${invoice ? "Amount" : "Total billed"}</dt><dd>${money(d.amount, d.currency)}</dd></div><div><dt>Risk score, out of 100</dt><dd>${points(d.score)}</dd></div>
        <div><dt>Rank</dt><dd>${number(d.rank)} <span class="soft" style="font-size: 1.125rem">of ${number(d.of)}</span></dd></div><div id="status"><dt>Status</dt>${status()}</div></dl>
      <span class="note rise" style="--i: 2">${NOTE}</span>
      <div class="detail"><div>
        <section class="section rise" style="--i: 3"><div class="head"><h2>${invoice ? "Beside this supplier’s other invoices" : "This supplier’s invoices"}</h2></div>
          <figure><div class="chart"></div><figcaption class="small soft"><span class="legend"><span class="tag" style="--dot: var(--pencil)">${invoice ? "This invoice" : "Its riskiest invoices"}</span>
            ${d.points.some((p) => p.named) ? html`<span class="tag square" style="--dot: var(--accent)">Named in a reason</span>` : ""}<span class="tag" style="--dot: var(--other)">Other invoices</span></span>
            <span style="display: block; margin-top: .5rem">Dashed line: half of its ${number(d.points.length)} invoices are below ${money(d.middle, d.currency)}. The checks compare with earlier invoices only, so their usual amount can differ.</span></figcaption></figure></section>
        <section class="section"><div class="head"><h2>Why it is on the list</h2>${invoice ? html`<span class="soft">Flagged by ${flagged.length} of ${d.checks.length} checks</span>` : ""}</div>
          ${invoice ? html`${flagged.map((c) => html`<div class="check"><div class="row"><h3>${c.check}</h3><span><span class="flagged">Flagged</span> <span class="soft num">Score ${points(c.score)}</span></span></div><p class="small soft">${c.help}</p>${reasons(c.reasons)}</div>`)}
            ${flagged.length ? "" : html`<p class="check">No single check flagged it. Its scores are high when taken together.</p>`}
            ${quiet.length ? html`<details ${flagged.length ? "" : html`open`}><summary>Checks that did not flag it (${quiet.length})</summary>${quiet.map((c) => html`<div class="check"><div class="row"><h3>${c.check}</h3><span class="soft num">Score ${points(c.score)}</span></div>
              ${c.reasons.length ? html`<p class="small soft">Below this check’s cut-off. What stood out most:</p>${reasons(c.reasons)}` : html`<p class="small soft">Nothing stood out enough to list.</p>`}</div>`)}</details>` : ""}`
          : html`<p style="margin-top: 1rem">Its score is the average of its riskiest invoices:</p>${d.top.map((r) => html`<div class="check"><div class="row"><h3><a href="/invoice/${encodeURIComponent(r.id)}">${r.id}</a></h3><span class="soft num">${money(r.amount, r.currency)}, score ${points(r.score)}</span></div><p>${reasonText(r.reason)}</p></div>`)}`}</section>
        <section class="section"><div class="head"><h2>Record</h2></div><dl class="fields">${invoice ? html`<dt>Supplier</dt><dd><a href="/supplier/${encodeURIComponent(d.vendor_id)}">${d.vendor_id}</a></dd>` : ""}
          ${d.fields.map(([name, value]) => html`<dt>${name}</dt><dd>${name === "Date" ? day(value) : value ?? "Not recorded"}</dd>`)}</dl></section>
      </div><aside class="decision rise" style="--i: 4" aria-label="Your decision"></aside></div>
      <section class="section"><div class="head"><h2>${invoice ? "Other invoices from this supplier" : "Its riskiest invoices"}</h2></div>
        ${d.others.length ? html`${invoice ? html`<p class="small soft" style="margin-top: .75rem">Any invoice named in a reason comes first, then the closest by date.</p>` : ""}<div class="scroll"><table class="stack">${invoiceHead}<tbody>${invoiceRows(d.others)}</tbody></table></div>` : html`<p class="lead">There are no others.</p>`}</section>`,
    after(view) {
      const panel = view.querySelector(".decision"), stop = drawChart(view.querySelector(".chart"), d, (other) => go(`/invoice/${encodeURIComponent(other)}`));
      const edit = () => { panel.innerHTML = html`${form()}${history()}`; };
      edit();
      panel.addEventListener("click", (e) => { if (e.target.closest("[data-change]")) { edit(); panel.querySelector("input[type=radio]").focus(); } });
      panel.addEventListener("change", (e) => { if (e.target.name === "decision") panel.querySelector("#why-field").hidden = e.target.value !== "dismiss"; });
      panel.addEventListener("submit", async (e) => {
        e.preventDefault();
        const field = (name) => panel.querySelector(`#${name}`), decision = panel.querySelector("[name=decision]:checked")?.value, reviewer = field("reviewer").value.trim();
        const problem = panel.querySelector("[role=alert]"), button = panel.querySelector("button");
        const missing = [["your name", !reviewer, field("reviewer")], ["a decision", !decision, panel.querySelector("[name=decision]")],
          ["a reason for dismissing", decision === "dismiss" && !field("why").value, field("why")]].filter(([, absent]) => absent);
        problem.hidden = !missing.length;
        if (missing.length) { problem.textContent = `Add ${missing.map(([name]) => name).join(" and ")}.`; missing[0][2].focus(); return; }
        button.disabled = true;
        try {
          await post("decision", { run: app.run, entity, id, decision, reviewer, why: decision === "dismiss" ? field("why").value : "", note: field("note").value });
          localStorage.setItem("reviewer", reviewer);
          d = await fetchItem();
          if (!panel.isConnected) return;
          panel.innerHTML = html`${saved()}${history()}`;
          view.querySelector("#status").innerHTML = html`<dt>Status</dt>${status()}`;
          panel.querySelector(".done .button").focus({ preventScroll: true });
        } catch (error) { problem.textContent = error.message; problem.hidden = false; button.disabled = false; }
      });
      return stop;
    },
  };
}
