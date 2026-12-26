import { go, memory, replaceUrl } from "../app.js";
import { NOTE, api, app, budgetChoice, dot, html, invoiceHead, invoiceRows, money, number, onBudget, points, reasonText } from "../ui.js";

const PAGE = 50;
const supplierHead = html`<thead><tr><th>Rank</th><th>Supplier</th><th>Main reason</th><th class="right">Total billed</th><th class="right">Risk score</th><th class="right">Status</th></tr></thead>`;
const supplierRows = (rows, query) => rows.map((r, i) => html`<tr class="open rise" style="--i: ${Math.min(i, 10)}"><td class="rank num soft">${number(r.rank)}</td>
  <td><a href="/supplier/${encodeURIComponent(r.id)}${query}" title="${r.id}">${r.name}</a><span class="sub">${number(r.invoices)} invoices</span></td>
  <td class="wide"><span class="why">${reasonText(r.reason)}</span></td><td class="right num">${money(r.total, r.currency)}</td>
  <td class="score right num">${points(r.score)}</td><td class="state right small ${r.status === "Not reviewed" ? "soft" : "status-on"}">${r.status}</td></tr>`);

export async function load({ url, match }) {
  const invoices = match[1] === "invoice", entity = invoices ? "invoice" : "vendor";
  let query = new URLSearchParams(url.search), newest = 0, timer;
  const ask = (offset = 0) => api("list", { run: app.run, entity, budget: app.budget, offset, concern: query.getAll("concern"), check: query.getAll("check"),
    status: query.get("status"), q: query.get("q"), least: query.get("least") });
  const search = () => query.size ? `?${query}` : "";
  const rowsOf = (d) => (invoices ? invoiceRows : supplierRows)(d.rows, search());

  // Coming back from a record: load as many rows as before, so the same place can be shown.
  const back = memory.url === url.pathname + url.search;
  const pages = await Promise.all(Array.from({ length: back ? Math.max(1, Math.ceil(memory.rows / PAGE)) : 1 }, (_, i) => ask(i * PAGE)));
  let data = pages[0], loaded = pages.flatMap((p) => p.rows).length;


  const chips = () => app.start.concerns.map((c) => html`<button type="button" class="chip" aria-pressed="${query.getAll("concern").includes(c)}" value="${c}">
    <span class="tag" style="${dot(c)}; color: inherit">${c}</span> <span class="soft num small">${number(data.concern_counts[c] ?? 0)}</span></button>`);
  const summary = () => html`<strong>${number(data.found)}</strong> of ${number(data.in_list)} ${invoices ? "invoices" : "suppliers"}, riskiest first. <span class="soft">${number(data.reviewed)} reviewed so far.</span>`;
  const table = (rows) => data.found ? html`<div class="scroll"><table class="stack">${invoices ? invoiceHead : supplierHead}<tbody>${rows}</tbody></table></div>`
    : html`<p class="lead">Nothing matches these filters.</p><button type="button" class="link" data-clear>Clear the filters</button>`;
  const lowest = Math.floor(data.lowest);

  return {
    title: invoices ? "Invoices" : "Suppliers", scroll: back ? memory.scroll : 0,
    markup: html`<div class="top rise"><div><h1>${invoices ? "Invoices to review" : "Suppliers to review"}</h1>
        ${invoices ? "" : html`<p class="lead">Each score is the average of the supplier’s ${app.start.top_invoices} riskiest invoices.</p>`}</div>${budgetChoice()}</div>
      <form class="filters rise" style="--i: 1" role="search">
        ${invoices ? html`<div class="chips" role="group" aria-label="Type of concern">${chips()}</div>` : ""}
        <div class="line"><div><label for="q">Find by ID</label><input id="q" type="search" autocomplete="off" placeholder="${invoices ? "Invoice or supplier" : "Supplier"}" value="${query.get("q") ?? ""}"></div>
          <div><label for="status">Status</label><select id="status"><option value="">All</option>${app.start.statuses.map((s) => html`<option ${s === query.get("status") ? html`selected` : ""}>${s}</option>`)}</select></div>
          ${invoices ? html`<div><label for="check">Flagged by</label><select id="check"><option value="">Any check</option>${app.start.checks.map((c) => html`<option ${c === query.get("check") ? html`selected` : ""}>${c}</option>`)}</select></div>
          <div><label for="least">Lowest risk score: <output class="num">${query.get("least") ?? lowest}</output></label><input id="least" type="range" min="${lowest}" max="99" value="${query.get("least") ?? lowest}"></div>` : ""}</div></form>
      <p class="count" aria-live="polite">${summary()}</p><span class="note">${NOTE}</span>
      <div id="rows">${table(rowsOf({ rows: pages.flatMap((p) => p.rows) }))}</div>
      <div class="more"><button type="button" class="button plain" id="more" ${loaded < data.found ? "" : html`hidden`}>Show 50 more</button></div>
      <p class="section small soft">${invoices ? "Some risks need records that aren’t in this data. A bank account shared by a supplier and an employee needs supplier bank details and employee records. An invoice above its purchase order needs purchase orders. " : ""}<a class="link" href="/api/log" download>Download the review log</a></p>`,
    after(view) {
      const find = (id) => view.querySelector(id), more = find("#more"), form = view.querySelector("form");
      memory.rows = loaded;
      const showMore = () => { more.hidden = loaded >= data.found; memory.rows = loaded; };

      async function refresh() {
        const mine = ++newest;
        replaceUrl(url.pathname + search());
        try {
          const fresh = await ask();
          if (mine !== newest) return;
          data = fresh; loaded = data.rows.length;
          view.querySelector(".count").innerHTML = summary();
          find("#rows").innerHTML = table(rowsOf(data));
        } catch (error) { find("#rows").innerHTML = html`<p class="lead error">${error.message}</p>`; }
        showMore();
      }
      const set = (key, value) => { value ? query.set(key, value) : query.delete(key); };

      onBudget(view, () => go(url.pathname + search(), { focus: false }));
      form.addEventListener("submit", (e) => e.preventDefault());
      view.querySelector(".chips")?.addEventListener("click", (e) => {
        const chip = e.target.closest(".chip");
        if (!chip) return;
        const on = new Set(query.getAll("concern"));
        on.has(chip.value) ? on.delete(chip.value) : on.add(chip.value);
        query.delete("concern"); on.forEach((c) => query.append("concern", c));
        chip.setAttribute("aria-pressed", on.has(chip.value));
        refresh();
      });
      form.addEventListener("input", (e) => {
        const { id, value } = e.target;
        if (id === "least") view.querySelector("output").textContent = value;
        set(id, id === "least" && Number(value) <= lowest ? "" : value.trim());
        clearTimeout(timer);
        timer = setTimeout(refresh, id === "status" || id === "check" ? 0 : 220);
      });
      find("#rows").addEventListener("click", (e) => { if (e.target.closest("[data-clear]")) go(url.pathname); });
      more.addEventListener("click", async () => {
        const mine = newest;
        more.disabled = true;
        try {
          const next = await ask(loaded);
          if (mine !== newest) return;
          view.querySelector("tbody").insertAdjacentHTML("beforeend", String(html`${rowsOf(next)}`));
          loaded += next.rows.length;
        } finally { more.disabled = false; showMore(); }
      });
      return () => { clearTimeout(timer); newest++; };
    },
  };
}
