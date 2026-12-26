import { go } from "../app.js";
import { NOTE, api, app, arrow, budgetChoice, countUp, dot, html, invoiceHead, invoiceRows, number, onBudget, percent, total } from "../ui.js";

let counted = false;

export async function load() {
  const d = await api("overview", { run: app.run, budget: app.budget });
  const most = Math.max(...d.concerns.map((c) => c.count), 1);
  const figures = [["Value of those invoices", total(d.total, d.currency), "What they add up to, not a loss"],
    ["Suppliers involved", number(d.suppliers), `Of ${number(d.all_suppliers)} checked`],
    ["Reviewed so far", number(d.reviewed), `${number(d.investigate)} to investigate, ${number(d.reviewed - d.investigate)} dismissed`]];
  return {
    title: "Overview",
    markup: html`<div class="top rise"><div><h1><span class="count-up num">${number(d.listed)}</span> invoices<br>deserve a second look.</h1>
        <p class="lead">They are the riskiest ${percent(app.budget)} of the ${number(d.checked)} invoices checked.</p></div>${budgetChoice()}</div>
      <dl class="figures rise" style="--i: 2">${figures.map(([name, value, text]) => html`<div><dt>${name}</dt><dd>${value}</dd><dd>${text}</dd></div>`)}</dl>
      <span class="note rise" style="--i: 3">${NOTE}</span>
      <section class="section rise" style="--i: 4"><div class="head"><h2>Next to review</h2><a class="link" href="/invoices">See the whole list ${arrow}</a></div>
        ${d.next.length ? html`<div class="scroll"><table class="stack">${invoiceHead}<tbody>${invoiceRows(d.next)}</tbody></table></div>` : html`<p class="lead">Every invoice on this list has been reviewed.</p>`}</section>
      <section class="section rise" style="--i: 6"><div class="head"><h2>Why invoices are on the list</h2></div>
        <div class="bars">${d.concerns.map((c, i) => html`<a href="/invoices?${new URLSearchParams({ concern: c.name })}" style="${dot(c.name)}; --i: ${i}; --share: ${c.count / most}">
          <span class="row"><span class="name">${c.name}</span><span class="num">${number(c.count)}</span></span><span class="track"><span class="fill"></span></span></a>`)}</div>
        <p class="small soft" style="margin-top: .75rem">An invoice can raise more than one concern.</p></section>`,
    after(view) {
      onBudget(view, () => go("/overview", { focus: false }));
      if (!counted) countUp(view.querySelector(".count-up"));
      counted = true;
    },
  };
}
