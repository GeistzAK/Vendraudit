// Small helpers every screen uses.

class Safe { constructor(text) { this.text = text; } toString() { return this.text; } }
const escape = (v) => String(v).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const piece = (v) => Array.isArray(v) ? v.map(piece).join("") : v instanceof Safe ? v.text : v === null || v === undefined || v === false ? "" : escape(v);

/** Builds markup. Every value is escaped, so text from the files can never act as code. */
export const html = (parts, ...values) => new Safe(parts.reduce((all, part, i) => all + piece(values[i - 1]) + part));

export const app = { start: null, run: null, budget: null };
export const calm = matchMedia("(prefers-reduced-motion: reduce)");

export const number = (v, digits = 0) => v === null ? "" : v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
export const money = (v, currency) => `${currency ? currency + "\u00a0" : ""}${number(v, 2)}`;
export const points = (v) => number(v * 100, 1);
export const percent = (v) => `${Math.round(v * 100)}%`;
/** Keeps "R 1,000.00" on one line. */
export const reasonText = (text) => text.replace(/\bR (?=\d)/g, "R\u00a0");
export const day = (iso) => iso ? new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "No date";
export function total(v, currency) {
  if (v === null) return "Several currencies";
  const [size, word] = v >= 1e9 ? [1e9, " billion"] : v >= 1e6 ? [1e6, " million"] : [1, ""];
  return `${currency ? currency + "\u00a0" : ""}${number(v / size, word ? 1 : 0)}${word}`;
}

const DOTS = { "Duplicate or split invoice": "duplicate", "Unusually high amount": "high", "Blacklisted supplier": "blacklisted" };
export const dot = (concern) => `--dot: var(--${DOTS[concern] ?? "pattern"})`;
export const tags = (concerns) => html`<span class="tags">${concerns.map((c) => html`<span class="tag" style="${dot(c)}">${c}</span>`)}</span>`;
export const NOTE = "Flags show risk for review. They do not prove fraud.";
export const arrow = html`<span class="arrow" aria-hidden="true">→</span>`;
export const tick = html`<svg class="tick" viewBox="0 0 24 24" aria-hidden="true"><path pathLength="1" d="M5 12.5 10 17.5 19.5 7"/></svg>`;

/** The logo: a V that is also a tick, finished with the auditor's pencil. The browser tab uses the same shapes in icon.svg. */
export const mark = html`<svg class="mark" viewBox="58 30 161 151" aria-hidden="true"><path d="M62 100L80 94q8-2 12 5L111 135L120 123L133 153L117 178q-2 3-6 3h-8q-4 0-6-4L59 107q-2-5 3-7z"/>
  <path class="stroke" d="M120 124C142 84 176 52 213 31q6-2 5 4C186 70 156 108 133 153z"/></svg>`;

/** Asks the server. Throws an Error with a message that can be shown as it is. */
export async function api(path, params = {}, options) {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) for (const v of [value].flat()) if (v !== null && v !== undefined && v !== "") query.append(key, v);
  let answer;
  try { answer = await fetch(`/api/${path}${query.size ? `?${query}` : ""}`, options); }
  catch { throw new Error("Vendraudit is not running. Start it again, then reload this page."); }
  const body = await answer.json().catch(() => ({}));
  if (!answer.ok) throw Object.assign(new Error(body.error || "Something went wrong. The details are in the window where Vendraudit was started."), { status: answer.status });
  return body;
}
export const post = (path, body) => api(path, {}, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** The list length picker, shared by the overview and the lists. */
export const budgetChoice = () => html`<fieldset><legend class="soft">Show the riskiest</legend><div class="choice" data-budget>${app.start.budgets.map((b) =>
  html`<label><input type="radio" name="budget" value="${b}" ${b === app.budget ? html`checked` : ""}><span>${percent(b)}</span></label>`)}</div></fieldset>`;
export function onBudget(root, then) {
  root.querySelector("[data-budget]").addEventListener("change", (e) => { app.budget = Number(e.target.value); localStorage.setItem("budget", app.budget); then(); });
}

/** Counts up to the number already in the element. The real value is always restored. */
export function countUp(element) {
  const text = element.textContent, end = Number(text.replace(/,/g, ""));
  if (calm.matches || document.hidden || !end) return;
  const began = performance.now(), length = 900;
  element.style.minWidth = `${element.offsetWidth}px`;
  const frame = (now) => {
    const t = Math.min(1, (now - began) / length);
    element.textContent = t < 1 ? number(Math.round(end * (1 - (1 - t) ** 4))) : text;
    if (t < 1) requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
  setTimeout(() => { element.textContent = text; }, length + 100);
}

/** One table of invoices, used on every screen that lists them. `query` keeps the list's filters in each link. */
export function invoiceRows(rows, query = "") {
  return rows.map((r, i) => html`<tr class="open rise" style="--i: ${Math.min(i, 10)}">
    <td class="rank num soft">${number(r.rank)}</td>
    <td><a href="/invoice/${encodeURIComponent(r.id)}${query}">${r.id}</a><span class="sub">${day(r.date)}</span></td>
    <td class="wide"><span class="why">${reasonText(r.reason)}</span>${tags(r.concerns)}</td>
    <td class="right num">${money(r.amount, r.currency)}</td>
    <td class="score right num">${points(r.score)}</td>
    <td class="state right small ${r.status === "Not reviewed" ? "soft" : "status-on"}">${r.status}</td></tr>`);
}
export const invoiceHead = html`<thead><tr><th>Rank</th><th>Invoice</th><th>Main reason</th><th class="right">Amount</th><th class="right">Risk score</th><th class="right">Status</th></tr></thead>`;
