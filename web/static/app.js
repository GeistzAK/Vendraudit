// Moves between screens. Data is fetched first and the old screen stays until the new one is ready, so nothing flashes or jumps.
import { api, app, html, mark } from "./ui.js";
import * as intro from "./screens/intro.js";
import * as overview from "./screens/overview.js";
import * as list from "./screens/list.js";
import * as item from "./screens/item.js";
import * as analysis from "./screens/analysis.js";
import * as evaluation from "./screens/evaluation.js";

const view = document.getElementById("view"), masthead = document.getElementById("masthead"), busy = document.getElementById("busy");
const ROUTES = [
  [/^\/$/, intro], [/^\/overview$/, overview], [/^\/(invoice|supplier)s$/, list], [/^\/(invoice|supplier)\/(.+)$/, item],
  [/^\/analysis$/, analysis], [/^\/evaluation$/, evaluation],
];
const LINKS = [["/overview", "Overview"], ["/invoices", "Invoices"], ["/suppliers", "Suppliers"], ["/analysis", "New analysis"], ["/evaluation", "Evaluation"]];
let leave = () => {}, turn = 0, shown = null;
/** The list last looked at: how many rows were loaded and how far it was scrolled. */
export const memory = { url: null, rows: 0, scroll: 0 };

function drawMasthead(path) {
  masthead.hidden = path === "/";
  const here = path.startsWith("/invoice") ? "/invoices" : path.startsWith("/supplier") ? "/suppliers" : path;
  masthead.innerHTML = html`<div class="bar"><a class="brand" href="/">${mark}Vendraudit</a>
    <nav aria-label="Main">${LINKS.map(([to, name]) => html`<a href="${to}" ${to === here ? html`aria-current="page"` : ""}>${name}</a>`)}</nav>
    ${app.start.runs.length ? html`<div class="results"><label class="soft" for="run">Results</label><select id="run">${app.start.runs.map((r) =>
      html`<option value="${r.id}" ${r.id === app.run ? html`selected` : ""}>${r.title}</option>`)}</select></div>` : ""}</div>`;
  // On a phone the menu scrolls sideways, so bring the current screen into it.
  const current = masthead.querySelector("[aria-current]");
  if (current) current.parentElement.scrollLeft = current.offsetLeft - 40;
  masthead.querySelector("#run")?.addEventListener("change", (event) => {
    chooseRun(event.target.value);
    // One record belongs to its own results, so go back to its list.
    go(here === path ? path : here);
  });
}

export function chooseRun(id) {
  const run = app.start.runs.find((r) => r.id === id) ?? app.start.runs[0];
  app.run = run?.id ?? null;
  if (app.run) localStorage.setItem("run", app.run);
}
export async function reloadRuns() { app.start = await api("start"); }

/** Show an address. `push` adds it to the browser's history. */
export async function go(to, { push = true, focus = true } = {}) {
  const url = new URL(to, location.origin), mine = ++turn;
  const [match, screen] = ROUTES.map(([pattern, s]) => [url.pathname.match(pattern), s]).find(([m]) => m) ?? [[], null];
  if (shown?.pathname.match(/^\/(invoice|supplier)s$/)) Object.assign(memory, { url: shown.pathname + shown.search, scroll: scrollY });
  busy.className = "on";
  let ready;
  try {
    if (!screen) throw new Error("There is no page at this address.");
    const needsResults = ![intro, analysis].includes(screen);
    ready = needsResults && !app.run ? { title: "No results yet", markup: empty } : await screen.load({ url, match });
  } catch (error) {
    ready = { title: "Something is not right", markup: html`<h1>That didn’t open.</h1><p class="lead">${error.message}</p><p class="section"><a class="button" href="/overview">Go to the overview</a></p>` };
  }
  if (mine !== turn) return;      // a newer click has taken over
  busy.className = "";
  const swap = () => {
    leave(); leave = () => {};
    if (push && url.href !== location.href) history.pushState(null, "", url);
    shown = url;
    document.title = ready.title ? `${ready.title} · Vendraudit` : "Vendraudit";
    drawMasthead(url.pathname);
    view.innerHTML = ready.markup;
    leave = ready.after?.(view) ?? (() => {});
    scrollTo(0, ready.scroll ?? 0);
    const heading = view.querySelector("h1");
    if (focus && heading) { heading.tabIndex = -1; heading.focus({ preventScroll: true }); }
  };
  if (document.startViewTransition && !document.hidden && shown) await document.startViewTransition(swap).updateCallbackDone; else swap();
}
const empty = html`<h1>There are no results yet.</h1><p class="lead">Add your invoice and supplier files and run an analysis to start.</p>
  <p class="section"><a class="button" href="/analysis">Start an analysis</a></p>`;

/** Change the address without moving, for filters. */
export function replaceUrl(url) { history.replaceState(null, "", url); shown = new URL(url, location.origin); }

document.addEventListener("click", (event) => {
  if (event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const link = event.target.closest("a[href]") ?? (getSelection().isCollapsed ? event.target.closest("tr.open")?.querySelector("a") : null);
  if (!link || link.origin !== location.origin || link.hasAttribute("download") || link.getAttribute("href").startsWith("#") || link.closest("[aria-disabled=true]")) return;
  event.preventDefault();
  go(link.href);
});
addEventListener("popstate", () => { if (location.href !== shown?.href) go(location.href, { push: false }); });
history.scrollRestoration = "manual";

try {
  await reloadRuns();
  chooseRun(localStorage.getItem("run"));
  const kept = Number(localStorage.getItem("budget"));
  app.budget = app.start.budgets.includes(kept) ? kept : app.start.runs.find((r) => r.id === app.run)?.budget ?? app.start.budgets.at(-1);
  await go(location.href, { push: false, focus: false });
} catch (error) {
  view.innerHTML = html`<h1>Vendraudit didn’t start.</h1><p class="lead">${error.message}</p>`;
}
