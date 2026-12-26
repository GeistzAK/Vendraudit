// A supplier's invoices by date and amount, with the ones that matter ringed in pencil.
import { day, html, money, number } from "./ui.js";

const tip = document.getElementById("tip");
/** A slightly uneven loop that overshoots its start, like a pencil. */
export const loop = (x, y, rx, ry) => `M${x + rx * .55} ${y - ry * .95} C${x - rx * .5} ${y - ry * 1.35} ${x - rx * 1.25} ${y - ry * .45} ${x - rx} ${y + ry * .25} `
  + `C${x - rx * .7} ${y + ry * 1.2} ${x + rx * .75} ${y + ry * 1.2} ${x + rx * 1.02} ${y + ry * .1} C${x + rx * 1.1} ${y - ry * .7} ${x + rx * .3} ${y - ry * 1.15} ${x - rx * .3} ${y - ry * 1.02}`;

function niceStep(max, count) {
  const rough = max / count, power = 10 ** Math.floor(Math.log10(rough));
  return [1, 2, 2.5, 5, 10].find((m) => m * power >= rough) * power;
}

export function drawChart(box, item, open) {
  const list = item.points.filter((p) => p.date && p.amount !== null).map((p) => ({ ...p, time: Date.parse(p.date) }));
  if (!list.length) { box.textContent = "There are no dated amounts to show."; return () => {}; }
  // Drawn in this order, so what matters ends up on top.
  list.sort((a, b) => (a.marked - b.marked) || (a.named - b.named));
  const times = list.map((p) => p.time), first = Math.min(...times), last = Math.max(...times);
  const top = Math.max(...list.map((p) => p.amount), 1), step = niceStep(top * 1.08, 4), ceiling = Math.ceil(top * 1.08 / step) * step;
  let placed = [];

  function draw(animate) {
    const width = Math.max(box.clientWidth, 280), height = 320, left = 62, right = 26, up = 18, down = 32;
    const x = (t) => left + (last === first ? .5 : (t - first) / (last - first)) * (width - left - right);
    const y = (a) => up + (1 - a / ceiling) * (height - up - down);
    placed = list.map((p) => ({ ...p, x: x(p.time), y: y(p.amount) }));
    const lines = Array.from({ length: Math.round(ceiling / step) + 1 }, (_, i) => i * step);
    const months = [];
    for (let d = new Date(first); ;) {
      d = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1));
      if (+d > last) break;
      months.push(+d);
    }
    const every = Math.max(1, Math.ceil(months.length / Math.floor(width / 110)));
    const middle = y(item.middle);
    const marks = placed.map((p) => {
      if (p.marked) return html`<circle class="marked" cx="${p.x}" cy="${p.y}" r="5"/><path class="ring" pathLength="1" d="${loop(p.x, p.y, 15, 12)}"/>`;
      if (p.named) return html`<rect class="named" x="${p.x - 5}" y="${p.y - 5}" width="10" height="10"/>`;
      return html`<circle class="dot" style="--x: ${((p.x - left) / (width - left - right)).toFixed(3)}" cx="${p.x}" cy="${p.y}" r="3.75"/>`;
    });
    box.classList.toggle("draw", animate);
    box.innerHTML = html`<svg viewBox="0 0 ${width} ${height}" height="${height}" role="img"
      aria-label="Amounts of ${list.length} invoices from this supplier by date. Half are below ${money(item.middle, item.currency)}. The table further down lists invoices with their amounts.">
      ${lines.map((v) => html`<line class="grid" x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/><text x="${left - 10}" y="${y(v) + 4}" text-anchor="end">${number(v)}</text>`)}
      ${months.filter((_, i) => i % every === 0).map((m) => html`<text x="${x(m)}" y="${height - 8}" text-anchor="middle">${new Date(m).toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" })}</text>`)}
      ${marks}<line class="middle" x1="${left}" x2="${width - right}" y1="${middle}" y2="${middle}"/><circle class="hover" r="9" hidden/></svg>`;
  }

  function nearest(event) {
    const area = box.getBoundingClientRect(), px = event.clientX - area.left, py = event.clientY - area.top;
    // On a tie the later one wins, because it is drawn on top.
    const best = placed.reduce((near, p) => { const d = Math.hypot(p.x - px, p.y - py); return d <= near.d ? { p, d } : near; }, { d: 22 });
    return best.p;
  }
  box.onpointermove = (event) => {
    const p = nearest(event), ring = box.querySelector(".hover");
    ring?.toggleAttribute("hidden", !p);
    tip.hidden = !p;
    box.style.cursor = p && p.id !== item.id ? "pointer" : "";
    if (!p) return;
    ring.setAttribute("cx", p.x); ring.setAttribute("cy", p.y);
    tip.textContent = `${p.id}\n${day(p.date)}\n${money(p.amount, item.currency)}`;
    const side = event.clientX + tip.offsetWidth + 24 > innerWidth ? -tip.offsetWidth - 14 : 14;
    tip.style.transform = `translate(${event.clientX + side}px, ${event.clientY + 14}px)`;
  };
  const leave = () => { tip.hidden = true; box.querySelector(".hover")?.toggleAttribute("hidden", true); };
  box.onpointerleave = leave;
  box.onclick = (event) => { const p = nearest(event); if (p && p.id !== item.id) { leave(); open(p.id); } };

  draw(true);
  let width = box.clientWidth;
  const watch = new ResizeObserver(() => { if (box.clientWidth !== width) { width = box.clientWidth; draw(false); } });
  watch.observe(box);
  return () => { watch.disconnect(); leave(); };
}
