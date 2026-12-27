import { chooseRun, go, reloadRuns } from "../app.js";
import { api, app, arrow, html, number, percent, post, tick } from "../ui.js";

const STEPS = { prepare: "Preparing the records", rules: "Running the rule checks", iforest: "Looking for unusual patterns", boosting: "Learning from known outcomes",
  combined: "Combining the scores", evaluate: "Measuring the results" };
const circle = html`<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/></svg>`, part = html`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.5a8.5 8.5 0 0 1 8.5 8.5"/></svg>`;

export async function load() {
  const [expected, now] = await Promise.all([api("expected"), api("progress")]);
  return {
    title: "New analysis",
    markup: html`<div class="rise"><h1>New analysis</h1><p class="lead">Add your exported files, check them, then run. Nothing leaves this computer.</p></div><div id="stage"></div>
      <details class="section"><summary>Expected files and columns</summary><div class="scroll"><table><thead><tr><th>File name</th><th>Needed</th><th>Columns</th></tr></thead><tbody>${expected.map((f) =>
        html`<tr><td>${f.name}</td><td>${f.needed ? "Yes" : "Optional"}</td><td class="small soft">${f.columns.join(", ")}</td></tr>`)}</tbody></table></div>
        <p class="small soft" style="margin-top: .75rem">Name each file as shown, ending in .csv or .parquet. Write dates as YYYY-MM-DD. Without labels, the learned-pattern check is skipped.</p></details>`,
    after(view) {
      const stage = view.querySelector("#stage");
      let chosen = [], timer, gone = false, step;

      const ready = (r) => html`<section class="section rise"><div class="head"><h2>${number(r.invoices)} invoices from ${number(r.suppliers)} suppliers</h2></div>
        <ul class="steps">${r.checks.map((c) => html`<li class="${c.runs ? "done" : ""}">${c.runs ? tick : circle}<span><strong>${c.name}.</strong> ${c.help}${c.runs ? "" : " Skipped, because these files have no known outcomes to learn from."}</span></li>`)}</ul>
        <div class="top" style="margin-top: 2rem"><fieldset><legend>How much can you review?</legend><div class="choice" style="margin-top: .375rem">${app.start.budgets.map((b, i, all) =>
          html`<label><input type="radio" name="share" value="${b}" ${i === all.length - 1 ? html`checked` : ""}><span>Top ${percent(b)}</span></label>`)}</div></fieldset>
          <button type="button" class="button" id="begin">Run the analysis ${arrow}</button></div><p class="error" role="alert" hidden></p></section>`;

      function pick(result = null, message = "") {
        stage.innerHTML = html`<div class="drop rise" style="--i: 1"><input type="file" id="files" multiple accept=".csv,.parquet" aria-label="Choose files"><span class="title">Drop your files here</span>
            <span class="soft">or click to choose them. Invoices and suppliers are needed, labels are optional.</span></div>
          <div aria-live="polite">${message ? html`<p class="lead ${result === false ? "error" : ""}">${message}</p>` : ""}
          ${result?.files ? html`<ul class="steps" style="margin-top: 1.5rem">${result.files.map((f) => html`<li class="${f.problem ? "" : "done"}">${f.problem ? html`<span class="flagged">Problem</span>` : tick}
            <span>${f.file} ${f.problem ? html`<span class="error" style="display: block">${f.problem}</span>` : f.note ? html`<span class="soft" style="display: block">${f.note}</span>` : html`<span class="soft num">${number(f.rows)} rows</span>`}</span></li>`)}</ul>
            ${result.problems.map((p) => html`<p class="error" style="margin-top: .75rem">${p}</p>`)}` : ""}</div>${result?.ready ? ready(result.ready) : ""}`;
        const drop = stage.querySelector(".drop"), input = stage.querySelector("input");
        for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, () => drop.classList.add("over"));
        for (const type of ["dragleave", "drop"]) drop.addEventListener(type, () => drop.classList.remove("over"));
        input.addEventListener("change", () => send([...input.files]));
        stage.querySelector("#begin")?.addEventListener("click", begin);
      }

      async function send(files) {
        if (!files.length) return;
        // A file with the same name replaces the earlier one, so a fixed file can simply be added again.
        const names = new Set(files.map((f) => f.name));
        chosen = [...chosen.filter((f) => !names.has(f.name)), ...files];
        pick(null, "Checking the files…");
        stage.querySelector("input").disabled = true;
        const body = new FormData();
        chosen.forEach((f) => body.append("files", f));
        try {
          const result = await api("upload", {}, { method: "POST", body });
          if (!gone) pick(result);
          // A skipped file isn't used, so it is not sent again with the next upload.
          chosen = chosen.filter((f) => !result.files.some((r) => r.file === f.name && r.note));
        } catch (error) { if (!gone) { chosen = []; pick(false, error.message); } }
      }

      async function begin() {
        const button = stage.querySelector("#begin");
        button.disabled = true;
        try { running(await post("analyse", { budget: Number(stage.querySelector("[name=share]:checked").value) })); }
        catch (error) { const p = stage.querySelector("[role=alert]"); p.textContent = error.message; p.hidden = false; button.disabled = false; }
      }

      function running(job) {
        const at = job.steps.indexOf(job.step), over = job.state === "finished";
        if (step !== `${job.state} ${job.step}`) {
          const first = step === undefined;
          step = `${job.state} ${job.step}`;
          stage.innerHTML = html`<section class="section ${first ? "rise" : ""}"><div class="head"><h2 aria-live="polite">${over ? "Your results are ready" : job.state === "failed" ? "The analysis didn’t finish" : `Checking ${number(job.invoices)} invoices`}</h2></div>
            <ol class="steps">${job.steps.map((s, i) => html`<li class="${over || i < at ? "done" : i === at && job.state === "running" ? "now" : ""}">${over || i < at ? tick : i === at && job.state === "running" ? part : circle}<span>${STEPS[s]}</span></li>`)}</ol>
            ${over ? html`<p style="margin-top: 2rem"><button type="button" class="button" id="open">See the results ${arrow}</button> <button type="button" class="link" id="again" style="margin-left: 1.5rem">Start another analysis</button></p>`
              : job.state === "failed" ? html`<p class="lead">Nothing was saved to your results. There may be too few invoices or known outcomes to analyse.</p><p class="small soft">${job.error}</p><p style="margin-top: 1.5rem"><button type="button" class="button" id="again">Try again</button></p>`
              : html`<p class="lead">300,000 invoices take a few minutes. You can keep using the rest of the app, a little slower than usual.</p>`}</section>`;
          stage.querySelector("#again")?.addEventListener("click", () => pick(job.ready ? { files: [], problems: [], ready: job.ready } : null));
          stage.querySelector("#open")?.addEventListener("click", async () => {
            await reloadRuns(); chooseRun(job.run_id);
            app.budget = job.budget; localStorage.setItem("budget", job.budget);
            go("/overview");
          });
        }
        if (job.state === "running") timer = setTimeout(async () => { try { const next = await api("progress"); if (!gone) running(next); } catch (error) { if (!gone) pick(false, error.message); } }, 700);
      }

      if (now.state === "idle") pick(now.ready ? { files: [], problems: [], ready: now.ready } : null); else running(now);
      return () => { gone = true; clearTimeout(timer); };
    },
  };
}
