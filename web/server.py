"""The Vendraudit web app. Run from the repository folder with:  python web/server.py

It answers only this computer, and the pages load nothing from the internet (NFR3).
"""

import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import uvicorn
import yaml
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).parent))
from answers import Answers, NotFound  # noqa: E402

from vendraudit.analysis import analyse, check_files, detectors_for, recognise  # noqa: E402
from vendraudit.data.adapters.kaggle_invoice import FILES, REQUIRED_FILES, read_file  # noqa: E402
from vendraudit.data.schema import DataError  # noqa: E402
from vendraudit.views import CHECK_HELP, CHECKS  # noqa: E402

STATIC = Path(__file__).parent / "static"
HEADERS = {"Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
           "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-cache"}


class LocalOnly:
    """Adds the safety headers, and refuses changes requested by any other website open in the browser."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        sent = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
        if scope["method"] not in ("GET", "HEAD") and sent.get("origin") != f"http://{sent.get('host')}":
            return await JSONResponse({"error": "Open Vendraudit itself to do this."}, 403)(scope, receive, send)

        async def with_headers(message):
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *((k.lower().encode(), v.encode()) for k, v in HEADERS.items())]
            await send(message)

        await self.app(scope, receive, with_headers)


class Jobs:
    """The uploaded files, and the one analysis that can run at a time."""

    def __init__(self, config, root):
        self.config, self.root = config, root
        self.tables, self.lock = None, threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.state = {"state": "idle"}

    def check(self, uploads):
        """Check (file name, open file) pairs. The records are kept only if every file is fine."""
        files, results = {}, []
        for filename, file in uploads:
            name, row = recognise(filename), {"file": filename, "rows": None, "problem": "", "note": ""}
            results.append((name, row))
            if name is None:
                # Files Vendraudit doesn't use, such as the Kaggle departments table, are skipped, not refused.
                row["note"] = f"Skipped: Vendraudit doesn't use this file. It uses: {', '.join(FILES)}."
            elif name in files:
                row["problem"] = f"There is already a file for {name}. Remove one of them."
            else:
                try:
                    files[name] = read_file(file, filename)
                    row["rows"] = len(files[name])
                except DataError as error:
                    row["problem"] = " ".join(error.problems)
        unusable = any(row["problem"] for _, row in results)
        tables, problems = check_files(files)
        if tables is not None and tables["invoice"].empty:
            tables, problems = None, {"invoices": ["The file has no invoices in it."]}
        for name, row in results:
            row["problem"] = row["problem"] or " ".join(problems.get(name, []))
        with self.lock:
            self.tables = None if unusable else tables
            return {"files": [row for _, row in results], "problems": problems.get("", []), "ready": self.ready()}

    def ready(self):
        """What the uploaded records allow, or None if there are none."""
        if self.tables is None:
            return None
        allowed = detectors_for(self.tables)
        return {"invoices": len(self.tables["invoice"]), "suppliers": len(self.tables["vendor"]),
                "checks": [{"id": d, "name": n, "help": CHECK_HELP[d], "runs": d in allowed} for d, n in CHECKS.items()]}

    def begin(self, budget):
        with self.lock:
            if self.state["state"] == "running" or self.tables is None:
                return False
            tables = self.tables
            steps = ["prepare", *detectors_for(tables), "combined"] + (["evaluate"] if "boosting" in detectors_for(tables) else [])
            self.state = {"state": "running", "steps": steps, "step": None, "invoices": len(tables["invoice"])}
        self.worker.submit(self.work, tables, budget)
        return True

    def work(self, tables, budget):
        try:
            run_id = analyse(tables, self.config, self.root, budget, lambda name: self.state.update(step=name))
        except Exception as error:      # shown plainly on the screen; the full details go to the terminal
            traceback.print_exc()
            self.state = self.state | {"state": "failed", "error": f"{type(error).__name__}: {error}"}
        else:
            self.state = self.state | {"state": "finished", "run_id": run_id, "budget": budget}


def wanted_from(query):
    wanted = {"concern": query.getlist("concern"), "check": query.getlist("check"), "status": query.get("status"), "q": query.get("q", "")}
    return wanted | {"least": float(query["least"]) if query.get("least") else None}


def make_app(root):
    root = Path(root)
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    answers, jobs = Answers(config, root), Jobs(config, root)
    budgets = config["evaluation"]["budgets"]

    def budget_from(value):
        if float(value) not in budgets:
            raise ValueError(f"The list length must be one of {budgets}.")
        return float(value)

    def entity_from(value):
        if value not in ("invoice", "vendor"):
            raise ValueError("Choose invoice or vendor.")
        return value

    # Functions without "async" run beside the server, so a slow one never blocks the others.
    def start(request):
        return JSONResponse(answers.start())

    def ledger(request):
        return JSONResponse(answers.ledger())

    def overview(request):
        q = request.query_params
        return JSONResponse(answers.overview(q.get("run"), budget_from(q["budget"])))

    def listing(request):
        q = request.query_params
        return JSONResponse(answers.listing(q.get("run"), entity_from(q["entity"]), budget_from(q["budget"]), wanted_from(q),
                                            max(0, int(q.get("offset", 0)))))

    def item(request):
        q = request.query_params
        return JSONResponse(answers.item(q.get("run"), entity_from(q["entity"]), q["id"], budget_from(q["budget"]), wanted_from(q)))

    async def decide(request):
        body = await request.json()
        texts = {k: str(body.get(k) or "") for k in ["run", "id", "decision", "reviewer", "why", "note"]}
        try:
            return JSONResponse(await run_in_threadpool(answers.decide, texts["run"], entity_from(body.get("entity")), texts["id"],
                                                        texts["decision"], texts["reviewer"], texts["why"], texts["note"]))
        except PermissionError:
            return JSONResponse({"error": "The review log is open in another program, such as Excel. Close it, then save again."}, 409)

    def log(request):
        if not answers.log_path.is_file():
            raise NotFound("No decisions have been saved yet.")
        return FileResponse(answers.log_path, filename="review_log.csv", media_type="text/csv")

    def evaluation(request):
        return JSONResponse(answers.evaluation(request.query_params.get("run")))

    def curves(request):
        run, split = answers.run(request.query_params.get("run")), request.query_params["split"]
        if split not in ("val", "test") or not answers.chart(run, split).is_file():
            raise NotFound("There is no chart for this run.")
        return FileResponse(answers.chart(run, split))

    def expected(request):
        return JSONResponse([{"name": n, "needed": n in REQUIRED_FILES, "columns": list(c)} for n, c in FILES.items()])

    async def upload(request):
        async with request.form(max_files=20) as form:
            files = [(f.filename, f.file) for f in form.getlist("files") if hasattr(f, "file")]
            return JSONResponse(await run_in_threadpool(jobs.check, files))

    async def begin(request):
        budget = budget_from((await request.json()).get("budget"))
        if not await run_in_threadpool(jobs.begin, budget):
            return JSONResponse({"error": "Upload your files first, or wait for the current analysis to finish."}, 409)
        return JSONResponse(jobs.state)

    def progress(request):
        return JSONResponse(jobs.state | {"ready": jobs.ready()})

    def page(request):
        return FileResponse(STATIC / "index.html")

    def missing(request):
        raise NotFound("There is nothing at this address.")

    def not_found(request, error):
        return JSONResponse({"error": str(error)}, 404)

    def not_valid(request, error):
        return JSONResponse({"error": str(error) if isinstance(error, ValueError) else f"Missing {error}."}, 400)

    app = Starlette(
        routes=[Mount("/api", routes=[
                    Route("/start", start), Route("/ledger", ledger), Route("/overview", overview), Route("/list", listing), Route("/item", item),
                    Route("/decision", decide, methods=["POST"]), Route("/log", log), Route("/evaluation", evaluation), Route("/curves", curves),
                    Route("/expected", expected), Route("/upload", upload, methods=["POST"]), Route("/analyse", begin, methods=["POST"]),
                    Route("/progress", progress), Route("/{rest:path}", missing)]),
                Mount("/static", StaticFiles(directory=STATIC)), Route("/{rest:path}", page)],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"]), Middleware(LocalOnly)],
        exception_handlers={NotFound: not_found, ValueError: not_valid, KeyError: not_valid})
    app.state.answers, app.state.jobs = answers, jobs
    return app


def warm_up(answers):
    """Load the first results before anyone asks, so the first screen opens at once."""
    try:
        answers.ledger()
    except NotFound:
        pass


if __name__ == "__main__":
    app = make_app(os.environ.get("VENDRAUDIT_ROOT") or Path(__file__).resolve().parents[1])
    port = app.state.answers.config["app"]["web_port"]
    threading.Thread(target=warm_up, args=[app.state.answers], daemon=True).start()
    print(f"Vendraudit is at http://localhost:{port}  (press Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", timeout_keep_alive=120)
