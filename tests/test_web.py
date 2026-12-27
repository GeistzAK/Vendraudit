"""The web app's server, asked over HTTP the way the browser does."""

import io
import json
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import pytest
import uvicorn
import yaml

from test_app import APP, finished, raw_files  # noqa: F401  (finished is a fixture)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "web"))
import server  # noqa: E402

from vendraudit import analysis, views  # noqa: E402
from vendraudit.scoring.review_log import load_log  # noqa: E402


class Site:
    def __init__(self, root):
        self.root = root
        self.app = server.make_app(root)
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error"))
        threading.Thread(target=self.server.run, daemon=True).start()
        until(lambda: self.server.started)
        self.url = f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"

    def ask(self, path, body=None, headers=None, **params):
        """(status, answer, headers). JSON answers are read."""
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None}, doseq=True)
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        request = urllib.request.Request(f"{self.url}{path}?{query}", data, {"Origin": self.url} | (headers or {}))
        try:
            answer = urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as error:
            answer = error
        content = answer.read()
        return answer.status, json.loads(content) if "json" in answer.headers["content-type"] else content, answer.headers

    def get(self, name, **params):
        status, answer, _ = self.ask(f"/api/{name}", **params)
        assert status == 200, answer
        return answer

    def upload(self, files):
        """`files` maps a file name to a DataFrame or to raw bytes."""
        edge, body = uuid.uuid4().hex, io.BytesIO()
        for name, content in files.items():
            content = content if isinstance(content, bytes) else content.to_csv(index=False).encode()
            body.write(f'--{edge}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n\r\n'.encode() + content + b"\r\n")
        body.write(f"--{edge}--\r\n".encode())
        status, answer, _ = self.ask("/api/upload", body.getvalue(), {"Content-Type": f"multipart/form-data; boundary={edge}"})
        assert status == 200
        return answer


def until(done, seconds=60):
    end = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < end, "took too long"
        time.sleep(0.05)


@pytest.fixture
def site(finished, tmp_path):  # noqa: F811
    root, run_id = finished
    shutil.copytree(root, tmp_path / "copy")
    site = Site(tmp_path / "copy")
    site.run_id = run_id
    yield site
    site.server.should_exit = True


def test_the_lists_match_the_scores(site):
    run = views.list_runs(APP, site.root)[0]
    invoices = views.load_invoices(run)
    answer = site.get("list", entity="invoice", budget=0.05)
    assert [r["id"] for r in answer["rows"]] == list(invoices.index[:15])
    assert answer["found"] == answer["in_list"] == 15
    assert answer["rows"][0]["score"] == pytest.approx(invoices["score"].iloc[0])
    suppliers = site.get("list", entity="vendor", budget=0.05)
    assert [r["id"] for r in suppliers["rows"]] == [views.load_vendors(run, invoices).index[0]]
    overview = site.get("overview", budget=0.05)
    assert overview["listed"] == 15 and overview["checked"] == 300
    assert overview["total"] == pytest.approx(invoices["amount"].iloc[:15].sum())


def test_filters_narrow_the_list_and_travel_to_the_record(site):
    everything = site.get("list", entity="invoice", budget=0.05)["rows"]
    concern = everything[0]["concerns"][0]
    wanted = [r["id"] for r in everything if concern in r["concerns"]]
    assert [r["id"] for r in site.get("list", entity="invoice", budget=0.05, concern=concern)["rows"]] == wanted
    supplier = everything[0]["vendor_id"]
    found = site.get("list", entity="invoice", budget=0.05, q=supplier.lower())["rows"]
    assert found and {r["vendor_id"] for r in found} == {supplier}
    place = site.get("item", entity="invoice", id=wanted[0], budget=0.05, concern=concern)["place"]
    assert (place["at"], place["of"], place["previous"]) == (1, len(wanted), None)


def test_a_record_shows_a_reason_and_its_supplier(site):
    first = site.get("list", entity="invoice", budget=0.05)["rows"][0]
    item = site.get("item", entity="invoice", id=first["id"], budget=0.05)
    assert item["reason"] == first["reason"] and len(item["checks"]) == 3
    assert any(c["flagged"] and c["reasons"] for c in item["checks"])
    assert [p["id"] for p in item["points"] if p["marked"]] == [first["id"]]
    supplier = site.get("item", entity="vendor", id=item["vendor_id"], budget=0.05)
    assert supplier["entity"] == "vendor" and supplier["top"]


def test_a_decision_is_saved_and_leads_to_the_next_record(site):
    first, second = site.get("list", entity="invoice", budget=0.05)["rows"][:2]
    body = {"run": site.run_id, "entity": "invoice", "id": first["id"], "decision": "dismiss", "reviewer": " Test ", "why": "data_error", "note": "ok"}
    assert site.ask("/api/decision", body)[:2] == (200, {"status": "Dismissed"})
    row = load_log(site.root / "review_log.csv").iloc[0]
    assert (row["record_id"], row["reviewer"], row["run_id"]) == (first["id"], "Test", site.run_id)
    assert row["score"] == pytest.approx(first["score"])
    item = site.get("item", entity="invoice", id=first["id"], budget=0.05, status="Not reviewed")
    assert item["status"] == "Dismissed" and item["history"][0]["note"] == "ok"
    assert item["place"]["next_waiting"] == second["id"]
    assert site.get("overview", budget=0.05)["reviewed"] == 1
    assert site.get("list", entity="invoice", budget=0.05, status="Not reviewed")["found"] == 14


def test_incomplete_decisions_are_refused(site):
    top = site.get("list", entity="invoice", budget=0.05)["rows"][0]["id"]
    good = {"run": site.run_id, "entity": "invoice", "id": top, "decision": "investigate", "reviewer": "Test"}
    for change, status in [({"reviewer": " "}, 400), ({"decision": "dismiss"}, 400), ({"decision": "block"}, 400), ({"entity": "x"}, 400), ({"id": "none"}, 404)]:
        assert site.ask("/api/decision", good | change)[0] == status
    assert not (site.root / "review_log.csv").exists()


def test_only_the_app_itself_on_this_computer_is_answered(site):
    # An empty body: the server refuses without reading it, and Windows may then drop the connection before the answer is read.
    assert site.ask("/api/decision", b"", {"Origin": "http://other.example"})[0] == 403
    assert site.ask("/api/start", headers={"Host": "other.example"})[0] == 400
    assert "default-src 'self'" in site.ask("/")[2]["content-security-policy"]


def test_unknown_addresses_get_a_plain_answer(site):
    assert site.ask("/api/nothing")[0] == 404
    assert site.ask("/api/overview", budget=0.05, run="none")[0] == 404
    assert site.ask("/api/overview", budget=0.5)[0] == 400
    assert site.ask("/api/overview")[0] == 400
    assert site.ask("/api/curves", split="../val")[0] == 404
    assert site.ask("/static/../server.py")[1].find(b"make_app") == -1
    assert b"<title>Vendraudit</title>" in site.ask("/invoice/I001")[1]      # a reloaded page opens the app


def test_an_upload_is_checked_run_and_listed(site):
    files = {f"{name}.csv": df for name, df in raw_files(labels=False).items()}
    answer = site.upload(files)
    assert [f["problem"] for f in answer["files"]] == ["", ""]
    assert answer["ready"]["invoices"] == 300
    assert [c["runs"] for c in answer["ready"]["checks"]] == [True, True, False]
    assert site.ask("/api/analyse", {"budget": 0.05})[0] == 200
    until(lambda: site.get("progress")["state"] != "running")
    done = site.get("progress")
    assert done["state"] == "finished" and done["steps"] == ["prepare", "rules", "iforest", "combined"]
    assert done["run_id"] in [r["id"] for r in site.get("start")["runs"]]
    assert site.get("overview", run=done["run_id"], budget=0.05)["listed"] == 15
    assert site.get("evaluation", run=done["run_id"])["sets"] == []


def test_bad_files_are_explained_and_cannot_be_run(site):
    files = raw_files()
    wrong = files["invoices"].rename(columns={"invoice_amount": "total"})
    answer = site.upload({"invoices.csv": wrong, "suppliers.csv": files["suppliers"], "notes.csv": b"a,b\n1,2\n"})
    problems = {f["file"]: f["problem"] for f in answer["files"]}
    notes = {f["file"]: f["note"] for f in answer["files"]}
    assert "invoice_amount" in problems["invoices.csv"] and not problems["suppliers.csv"]
    assert not problems["notes.csv"] and notes["notes.csv"].startswith("Skipped")
    assert answer["ready"] is None
    assert site.ask("/api/analyse", {"budget": 0.05})[0] == 409


def test_a_failed_analysis_says_so_and_is_not_listed(site, monkeypatch):
    def broken(*args):
        raise RuntimeError("broken")
    monkeypatch.setattr(server, "analyse", broken)
    site.upload({f"{name}.csv": df for name, df in raw_files().items()})
    before = site.get("start")["runs"]
    site.ask("/api/analyse", {"budget": 0.05})
    until(lambda: site.get("progress")["state"] != "running")
    assert site.get("progress")["state"] == "failed" and "broken" in site.get("progress")["error"]
    assert site.get("start")["runs"] == before


def test_evaluation_shows_every_detector(site):
    answer = site.get("evaluation")["sets"][0]
    assert {"Rules", "Isolation Forest", "Gradient boosting", "Combined", "Random ranking"} <= set(answer["columns"])
    assert site.ask("/api/curves", split=answer["split"])[2]["content-type"] == "image/png"


def test_an_empty_project_still_opens(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(APP))
    site = Site(tmp_path)
    assert site.get("start")["runs"] == []
    assert site.ask("/api/ledger")[0] == 404
    site.server.should_exit = True


def test_the_pages_load_nothing_from_the_internet():
    for file in (REPO / "web" / "static").rglob("*"):
        if file.suffix in {".html", ".css", ".js", ".svg"}:
            links = set(re.findall(r"(?:https?:)?//[\w.-]+\.\w+", re.sub(r"^\s*//.*$", "", file.read_text(encoding="utf-8"), flags=re.M)))
            assert links <= {"http://www.w3.org"}, file.name


def test_the_real_config_has_what_the_app_needs():
    config = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(config["app"]["web_port"], int) and config["placeholders"]["combine"]["vendor_top_invoices"]


def test_files_it_does_not_use_are_skipped_not_refused(site):
    files = raw_files()
    answer = site.upload({"invoices.csv": files["invoices"], "suppliers.csv": files["suppliers"],
                          "departments.csv": b"department_id,name\nD1,Finance\n"})
    rows = {f["file"]: f for f in answer["files"]}
    assert rows["departments.csv"]["note"].startswith("Skipped") and not rows["departments.csv"]["problem"]
    assert answer["ready"] is not None
