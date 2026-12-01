import io
import re

import pytest

from orgllm import db
from check_files import check
from orgllm.agent import Agent, extract_procedure, verify
from orgllm.app import create_app
from orgllm.ingest import chunk_markdown, extract_chunks
from orgllm.llm import NoModel
from seed import seed

API_KEY = "test-key-0123456789"


class FakeModel(NoModel):
    """Scripted chat replies, plus embeddings where holiday words mean the same."""
    embed_model = "fake"

    def __init__(self, replies=(), embeddings=False):
        self.replies, self.embeddings, self.prompts = list(replies), embeddings, []

    def chat(self, system, user):
        self.prompts.append(user)
        return self.replies.pop(0) if self.replies else None

    def embed(self, texts, kind):
        if not self.embeddings:
            return None
        words = ("vacation", "leave", "password", "expense")
        return [[float(any(w in t.lower() for w in words[:2])),
                 float(words[2] in t.lower()), float(words[3] in t.lower()), 0.01]
                for t in texts]


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "test.db"
    seed(file)
    return file


@pytest.fixture
def app(path):
    return create_app(path, llm=NoModel(), api_keys={API_KEY: "employee"})


def token(client, url):
    return re.search(r'name="csrf" value="(\w+)"', client.get(url).text).group(1)


def sign_in(app, name):
    client = app.test_client()
    client.post("/login", data={"username": name, "password": f"{name}123",
                                "csrf": token(client, "/login")})
    return client


def ask(client, question):
    return client.post("/chat", data={"question": question, "csrf": token(client, "/chat")}).text


def upload(client, title, body, roles, name="doc.md"):
    return client.post("/documents", follow_redirects=True, data={
        "csrf": token(client, "/documents"), "title": title, "roles": roles,
        "file": (io.BytesIO(body), name)}).text


def test_restricted_text_never_reaches_the_model(path):
    model = FakeModel(embeddings=True)
    result = Agent(path, model).run("What is the salary band for grade G2?", "employee")
    assert all("111,000" not in p for p in model.prompts)
    assert all(s["title"] != "Salary Bands" for s in result["sources"])


def test_only_latest_version_is_searched(app):
    page = ask(sign_in(app, "employee"), "How many days of annual leave do I get?")
    assert "18 days" in page and "14 days" not in page and "version 2" in page


def test_role_pages(app):
    assert app.test_client().get("/").status_code == 302
    employee = sign_in(app, "employee")
    library = employee.get("/documents").text
    assert "Leave Policy" in library and "Salary Bands" not in library
    assert "Upload a document" not in library
    assert employee.post("/documents", data={"csrf": token(employee, "/chat")}).status_code == 403
    assert employee.get("/gaps").status_code == 403
    assert "Expansion Plan" not in sign_in(app, "hr").get("/documents").text


def test_csrf_required(app):
    assert sign_in(app, "admin").post("/chat", data={"question": "leave"}).status_code == 400


def test_upload_and_ask(app):
    hr = sign_in(app, "hr")
    assert "version 1" in upload(hr, "Parking", b"# Parking\nParking stickers are issued by security.", ["employee"])
    assert "stickers" in ask(sign_in(app, "employee"), "Who issues parking stickers?")


def test_hr_cannot_replace_admin_document(app):
    page = upload(sign_in(app, "hr"), "expansion plan", b"overwritten", ["employee"])
    assert "unavailable" in page


def test_bad_files_are_rejected(app):
    admin = sign_in(app, "admin")
    assert "Unsupported" in upload(admin, "A", b"x", [], "a.exe")
    assert "couldn&#39;t be read" in upload(admin, "B", b"not a pdf", [], "b.pdf")
    assert "No readable text" in upload(admin, "C", b"   ", [])


def test_unanswered_questions_appear_as_gaps(app):
    ask(sign_in(app, "employee"), "What is the dress code?")
    assert "dress code" in sign_in(app, "admin").get("/gaps").text


def test_model_not_found_is_respected(path):
    model = FakeModel(["NOT_FOUND"])
    assert not Agent(path, model).run("annual leave days", "employee")["found"]


def test_grader_can_reject_all_passages(path):
    result = Agent(path, FakeModel(["[]"]), grade=True).run("annual leave days", "employee")
    assert not result["found"] and len(result["trace"]) >= 3


def test_wrong_number_is_retried_then_accepted(path):
    model = FakeModel(["You get 25 days [1].", "You get 18 days [1]."])
    result = Agent(path, model).run("How many days of annual leave?", "employee")
    assert result["text"] == "You get 18 days [1]." and result["mode"] == "llm"
    assert "25" in model.prompts[-1]


def test_repeated_bad_answer_falls_back_to_quote(path):
    model = FakeModel(["You get 25 days.", "You get 25 days [9]."])
    result = Agent(path, model).run("How many days of annual leave?", "employee")
    assert result["mode"] == "quote" and "25" not in result["text"]


def test_grading_is_off_by_default(path):
    model = FakeModel(["You get 18 days [1]."])
    result = Agent(path, model).run("How many days of annual leave?", "employee")
    assert result["found"] and len(model.prompts) == 1


def test_mixed_refusal_is_retried(path):
    model = FakeModel(["18 days [1]. NOT_FOUND", "You get 18 days [1]."])
    result = Agent(path, model).run("How many days of annual leave?", "employee")
    assert result["text"] == "You get 18 days [1]."


@pytest.mark.parametrize("reply,ok", [
    ("1. Fill in the form [1]", True), ("Claims up to 25000 [1]", True),
    ("Claims up to 90,000 [1]", False), ("Claims up to 25,000", False)])
def test_verify(reply, ok):
    source = {"title": "X", "version": 1, "section": "S", "text": "Up to PKR 25,000."}
    assert (verify(reply, [source]) is None) == ok


def test_semantic_search_finds_different_wording(path):
    question = "How do I book a vacation?"
    assert not Agent(path, NoModel()).run(question, "employee")["found"]
    result = Agent(path, FakeModel(embeddings=True)).run(question, "employee")
    assert result["found"] and result["sources"][0]["title"] == "Leave Policy"
    with db.connect(path) as c:
        assert c.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] > 0


def test_follow_up_uses_previous_question(app):
    client = sign_in(app, "employee")
    ask(client, "How many days of annual leave do I get?")
    page = ask(client, "What about sick leave?")
    assert "follow-up joined" in page and "10 days" in page


def test_checklist_for_procedures(app):
    page = ask(sign_in(app, "employee"), "How do I apply for leave?")
    assert "Your checklist" in page and "Form HR-01" in page


def test_feedback_only_on_own_answer(app):
    employee = sign_in(app, "employee")
    ask(employee, "How do I apply for leave?")
    data = lambda c: {"rating": "up", "csrf": token(c, "/")}
    hr = sign_in(app, "hr")
    assert hr.post("/feedback/1", data=data(hr)).status_code == 404
    assert employee.post("/feedback/1", data=data(employee)).status_code == 302
    admin = sign_in(app, "admin")
    assert "helpful" in admin.get("/monitor").text
    assert employee.get("/monitor").status_code == 403


def test_api(app):
    client = app.test_client()
    body = {"question": "What is the salary band for grade G2?"}
    assert client.post("/api/ask", json=body).status_code == 401
    auth = {"Authorization": f"Bearer {API_KEY}"}
    assert client.post("/api/ask", json=[1], headers=auth).status_code == 400
    reply = client.post("/api/ask", json=body, headers=auth).get_json()
    assert reply["found"] is False and reply["sources"] == []
    assert client.get("/health").get_json() == {"status": "ok"}


def test_login_is_rate_limited(app):
    client = app.test_client()
    codes = [client.post("/login", data={"username": "admin", "password": "no",
                                         "csrf": token(client, "/login")}).status_code
             for _ in range(6)]
    assert codes == [200] * 5 + [429]


def test_docx_and_long_text():
    import docx
    document = docx.Document()
    document.add_heading("Travel", 1)
    document.add_paragraph("Book flights through the admin desk.")
    buffer = io.BytesIO()
    document.save(buffer)
    assert extract_chunks("t.docx", buffer.getvalue()) == [("Travel", "Book flights through the admin desk.")]
    assert all(len(t.split()) <= 160 for _, t in chunk_markdown("word " * 1000))


def test_numbered_steps_keep_their_lines():
    steps = "1. Fill in the form. Keep a copy.\n2. Submit it."
    assert chunk_markdown(steps) == [("General", steps)]


@pytest.mark.parametrize("url", ["/", "/chat", "/documents", "/documents?q=salary+band",
                                 "/agents", "/workflows", "/settings"])
def test_pages_hide_restricted_documents_from_employees(app, url):
    sign_in(app, "admin").get("/")
    ask(sign_in(app, "hr"), "What is the salary band for grade G2?")
    page = sign_in(app, "employee").get(url)
    assert page.status_code == 200
    for secret in ("Salary Bands", "Expansion Plan", "111,000", "Lahore"):
        assert secret not in page.text


def test_search_and_workflows(app):
    employee = sign_in(app, "employee")
    assert "Applying for Leave" in employee.get("/documents?q=apply+for+leave").text
    assert "Form HR-01" in employee.get("/workflows").text


def test_change_name_and_password(app):
    client = sign_in(app, "employee")
    post = lambda **data: client.post("/settings", follow_redirects=True,
                                      data={"csrf": token(client, "/settings"), **data}).text
    assert "Name saved" in post(action="name", display_name="Sample Person")
    assert "Welcome back, <em>Sample</em>!" in client.get("/").text
    assert "wrong" in post(action="password", current="no", new="long-enough-1")
    assert "at least 8" in post(action="password", current="employee123", new="short")
    assert "Password changed" in post(action="password", current="employee123",
                                      new="long-enough-1")


def test_semantic_match_is_quoted_after_failed_checks(path):
    model = FakeModel(["No citation.", "Still none."], embeddings=True)
    result = Agent(path, model).run("How do I book a vacation?", "employee")
    assert result["found"] and result["mode"] == "quote"


def test_word_automatic_numbering_becomes_steps():
    import docx
    document = docx.Document()
    document.add_heading("Booking", 1)
    for text in ("Open Form AD-01.", "Send it to reception."):
        document.add_paragraph(text, style="List Number")
    document.add_paragraph("Bring a badge.", style="List Bullet")
    buffer = io.BytesIO()
    document.save(buffer)
    [(section, text)] = extract_chunks("sop.docx", buffer.getvalue())
    assert text == "1. Open Form AD-01.\n2. Send it to reception.\nBring a badge."
    assert extract_procedure(text)["steps"] == ["Open Form AD-01.", "Send it to reception."]


def test_pdf_text_and_pages_are_read(tmp_path):
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    file = tmp_path / "t.pdf"
    page = canvas.Canvas(str(file))
    for line in ("Visitors sign in at reception.", "Badges are returned daily."):
        page.drawString(72, 720, line)
        page.showPage()
    page.save()
    chunks = extract_chunks("t.pdf", file.read_bytes())
    assert [c[0] for c in chunks] == ["Page 1", "Page 2"] and "reception" in chunks[0][1]


def test_file_checker(tmp_path, capsys):
    good, bad = tmp_path / "a.md", tmp_path / "b.pdf"
    good.write_text("# Steps\n1. One.\n2. Two.")
    bad.write_bytes(b"not a pdf")
    assert check(good) and not check(bad)
    assert "1 with steps or forms" in capsys.readouterr().out
