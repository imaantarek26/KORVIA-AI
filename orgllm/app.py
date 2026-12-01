"""Flask web app and JSON API."""
import json
import os
import secrets
import time
from functools import wraps
from pathlib import Path

from flask import (Flask, abort, flash, g, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from . import dashboard, db
from .agent import Agent, extract_procedure
from .ingest import extract_chunks
from .llm import Ollama
from .retrieval import search

ROOT = Path(__file__).resolve().parent.parent
EDITORS = ("hr", "admin")
MAX_FAILED_LOGINS, LOCK_SECONDS = 5, 300


def parse_api_keys(value):
    """'key1:employee,key2:hr' -> {key: role}. Short keys are ignored."""
    pairs = (item.strip().rpartition(":") for item in value.split(","))
    return {key: role for key, _, role in pairs if len(key) >= 16 and role in db.ROLES}


def record(path, username, role, question, result):
    with db.connect(path) as c:
        if result["mode"] != "chat":
            c.execute("INSERT INTO questions(username,role,question,answered) VALUES(?,?,?,?)",
                      (username, role, question, int(result["found"])))
        return c.execute(
            """INSERT INTO traces(username,role,question,answered,mode,latency_ms,steps)
               VALUES(?,?,?,?,?,?,?)""",
            (username, role, question, int(result["found"]), result["mode"],
             result["latency_ms"], json.dumps(result["trace"]))).lastrowid


def create_app(db_path=None, llm=None, api_keys=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.getenv("ORGLLM_SECRET") or secrets.token_hex(32),
        DB=str(db_path or os.getenv("ORGLLM_DB") or ROOT / "orgllm.db"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
        SESSION_COOKIE_SAMESITE="Lax")
    db.init(app.config["DB"])
    model = llm or Ollama()
    agent = Agent(app.config["DB"], model)
    keys = parse_api_keys(os.getenv("ORGLLM_API_KEYS", "")) if api_keys is None else api_keys
    failures = {}  # (address, username) -> recent failed login times

    @app.before_request
    def load_user_and_check_csrf():
        g.user = None
        if "user_id" in session:
            with db.connect(app.config["DB"]) as c:
                g.user = c.execute("SELECT * FROM users WHERE id=?",
                                   (session["user_id"],)).fetchone()
        if request.method == "POST" and not request.path.startswith("/api/"):
            sent = request.form.get("csrf", "")
            if not sent or not secrets.compare_digest(sent, session.get("csrf", "")):
                abort(400, "Your form expired. Reload the page and try again.")

    @app.context_processor
    def inject_layout():
        session.setdefault("csrf", secrets.token_hex(16))
        values = {"csrf": session["csrf"]}
        if g.get("user") is not None:
            with db.connect(app.config["DB"]) as c:
                row = c.execute("SELECT display_name FROM profiles WHERE user_id=?",
                                (g.user["id"],)).fetchone()
                latest = dashboard.visible_documents(c, g.user["role"], 4)
            name = row["display_name"] if row else (
                "HR" if g.user["username"] == "hr" else g.user["username"].title())
            news = [{**d, "ago": dashboard.time_ago(d["uploaded_at"])} for d in latest]
            values.update(
                name=name, initials="".join(w[0] for w in name.split()[:2]).upper(),
                news=news, fresh=sum(not n["ago"].endswith("d ago") for n in news))
        return values

    def require(*roles):
        def wrap(view):
            @wraps(view)
            def inner(*args, **kwargs):
                if g.user is None:
                    return redirect(url_for("login"))
                if roles and g.user["role"] not in roles:
                    abort(403)
                return view(*args, **kwargs)
            return inner
        return wrap

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            who = (request.remote_addr, request.form.get("username", "").lower())
            recent = [t for t in failures.get(who, []) if time.time() - t < LOCK_SECONDS]
            if len(recent) >= MAX_FAILED_LOGINS:
                flash("Too many failed attempts. Try again in a few minutes.")
                return render_template("login.html"), 429
            with db.connect(app.config["DB"]) as c:
                user = c.execute("SELECT * FROM users WHERE username=?",
                                 (request.form.get("username", ""),)).fetchone()
            if user and check_password_hash(user["password_hash"],
                                            request.form.get("password", "")):
                failures.pop(who, None)
                session.clear()
                session["user_id"] = user["id"]
                return redirect(url_for("home"))
            failures[who] = recent + [time.time()]
            flash("Wrong username or password.")
        return render_template("login.html")

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.get("/")
    @require()
    def home():
        return render_template("home.html", stats=dashboard.overview(app.config["DB"], g.user))

    @app.route("/chat", methods=["GET", "POST"])
    @require()
    def ask():
        question, result, trace_id = "", None, None
        previous = session.get("previous")
        if request.method == "POST":
            if request.form.get("reset"):
                session.pop("previous", None)
                return redirect(url_for("ask"))
            question = request.form.get("question", "").strip()[:500]
            if question:
                result = agent.run(question, g.user["role"], previous)
                trace_id = record(app.config["DB"], g.user["username"], g.user["role"],
                                  question, result)
                if result["found"] and result["mode"] != "chat":
                    previous = session["previous"] = result["query"][:500]
        return render_template("ask.html", question=question, result=result,
                               trace_id=trace_id, previous=previous)

    @app.post("/feedback/<int:trace_id>")
    @require()
    def feedback(trace_id):
        rating = {"up": 1, "down": -1}.get(request.form.get("rating"))
        if rating is None:
            abort(400)
        with db.connect(app.config["DB"]) as c:
            updated = c.execute("UPDATE traces SET feedback=? WHERE id=? AND username=?",
                                (rating, trace_id, g.user["username"])).rowcount
        if not updated:
            abort(404)
        flash("Thanks, your feedback was saved.")
        return redirect(url_for("ask"))

    @app.post("/api/ask")
    def api_ask():
        sent = request.headers.get("Authorization", "").removeprefix("Bearer ").encode()
        role = next((r for k, r in keys.items() if secrets.compare_digest(k.encode(), sent)), None)
        if role is None:
            return jsonify(error="Missing or invalid API key."), 401
        body = request.get_json(silent=True)
        question = body.get("question") if isinstance(body, dict) else None
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="Send JSON with a non-empty 'question'."), 400
        question = question.strip()[:500]
        result = agent.run(question, role)
        record(app.config["DB"], "api", role, question, result)
        return jsonify(
            answer=result["text"], found=result["found"], mode=result["mode"],
            sources=[{k: s[k] for k in ("title", "version", "section")}
                     for s in result["sources"]],
            workflow=result["workflow"], latency_ms=result["latency_ms"])

    @app.get("/health")
    def health():
        with db.connect(app.config["DB"]) as c:
            c.execute("SELECT 1")
        return jsonify(status="ok")

    @app.get("/monitor")
    @require("admin")
    def monitor():
        with db.connect(app.config["DB"]) as c:
            rows = c.execute("SELECT * FROM traces WHERE mode != 'chat' ORDER BY id DESC").fetchall()
        times = sorted(r["latency_ms"] for r in rows)
        stats = {
            "Questions": len(rows),
            "Refused": sum(not r["answered"] for r in rows),
            "Median ms": times[len(times) // 2] if times else 0,
            "Slowest 5% from ms": times[int(0.95 * (len(times) - 1))] if times else 0,
            "Helpful": sum(r["feedback"] == 1 for r in rows),
            "Not helpful": sum(r["feedback"] == -1 for r in rows)}
        runs = [{**dict(r), "steps": json.loads(r["steps"])} for r in rows[:30]]
        return render_template("monitor.html", stats=stats, runs=runs)

    @app.route("/documents", methods=["GET", "POST"])
    @require()
    def documents():
        role = g.user["role"]
        if request.method == "POST":
            if role not in EDITORS:
                abort(403)
            file = request.files.get("file")
            title = request.form.get("title", "").strip()
            try:
                if not file or not file.filename or not title:
                    raise ValueError("Add a title and choose a file.")
                chunks = extract_chunks(file.filename, file.read())
                roles = set(request.form.getlist("roles")) | {role}
                with db.connect(app.config["DB"]) as c:
                    old = db.current_document(c, title)
                    if old and role not in old["roles"].split(","):
                        raise ValueError("That title is unavailable. Choose another.")
                    _, version = db.add_document(
                        c, title, file.filename,
                        request.form.get("department", "").strip() or "General",
                        roles, chunks)
                flash(f"Saved “{title}” as version {version}.")
                return redirect(url_for("documents"))
            except ValueError as error:
                flash(str(error))
            except Exception:
                app.logger.exception("Upload failed")
                flash("That file couldn't be read. Check that it isn't damaged.")
        with db.connect(app.config["DB"]) as c:
            rows = [r for r in c.execute("SELECT * FROM documents ORDER BY title, version DESC")
                    if role in r["roles"].split(",")]
            chunks = db.visible_chunks(c, role)
        if role not in EDITORS:
            rows = [r for r in rows if r["is_current"]]
        query = request.args.get("q", "").strip()[:200]
        results = []
        if query:
            results = search(query, chunks, top_k=8)
            seen = {r["id"] for r in results}
            results += [ch for ch in chunks
                        if query.lower() in ch["title"].lower() and ch["id"] not in seen][:8]
        return render_template("documents.html", documents=rows, roles=db.ROLES,
                               query=query, results=results, can_upload=role in EDITORS)

    @app.get("/agents")
    @require()
    def agents():
        return render_template("agents.html", status=model.status(), model=model,
                               grading=agent.grade)

    @app.get("/workflows")
    @require()
    def workflows():
        with db.connect(app.config["DB"]) as c:
            chunks = db.visible_chunks(c, g.user["role"])
        found = [{**ch, **procedure} for ch in chunks
                 if (procedure := extract_procedure(ch["text"]))]
        return render_template("workflows.html", workflows=found)

    @app.route("/settings", methods=["GET", "POST"])
    @require()
    def settings():
        if request.method == "POST":
            with db.connect(app.config["DB"]) as c:
                if request.form.get("action") == "name":
                    new_name = " ".join(request.form.get("display_name", "").split())[:40]
                    if new_name:
                        c.execute("INSERT OR REPLACE INTO profiles(user_id,display_name) "
                                  "VALUES(?,?)", (g.user["id"], new_name))
                        flash("Name saved.")
                    else:
                        flash("Enter a name.")
                elif request.form.get("action") == "password":
                    new = request.form.get("new", "")
                    if not check_password_hash(g.user["password_hash"],
                                               request.form.get("current", "")):
                        flash("Your current password is wrong.")
                    elif len(new) < 8:
                        flash("Use at least 8 characters for the new password.")
                    else:
                        c.execute("UPDATE users SET password_hash=? WHERE id=?",
                                  (generate_password_hash(new), g.user["id"]))
                        flash("Password changed.")
            return redirect(url_for("settings"))
        return render_template("settings.html")


    @app.route("/gaps")
    @require("admin")
    def gaps():
        with db.connect(app.config["DB"]) as c:
            rows = c.execute(
                """SELECT question, role, COUNT(*) AS times, MAX(asked_at) AS last
                   FROM questions WHERE answered=0
                   GROUP BY lower(question), role ORDER BY times DESC, last DESC""").fetchall()
            total = c.execute("SELECT COUNT(*), SUM(answered) FROM questions").fetchone()
        return render_template("gaps.html", gaps=rows, total=total[0], answered=total[1] or 0)

    return app
