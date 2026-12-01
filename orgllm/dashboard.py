"""Real figures for the home page. Document details are filtered by role."""
from datetime import datetime, timezone

from . import db

DAYS = 14


def time_ago(stamp, now=None):
    """'2026-12-01 02:00:00' (UTC, as SQLite stores it) -> '5m ago'."""
    then = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    seconds = max(((now or datetime.now(timezone.utc)) - then).total_seconds(), 0)
    for size, unit in ((86400, "d"), (3600, "h"), (60, "m")):
        if seconds >= size:
            return f"{int(seconds // size)}{unit} ago"
    return "just now"


def visible_documents(conn, role, limit=None):
    rows = [dict(r) for r in conn.execute(
        "SELECT * FROM documents WHERE is_current=1 ORDER BY uploaded_at DESC, id DESC")
        if role in r["roles"].split(",")]
    return rows[:limit]


def sparkline(counts, width=300, height=70):
    """A smooth SVG path through daily question counts."""
    top = max(counts) or 1
    step = width / (len(counts) - 1)
    points = [(i * step, height - 8 - (c / top) * (height - 20)) for i, c in enumerate(counts)]
    path = f"M{points[0][0]:.1f},{points[0][1]:.1f}"
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        middle = (x1 + x2) / 2
        path += f" C{middle:.1f},{y1:.1f} {middle:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"
    return path


def overview(path, user):
    with db.connect(path) as conn:
        documents = visible_documents(conn, user["role"])
        total, answered = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(answered),0) FROM traces WHERE mode != 'chat'"
        ).fetchone()
        active = conn.execute(
            "SELECT COUNT(DISTINCT username) FROM traces "
            "WHERE created_at >= datetime('now','-7 days')").fetchone()[0]
        daily = dict(conn.execute(
            "SELECT CAST(julianday(date('now')) - julianday(date(created_at)) AS INTEGER), "
            "COUNT(*) FROM traces WHERE mode != 'chat' GROUP BY 1").fetchall())
        # Only this person's own questions: other people's are private.
        asked = conn.execute(
            "SELECT question, answered, created_at FROM traces WHERE username=? "
            "AND mode != 'chat' ORDER BY id DESC LIMIT 3", (user["username"],)).fetchall()
    activity = [{"kind": "answered" if q["answered"] else "refused", "stamp": q["created_at"],
                 "title": ("Answered: " if q["answered"] else "Not found: ") + q["question"]}
                for q in asked]
    activity += [{"kind": "document", "stamp": d["uploaded_at"],
                  "title": f"Document added: {d['title']}"} for d in documents[:3]]
    activity.sort(key=lambda item: item["stamp"], reverse=True)
    for item in activity:
        item["ago"] = time_ago(item["stamp"])
    return {
        "documents": len(documents),
        "answer_rate": f"{round(100 * answered / total)}%" if total else "–",
        "active_users": active,
        "line": sparkline([daily.get(age, 0) for age in range(DAYS - 1, -1, -1)]),
        "activity": activity[:3]}
