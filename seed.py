"""Reset the database and load demo users and fictional sample documents."""
from pathlib import Path

from werkzeug.security import generate_password_hash

from orgllm import db
from orgllm.ingest import extract_chunks

ROOT = Path(__file__).resolve().parent
EVERYONE = ["employee", "hr", "admin"]
USERS = [("employee", "employee123", "employee"), ("hr", "hr123", "hr"),
         ("admin", "admin123", "admin")]
# Order matters: the second "Leave Policy" supersedes the first.
DOCS = [
    ("Leave Policy", "leave_policy_v1.md", "HR", EVERYONE),
    ("Leave Policy", "leave_policy_v2.md", "HR", EVERYONE),
    ("IT Security Policy", "it_security.md", "IT", EVERYONE),
    ("Expense Claims", "expense_claims.md", "Finance", EVERYONE),
    ("Employee Onboarding", "onboarding.md", "HR", EVERYONE),
    ("Salary Bands", "salary_bands.md", "HR", ["hr", "admin"]),
    ("Expansion Plan", "expansion_plan.md", "Management", ["admin"]),
]


def seed(path=ROOT / "orgllm.db"):
    Path(path).unlink(missing_ok=True)
    db.init(path)
    with db.connect(path) as c:
        for username, password, role in USERS:
            c.execute("INSERT INTO users(username,password_hash,role) VALUES(?,?,?)",
                      (username, generate_password_hash(password), role))
        for title, filename, department, roles in DOCS:
            data = (ROOT / "sample_docs" / filename).read_bytes()
            db.add_document(c, title, filename, department, roles,
                            extract_chunks(filename, data))


if __name__ == "__main__":
    seed()
    print("Database ready. Demo logins (change before any real use):")
    for username, password, _ in USERS:
        print(f"  {username} / {password}")
