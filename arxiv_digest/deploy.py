"""Export the public demo data and stage/upload the Hugging Face Space.

Only public arXiv metadata (CC0), embeddings and the frozen feature transform go into the demo
database. Your votes are never exported; the only aggregate results that leave the laptop are the
simulation report and, only if you pass --with-report, the two-week report.
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import date
from pathlib import Path

from .config import ROOT, Settings
from .db import connect
from .features.transform import get_or_fit_transform

SPACE_DIR = ROOT / "deploy" / "space"


def pick_days(conn: sqlite3.Connection, n_days: int, today_utc: date) -> list[str]:
    """The real-use days if there are digests, otherwise the latest complete days with >= 100 papers."""
    real = [r[0] for r in conn.execute("SELECT announce_date FROM digests ORDER BY digest_no")]
    if len(real) >= n_days:
        return real[-n_days:]
    days = [r[0] for r in conn.execute(
        """SELECT announce_date FROM papers p JOIN embeddings e ON e.paper_id = p.id
           WHERE announce_date < ? GROUP BY announce_date HAVING COUNT(*) >= 100 ORDER BY announce_date""",
        (today_utc.isoformat(),))]
    return days[-n_days:]


def export_demo(conn: sqlite3.Connection, settings: Settings, out: Path, n_days: int, today_utc: date,
                log=print) -> Path:
    days = pick_days(conn, n_days, today_utc)
    if not days:
        raise RuntimeError("No complete, embedded announcement days to export.")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    demo = connect(out)
    marks = ",".join("?" * len(days))
    demo.execute("ATTACH DATABASE ? AS src", (str(settings.db_path),))
    demo.execute(f"INSERT INTO papers SELECT * FROM src.papers WHERE announce_date IN ({marks})", days)
    demo.execute(f"""INSERT INTO embeddings SELECT e.* FROM src.embeddings e JOIN src.papers p ON p.id = e.paper_id
                     WHERE p.announce_date IN ({marks})""", days)
    has_ft = demo.execute("SELECT COUNT(*) FROM src.feature_transform").fetchone()[0]
    if has_ft:
        demo.execute("INSERT INTO feature_transform SELECT * FROM src.feature_transform")
    demo.commit()
    demo.execute("DETACH DATABASE src")
    if not has_ft:  # real run not started yet: fit a transform on the demo days only (never touches your DB)
        get_or_fit_transform(demo, settings.categories, settings.pca_dim, log=log, whiten=settings.pca_whiten)
    n = demo.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    demo.commit()
    demo.execute("PRAGMA journal_mode = DELETE")
    demo.execute("VACUUM")
    demo.close()
    log(f"  exported {n} papers from {len(days)} announcement days ({days[0]} .. {days[-1]}) -> {out} "
        f"({out.stat().st_size / 1e6:.1f} MB)")
    return out


SPACE_README = """---
title: arXiv Digest that learns from thumbs
emoji: 📰
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Daily arXiv digest ranked by online Thompson sampling
---

# arXiv digest - public demo

Rate papers with 👍/👎 and press *Next day*: a Bayesian linear model with Thompson sampling learns your
taste online. Each visitor gets a private in-memory model; the papers are frozen, real arXiv
announcement days. The menu links to the published reports (simulated-user check, two-week real-use report).

{source}"""

DOCKERFILE = """FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir "numpy>=2.0" "fastapi>=0.110" "uvicorn>=0.29" "jinja2>=3.1" "python-multipart>=0.0.9"
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
COPY --chown=user arxiv_digest ./arxiv_digest
COPY --chown=user demo.sqlite ./demo.sqlite
COPY --chown=user reports ./reports
ENV DEMO_DB=/home/user/app/demo.sqlite DEMO_REPORTS=/home/user/app/reports
EXPOSE 7860
CMD ["uvicorn", "arxiv_digest.web.demo:create_demo_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
"""


def stage_space(build: Path, demo_db: Path, reports: list[Path], source_url: str = "", log=print) -> Path:
    """Assemble exactly what the Space repository should contain."""
    if build.exists():
        shutil.rmtree(build)
    (build / "reports").mkdir(parents=True)
    shutil.copytree(ROOT / "arxiv_digest", build / "arxiv_digest",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(demo_db, build / "demo.sqlite")
    for r in reports:
        if r.exists():
            shutil.copy2(r, build / "reports" / r.name)
    (build / "reports" / ".keep").write_text("")
    source = f"Source code, method and lessons learned: {source_url}\n" if source_url else ""
    (build / "README.md").write_text(SPACE_README.format(source=source), encoding="utf-8")
    (build / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    log(f"  staged Space files in {build}")
    return build


def upload_space(build: Path, repo_id: str, log=print) -> str:
    """Create the Space if needed and upload the staged folder (needs `hf auth login` first)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(build), repo_id=repo_id, repo_type="space",
                      commit_message="Update arXiv digest demo")
    url = f"https://huggingface.co/spaces/{repo_id}"
    log(f"  uploaded -> {url}")
    return url
