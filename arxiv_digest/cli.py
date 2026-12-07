"""Command line: `digest start` is the one command for daily use."""

from __future__ import annotations

import os
import socket
import textwrap
import threading
import webbrowser
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path

import typer

from .config import ROOT, Settings, get_settings
from .db import connect, get_meta
from .features.embed import embed_missing
from .ingest.oai import harvest as oai_harvest
from .rank.digest import catch_up_left, digest_items, next_digest, record_vote, start_catch_up

app = typer.Typer(add_completion=False, no_args_is_help=True, help="arXiv daily digest that learns from your votes.")


def _today_utc() -> date:
    return datetime.now(timezone.utc).date()


class AlreadyRunning(Exception):
    pass


@contextmanager
def _lock(settings: Settings):
    """Prevent two copies from running at once.

    An OS-level lock on a file, held for the life of the process. The OS releases it however the
    process ends (Ctrl+C, a closed console window, a crash), so a stale lock can't block the next start.
    """
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(settings.lock_path, os.O_RDWR | os.O_CREAT)
    try:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise AlreadyRunning(str(settings.lock_path)) from None
        yield
    finally:
        os.close(fd)  # closing the handle releases the lock


@contextmanager
def _lock_or_exit(settings: Settings):
    try:
        with _lock(settings):
            yield
    except AlreadyRunning as e:
        typer.secho(f"The digest is already running in another window (lock file {e}).", fg="red")
        raise typer.Exit(1)


def _free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free port between {preferred} and {preferred + 19}")


def _serve(settings: Settings, port: int, open_browser: bool) -> None:
    import uvicorn

    from .web.app import create_app

    port = _free_port(port)
    url = f"http://localhost:{port}/"
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "server_url.txt").write_text(url)
    typer.secho(f"\nDigest is open at {url}  (close this window or press Ctrl+C to stop)", bold=True, fg="green")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(create_app(settings), host="127.0.0.1", port=port, log_level="warning")


def _print_digest(conn, digest_no: int, abstracts: bool = False) -> None:
    d = conn.execute("SELECT * FROM digests WHERE digest_no = ?", (digest_no,)).fetchone()
    typer.secho(f"\nDigest #{d['digest_no']} - arXiv announcement day {d['announce_date']} "
                f"({d['kind']}, {d['size']} of {d['n_candidates']} papers)", bold=True)
    for r in digest_items(conn, digest_no):
        vote = {1: " [+]", -1: " [-]"}.get(r["label"], "")
        typer.echo(f"{r['rank']:>3}. [{r['slot_type'][:3]}] {r['id']}  {r['title']}{vote}")
        if abstracts:
            typer.echo(textwrap.indent(textwrap.fill(r["abstract"], 100), "      "))


@app.command()
def harvest() -> None:
    """Fetch new papers from arXiv OAI-PMH since the last successful harvest."""
    s = get_settings()
    with _lock_or_exit(s):
        conn = connect(s.db_path)
        n = oai_harvest(conn, s, _today_utc())
        typer.echo(f"{n} new papers stored")


@app.command()
def embed() -> None:
    """Compute embeddings for papers that don't have one yet."""
    s = get_settings()
    with _lock_or_exit(s):
        conn = connect(s.db_path)
        typer.echo(f"{embed_missing(conn, s.embed_model)} papers embedded")


@app.command("next")
def next_cmd(abstracts: bool = typer.Option(False, help="Also print abstracts.")) -> None:
    """Open today's digest (builds the next backlog day if today has none yet)."""
    s = get_settings()
    with _lock_or_exit(s):
        conn = connect(s.db_path)
        nd = next_digest(conn, s, date.today(), _today_utc())
    if nd.digest_no is None:
        typer.echo("No complete announcement day available yet. Run `digest harvest` first.")
        return
    _print_digest(conn, nd.digest_no, abstracts)
    typer.echo(f"\n{'Built now' if nd.built_now else 'Reopened'}; {nd.backlog_after} announcement day(s) waiting.")


@app.command()
def start(skip_harvest: bool = typer.Option(False, help="Use only what is already harvested."),
          port: int = typer.Option(8000, help="Local port for the web UI."),
          browser: bool = typer.Option(True, help="Open the browser automatically.")) -> None:
    """Daily use: harvest what is missing, embed it, pick today's digest and open the web UI."""
    s = get_settings()
    try:
        with _lock(s):
            conn = connect(s.db_path)
            if not skip_harvest:
                typer.secho("1/3 Harvesting arXiv (about 1 request per 3 s) ...", bold=True)
                try:
                    oai_harvest(conn, s, _today_utc(), log=typer.echo)
                except Exception as e:  # offline, arXiv down, ...: carry on with what we have
                    typer.secho(f"  harvest failed ({e!r}); continuing with already harvested papers", fg="yellow")
            typer.secho("2/3 Embedding new papers ...", bold=True)
            embed_missing(conn, s.embed_model, log=typer.echo)
            typer.secho("3/3 Picking today's digest ...", bold=True)
            nd = next_digest(conn, s, date.today(), _today_utc(), log=typer.echo)
            conn.close()
            if nd.digest_no is None:
                typer.echo("No complete announcement day available yet - the web UI will say so.")
            else:
                typer.echo(f"  digest #{nd.digest_no} ({'new' if nd.built_now else 'reopened'}), "
                           f"{nd.backlog_after} announcement day(s) waiting")
            _serve(s, port, browser)
    except AlreadyRunning:
        url_file = s.data_dir / "server_url.txt"
        url = url_file.read_text().strip() if url_file.exists() else f"http://localhost:{port}/"
        typer.echo(f"The digest is already running - opening {url}")
        if browser:
            webbrowser.open(url)


@app.command("catch-up")
def catch_up(days: int = typer.Option(10, help="Announcement days to rate (10 = two weeks of arXiv)."),
             port: int = typer.Option(8000, help="Local port for the web UI."),
             browser: bool = typer.Option(True, help="Open the browser automatically.")) -> None:
    """Temporary: rate the latest N already-harvested announcement days in one go (no daily pacing).

    Run again to continue where you stopped. The report says the digests were rated in catch-up mode.
    """
    from .deploy import pick_days

    s = get_settings()
    with _lock_or_exit(s):
        conn = connect(s.db_path)
        if get_meta(conn, "catch_up_last") is None:
            if conn.execute("SELECT COUNT(*) FROM digests").fetchone()[0]:
                typer.secho("Digests already exist, so catch-up can't start (it needs a fresh database).", fg="red")
                raise typer.Exit(1)
            embed_missing(conn, s.embed_model, log=typer.echo)
            chosen = pick_days(conn, days, _today_utc())
            start_catch_up(conn, chosen)
            typer.echo(f"Catch-up: {len(chosen)} announcement days, {chosen[0]} .. {chosen[-1]}")
        nd = next_digest(conn, s, date.today(), _today_utc(), log=typer.echo)
        typer.echo(f"  digest #{nd.digest_no}; {len(catch_up_left(conn, _today_utc()))} more day(s) after this one. "
                   "Rate every paper, then press 'Next announcement day'.")
        conn.close()
        _serve(s, port, browser)


@app.command()
def serve(port: int = typer.Option(8000, help="Local port for the web UI."),
          browser: bool = typer.Option(True, help="Open the browser automatically.")) -> None:
    """Only start the web UI (no harvesting, no new digest)."""
    s = get_settings()
    with _lock_or_exit(s):
        _serve(s, port, browser)


@app.command()
def report(out: Path = typer.Option(ROOT / "report" / "report.html", help="Where to write the HTML report.")) -> None:
    """Write the real-use evaluation report (test-then-train metrics, baselines, uncertainty)."""
    from .eval.report import render_report, write

    s = get_settings()
    sim = out.parent / "simulation.html"
    path = write(out, render_report(connect(s.db_path), s, simulation_link=sim.name if sim.exists() else None))
    typer.echo(f"wrote {path}")


@app.command()
def simulate(users: int = typer.Option(8, help="Number of simulated users."),
             days: int = typer.Option(10, help="Digests per simulated user."),
             base_rate: float = typer.Option(0.05, help="Share of papers a simulated user likes."),
             noise: float = typer.Option(0.05, help="Probability that a vote is flipped."),
             centers: int = typer.Option(3, help="Interest centres per simulated user."),
             sweep: str = typer.Option("", help="Comma-separated prior variances to sweep, e.g. 0.05,0.2,1"),
             out: Path = typer.Option(ROOT / "report" / "simulation.html", help="Where to write the HTML report.")) -> None:
    """Run the pipeline against synthetic users (Thompson vs greedy vs random) and write a report."""
    import json

    from .eval.report import render_simulation, write
    from .eval.simulate import run_experiment

    s = get_settings()
    res = run_experiment(s, n_users=users, n_days=days, base_rate=base_rate, noise=noise, k_centers=centers,
                         prior_vars=tuple(float(v) for v in sweep.split(",") if v.strip()), log=typer.echo)
    write(out.with_suffix(".json"), json.dumps(res, indent=1, default=float))
    typer.echo(f"wrote {write(out, render_simulation(res))}")


@app.command("export-demo")
def export_demo_cmd(days: int = typer.Option(10, help="Announcement days to include."),
                    out: Path = typer.Option(ROOT / "deploy" / "space" / "demo.sqlite", help="Output database.")) -> None:
    """Export public arXiv metadata + embeddings for the demo (never your votes)."""
    from .deploy import export_demo

    s = get_settings()
    export_demo(connect(s.db_path), s, out, days, _today_utc(), log=typer.echo)


@app.command("build-site")
def build_site_cmd(days: int = typer.Option(10, help="Announcement days in the demo."),
                   with_report: bool = typer.Option(False, help="Also publish report/report.html (aggregate vote statistics)."),
                   publish: bool = typer.Option(False, help="Push the site to the repository's gh-pages branch (GitHub Pages).")) -> None:
    """Build the static public demo (runs in the browser with Pyodide) into site/, optionally publish it."""
    from .deploy import SITE_DIR, build_site, publish_pages

    s = get_settings()
    reports = [ROOT / "report" / "simulation.html"] + ([ROOT / "report" / "report.html"] if with_report else [])
    site = build_site(connect(s.db_path), s, SITE_DIR, days, _today_utc(), reports, log=typer.echo)
    if publish:
        publish_pages(site, log=typer.echo)
    else:
        typer.echo(f"Preview locally:  python -m http.server 8770 --directory {site}")


@app.command("deploy-space")
def deploy_space(repo: str = typer.Argument(..., help="Hugging Face Space id, e.g. your-username/arxiv-digest"),
                 days: int = typer.Option(10, help="Announcement days in the demo."),
                 with_report: bool = typer.Option(False, help="Also publish report/report.html (aggregate vote statistics)."),
                 upload: bool = typer.Option(True, help="Upload after staging (needs `hf auth login`)."),
                 source_url: str = typer.Option("", help="Public GitHub repository URL, linked from the Space page.")) -> None:
    """Server demo as a Hugging Face Docker Space (needs a paid HF plan; the free demo is `build-site`)."""
    from .deploy import SPACE_DIR, export_demo, stage_space, upload_space

    s = get_settings()
    db = export_demo(connect(s.db_path), s, SPACE_DIR / "demo.sqlite", days, _today_utc(), log=typer.echo)
    reports = [ROOT / "report" / "simulation.html"] + ([ROOT / "report" / "report.html"] if with_report else [])
    build = stage_space(SPACE_DIR / "build", db, reports, source_url=source_url, log=typer.echo)
    if upload:
        upload_space(build, repo, log=typer.echo)
    else:
        typer.echo(f"Staged only. Test locally with:  set DEMO_DB={build / 'demo.sqlite'} && "
                   f"uvicorn arxiv_digest.web.demo:create_demo_app --factory --port 7860")


@app.command()
def show(digest_no: int, abstracts: bool = typer.Option(False, help="Also print abstracts.")) -> None:
    """Print a past digest."""
    _print_digest(connect(get_settings().db_path), digest_no, abstracts)


@app.command()
def vote(digest_no: int, paper_id: str, label: str = typer.Argument(..., help="up | down | undo")) -> None:
    """Record a vote from the command line (the web UI will do this with buttons)."""
    value = {"up": 1, "down": -1, "undo": 0}[label]
    record_vote(connect(get_settings().db_path), digest_no, paper_id, value)
    typer.echo(f"recorded {label} for {paper_id} in digest #{digest_no}")


@app.command()
def status() -> None:
    """Show harvest, backlog and label counts."""
    s = get_settings()
    conn = connect(s.db_path)
    q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]  # noqa: E731
    typer.echo(f"database:          {s.db_path}")
    typer.echo(f"papers:            {q('SELECT COUNT(*) FROM papers')} "
               f"({q('SELECT COUNT(*) FROM embeddings')} embedded)")
    for row in conn.execute("SELECT announce_date, COUNT(*) n FROM papers GROUP BY announce_date ORDER BY 1"):
        typer.echo(f"  {row['announce_date']}: {row['n']}")
    last = conn.execute("SELECT * FROM harvest_runs WHERE ok = 1 ORDER BY id DESC LIMIT 1").fetchone()
    typer.echo(f"last harvest:      {last['finished_at'] if last else 'never'}")
    typer.echo(f"first digest day:  {get_meta(conn, 'first_announce_date') or '-'}")
    typer.echo(f"digests:           {q('SELECT COUNT(*) FROM digests')}")
    typer.echo(f"labels:            {q('SELECT COUNT(*) FROM current_feedback')} "
               f"({q('SELECT COUNT(*) FROM current_feedback WHERE label = 1')} up)")


if __name__ == "__main__":
    app()
