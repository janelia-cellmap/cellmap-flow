"""jobs.launch's policy: where start_hosts runs a server, the cleanup that
kills its jobs on a signal, and installing a server's environment first.

start_hosts' submissions are replaced where it calls them (submit_bsub_job,
run_locally, the queue list), and each fake job says what bjobs would have
reported; LSF itself is never called.
"""

import collections
import json
import logging
import os
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path
from typing import NamedTuple

import pytest

from cellmap_flow.jobs import launch
from cellmap_flow.jobs.launch import start_hosts, started_jobs
from cellmap_flow.jobs.lsf import BsubTimeoutError
from cellmap_flow.jobs.ready import READY_ENV
from cellmap_flow.jobs.settings import launcher_settings
from cellmap_flow.jobs.spec import JobStartError, JobStatus
from cellmap_flow.serving.restart_token import CONTROL_TOKEN_FILE_ENV

QUEUES = ("gpu_h100", "gpu_a100", "gpu_h200")
P, R, F = JobStatus.PENDING, JobStatus.RUNNING, JobStatus.FAILED


class FakeJob:
    """A job whose host, and whose status once the wait ends, are canned; a
    late host comes on the second wait."""

    def __init__(self, job_id, host=None, status=P, late_host=None):
        self.job_id, self._host, self._status, self._late_host = job_id, host, status, late_host
        self.model_name = self.host = self.queue = self.log_file = None
        self.waits, self.killed = 0, False

    def wait_for_host(self, timeout=300, if_still_waiting=""):
        self.waits += 1
        self.host = self._host or (self._late_host if self.waits > 1 else None)
        return self.host

    def observed_status(self):
        return self._status

    def kill(self):
        self.killed = True


REFUSED = subprocess.CalledProcessError(255, "bsub", stderr="bad project")

class Case(NamedTuple):
    outcomes: dict  # what submitting to each queue gives: a FakeJob's arguments, or an exception
    result: object  # the queue the job ran on, "local", or the (error, message) raised
    submitted: list  # the queues submitted to, in order
    killed: list  # the jobs killed
    bsub: bool = True  # whether bsub is installed
    kwargs: dict = {}  # start_hosts' keywords


CASES = {
    # The queue it landed on is the job's: the saved queue stays what the next submission asks for.
    "falls-back-to-another-queue": Case({"gpu_h100": dict(status=P), "gpu_a100": dict(host="http://node:1")},
                                        "gpu_a100", ["gpu_h100", "gpu_a100"], ["gpu_h100"]),
    # A GPU server must not start on a login or submit node instead.
    "every-queue-refused": Case({q: REFUSED for q in QUEUES}, (JobStartError, "gpu_h100.*gpu_a100.*gpu_h200"),
                                list(QUEUES), []),
    # Nothing will point a layer at it, so it must not sit there billing.
    "never-started": Case({q: dict(status=P) for q in QUEUES}, (JobStartError, "did not start"), list(QUEUES), list(QUEUES)),
    # A crash reproduces on every queue.
    "crashed": Case({"gpu_h100": dict(status=F), "gpu_a100": dict(host="http://x:1")}, (JobStartError, "gpu_h100"),
                    ["gpu_h100"], []),
    "running-but-still-loading": Case({"gpu_h100": dict(status=R, late_host="http://node:2")}, "gpu_h100", ["gpu_h100"], []),
    "running-without-ever-a-host": Case({"gpu_h100": dict(status=R)}, (JobStartError, "killed"), ["gpu_h100"], ["gpu_h100"]),
    # LSF may still make the timed-out job: a second bsub would leave two of it.
    "bsub-timed-out": Case({"gpu_h100": BsubTimeoutError("bjobs -a -J m")}, (BsubTimeoutError, "bjobs -a -J m"),
                           ["gpu_h100"], []),
    "no-bsub": Case({}, "local", [], [], bsub=False),
    "asked-to-run-locally": Case({}, "local", [], [], kwargs={"local": True}),
    "local-server-without-a-host": Case({}, (JobStartError, "did not report"), [], ["local"], bsub=False),
}


@pytest.mark.parametrize("case", CASES)
def test_where_start_hosts_runs_a_server(case, monkeypatch, caplog):
    outcomes, result, submitted, killed, bsub, kwargs = CASES[case]
    jobs = {q: o if isinstance(o, Exception) else FakeJob(q, **o) for q, o in outcomes.items()}
    local = FakeJob("local", host=None if case == "local-server-without-a-host" else "http://localhost:9")
    calls = []

    def submit(command, queue, charge_group, job_name, walltime=None, env=None):
        calls.append(queue)
        if isinstance(jobs[queue], Exception):
            raise jobs[queue]
        return jobs[queue]

    monkeypatch.setattr(launch, "is_bsub_available", lambda: bsub)
    monkeypatch.setattr(launch, "submit_bsub_job", submit)
    monkeypatch.setattr(launch, "run_locally", lambda command, name, **_: calls.append("local") or local)
    monkeypatch.setattr(launch, "gpu_queue_candidates", lambda queues, cycle=True: list(queues))
    settings = launcher_settings()
    settings.queue, settings.charge_group = ["gpu_h100"], "saved_group"

    with caplog.at_level(logging.ERROR, logger=launch.logger.name):
        if isinstance(result, tuple):
            with pytest.raises(result[0], match=result[1]) as raised:
                start_hosts("serve", queue=list(QUEUES), charge_group=None, job_name="m", **kwargs)
            assert started_jobs() == []
            if result[0] is JobStartError:  # a dashboard thread's exception only reaches stderr
                assert str(raised.value) in caplog.text
        else:
            job = start_hosts("serve", queue=list(QUEUES), charge_group=None, job_name="m", **kwargs)
            expected = local if result == "local" else jobs[result]
            assert job is expected and job.host and started_jobs() == [job]
            assert job.queue == (None if result == "local" else result)
    assert calls == submitted + (["local"] if result == "local" or "local" in killed else [])
    assert [j.job_id for j in [*jobs.values(), local] if isinstance(j, FakeJob) and j.killed] == killed
    assert (settings.queue, settings.charge_group) == (["gpu_h100"], "saved_group")
    if case == "running-but-still-loading":
        assert jobs["gpu_h100"].waits == 2, "it was given time to load its model"


def test_start_hosts_hands_each_job_a_ready_file_and_a_token_and_reads_it(fake_lsf):
    """What the server does once it runs, with the environment LSF copies
    into the job. Its control token is in a file only the user can read,
    which the environment names: never on the command line, where bjobs -l
    shows it to everyone on the cluster."""
    token_files = []

    def bsub(argv, kwargs):
        target = Path(kwargs["env"][READY_ENV])
        assert target.parent == launch.SERVER_LOG_DIR
        token_files.append(Path(kwargs["env"][CONTROL_TOKEN_FILE_ENV]))
        target.write_text(json.dumps({"url": "http://10.1.2.3:8123", "job_id": "4242"}))
        return "Job <4242> is submitted to queue <gpu_h100>.\n"

    fake_lsf.answers.update(bjobs=[(255, "", "Job <m> is not found\n")], bsub=bsub)
    job = start_hosts("serve", queue=["gpu_h100"], job_name="m", cycle_queues=False)
    assert job.host == "http://10.1.2.3:8123" and started_jobs() == [job]
    assert fake_lsf.commands() == ["which", "bjobs", "bsub"], "no bpeek, and no bjobs for the job itself"
    (token_file,) = token_files
    assert token_file.parent == launch.SERVER_LOG_DIR
    if os.name != "nt":  # Windows has no such mode bits: a file there is its user's by its folder's ACL
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert job.control_token and job.control_token == token_file.read_text()
    assert not any(job.control_token in word for argv in fake_lsf.calls for word in argv)


def test_the_cleanup_handler_kills_the_jobs_and_exits_with_the_signals_status():
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(launch.install_cleanup_handlers()))
    thread.start()
    thread.join()
    assert outcome == [False], "off the main thread it leaves the handlers alone"

    job = FakeJob("1")
    started_jobs().append(job)
    with pytest.raises(SystemExit) as exited:
        launch.cleanup_handler(signal.SIGTERM, None)
    assert job.killed and exited.value.code == 128 + signal.SIGTERM, "not 0, as if the run had succeeded"


def test_the_cleanup_handler_kills_a_job_still_waiting_to_start(monkeypatch):
    """A job joined started_jobs() only once it reported an address, so a
    Ctrl+C while it was queued or loading its model left it running."""
    waiting, release = threading.Event(), threading.Event()

    class Queued(FakeJob):
        def wait_for_host(self, timeout=300, if_still_waiting=""):
            waiting.set()
            release.wait(5)
            return "http://node:1" if not self.killed else None

    job = Queued("1")
    monkeypatch.setattr(launch, "is_bsub_available", lambda: True)
    monkeypatch.setattr(launch, "submit_bsub_job", lambda *a, **kw: job)
    monkeypatch.setattr(launch, "gpu_queue_candidates", lambda queues, cycle=True: list(queues))
    starting = threading.Thread(target=lambda: start_hosts("serve", queue=["gpu_h100"], job_name="m"))
    starting.start()
    assert waiting.wait(5)
    try:
        with pytest.raises(SystemExit):
            launch.cleanup_handler(signal.SIGINT, None)
    finally:
        release.set()
        starting.join(5)
    assert job.killed


def test_the_cleanup_handlers_cover_the_terminal_going_away(monkeypatch):
    """SIGHUP: the terminal closed, its connection dropped, or the
    interactive LSF session the dashboard ran in ended. On Windows, which
    has no SIGHUP, a closed console arrives as SIGBREAK."""
    installed = {}
    monkeypatch.setattr(launch.signal, "signal", lambda signum, handler: installed.setdefault(signum, handler))
    assert launch.install_cleanup_handlers()
    gone = signal.SIGBREAK if os.name == "nt" else signal.SIGHUP
    assert {signal.SIGINT, signal.SIGTERM, gone} <= set(installed)


# --- installing a server's environment before submitting it -----------------------


COMMAND = "/opt/pixi run --frozen --manifest-path /c/pixi.toml -e cellpose4 cellmap_flow serve --model {} -d /d"


def test_a_missing_pixi_env_nobody_agreed_to_install_refuses_the_job(monkeypatch, tmp_path):
    """The install takes minutes, so it is never started unasked: the
    Models tab and the commands ask first (allow_install). Unasked, say from
    the Finetune tab's ranking, the job is refused and pixi never run."""
    from cellmap_flow.models import envs

    monkeypatch.setattr(envs, "is_installed", lambda env: False)
    monkeypatch.setattr(launch, "SERVER_LOG_DIR", tmp_path)
    monkeypatch.setattr(launch, "_installs", collections.defaultdict(launch._EnvInstall))
    monkeypatch.setattr(launch.subprocess, "run", lambda *a, **k: pytest.fail("pixi was run"))
    with pytest.raises(JobStartError, match="cellpose4.*not installed.*Models tab.*cellmap_flow envs install cellpose4"):
        launch._install_env_first(COMMAND, "cells")
    assert launch.starting_jobs() == [] and launch.failed_starts() == []


@pytest.mark.parametrize("stopped", [False, True])
def test_an_agreed_env_installs_before_the_job_with_pixis_output_in_job_logs(stopped, monkeypatch, tmp_path):
    """Installed before submitting, not in the job, whose time to report a
    server ran out first once (a new user's first model was killed while
    pixi installed torch). Meanwhile the model is a starting job whose log
    is pixi's output; one stopped meanwhile gets no job after the install."""
    from cellmap_flow.models import envs

    installed = []
    monkeypatch.setattr(envs, "is_installed", lambda env: env in installed)
    monkeypatch.setattr(launch, "SERVER_LOG_DIR", tmp_path)
    monkeypatch.setattr(launch, "_installs", collections.defaultdict(launch._EnvInstall))
    seen = {}

    def pixi(argv, stdout, stderr):
        stdout.write("Installing torch\n")
        stdout.flush()
        (job,) = launch.starting_jobs()
        seen["argv"], seen["log"] = argv, job.peek()
        if stopped:
            job.kill()  # the model's ✕, or Ctrl+C
        installed.append("cellpose4")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(launch.subprocess, "run", pixi)
    launch.allow_install(["cellpose4"])
    if stopped:
        with pytest.raises(JobStartError, match="stopped while the pixi environment 'cellpose4' installed"):
            launch._install_env_first(COMMAND, "cells")
    else:
        launch._install_env_first(COMMAND, "cells")
    assert seen["argv"][:3] == ["/opt/pixi", "install", "--frozen"] and seen["argv"][-2:] == ["-e", "cellpose4"]
    assert "Installing the pixi environment 'cellpose4'" in seen["log"] and "Installing torch" in seen["log"]
    assert launch.starting_jobs() == [] and launch.failed_starts() == []
    # Installed, the next model in it goes straight to its job.
    launch._install_env_first(COMMAND, "more_cells")


def test_models_waiting_for_an_install_that_fails_fail_with_it_without_installing_again(monkeypatch, tmp_path):
    """Each model waiting for the environment ran the whole failing install
    again when its turn came, minutes each, and each run overwrote the log of
    the one before. They fail with the first one's error; a launch after the
    failure (a new Submit) installs again."""
    from cellmap_flow.models import envs

    monkeypatch.setattr(envs, "is_installed", lambda env: False)
    monkeypatch.setattr(launch, "SERVER_LOG_DIR", tmp_path)
    monkeypatch.setattr(launch, "_installs", collections.defaultdict(launch._EnvInstall))
    launch.allow_install(["cellpose4"])
    runs, errors = [], {}

    def pixi(argv, stdout, stderr):
        runs.append(argv)
        stdout.write(f"no wheel for torch (run {len(runs)})\n")
        stdout.flush()
        # Fails once the other two models wait for it.
        deadline = time.time() + 10
        while len(launch.starting_jobs()) < 3 and len(runs) == 1 and time.time() < deadline:
            time.sleep(0.01)
        return subprocess.CompletedProcess(argv, 1)

    def start(name):
        try:
            launch._install_env_first(COMMAND, name)
        except JobStartError as e:
            errors[name] = str(e)

    monkeypatch.setattr(launch.subprocess, "run", pixi)
    threads = [threading.Thread(target=start, args=(name,)) for name in ("cells", "nuclei", "mito")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(runs) == 1
    assert set(errors) == {"cells", "nuclei", "mito"}
    assert all("pixi exited 1" in error and "(run 1)" in error for error in errors.values())
    assert "(run 1)" in (tmp_path / "install_cellpose4.log").read_text()
    start("later")
    assert len(runs) == 2 and "(run 2)" in errors["later"]


def test_an_installed_pixi_env_is_not_refused(monkeypatch):
    from cellmap_flow.models import envs

    monkeypatch.setattr(envs, "is_installed", lambda env: True)
    command = "/opt/pixi run --frozen --manifest-path /c/pixi.toml -e cellpose4 cellmap_flow serve --model {} -d /d"
    launch._install_env_first(command, "cells")  # does not raise
    # A command outside pixi has no environment to check at all.
    launch._install_env_first("cellmap_flow serve --model {} -d /d", "cells")
