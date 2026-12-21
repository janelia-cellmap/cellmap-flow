"""What the ``cellmap_flow`` subcommands share.

- ``log_level_option``: ``--log-level``, which sets the level as soon as it
  is parsed.
- ``ModelTypeGroup``: a group with one subcommand per model type, built
  from the registry when asked for.
- ``deprecated``: a command under the name it had before 0.3.0, which says
  what replaces it and then runs it.
- ``resample_option``: ``--resample``, of ``infer <type>`` and ``serve``.
- ``dataset_path``: the dataset a person gave as ``-d``, checked.
- ``StartupProblem`` and ``plain_failures``: what stops a command, said in
  plain words as the last lines of its output.
- ``agree_to_install``: whether to install the pixi environments the models
  to serve need, asked at a terminal.
"""

import functools
import logging
import os
import sys

import click

from cellmap_flow.logging_setup import configure_logging
from cellmap_flow.models import registry

LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

# When the aliases below, and the console scripts in cli/aliases.py, go.
REMOVED_IN = "the release after 0.3.0"


def _set_log_level(ctx, param, value):
    if value is None and ctx.parent is None:
        value = "INFO"  # run on its own, with no group to have set it
    if value is not None:
        configure_logging(getattr(logging, value.upper()))
    return value


def log_level_option(default=None, help="Set the logging level"):
    """``--log-level``, applied when it is parsed rather than passed on.

    The ``cellmap_flow`` group's defaults to INFO. A subcommand that had its
    own before 0.3.0 (yaml, view, blockwise) keeps it, defaulting to None, so
    that ``cellmap_flow --log-level DEBUG yaml c.yaml`` is not reset to INFO
    by the subcommand's default. Run on its own (``python -m``, as the
    dashboard's blockwise tab runs blockwise), such a subcommand logs at
    INFO unless told otherwise.
    """
    return click.option(
        "--log-level",
        type=click.Choice(LOG_LEVELS, case_sensitive=False),
        default=default,
        expose_value=False,
        callback=_set_log_level,
        help=help,
    )


def resample_option():
    """``--resample/--no-resample``, on by default: read the dataset resampled
    to the model's input voxel size when it has no level at that size
    (``open_raw``'s ``resample=True``, ``cellmap_flow.io.raw``). With
    ``--no-resample`` the level chosen is read as if it were at the model's
    voxel size, with a warning."""
    return click.option(
        "--resample/--no-resample",
        default=True,
        show_default=True,
        help="When the dataset has no level at the model's input voxel size, "
        "resample a level to it, axis by axis (the default), or, with --no-resample, "
        "read the nearest level as if it were at that size.",
    )


def dataset_path(text: str) -> str:
    """The dataset ``text``, given as ``-d`` to ``view``, ``infer <type>`` or
    ``add --run``, as cellmap-flow reads it (``portable.pasted.pasted_path``:
    a path copied from Neuroglancer without the format it names).

    One that cannot be shown (``io.check.check_dataset``: not there, or a
    folder that is not an image, such as one a level too high) stops here,
    before anything starts, saying what to give instead.
    """
    from cellmap_flow.io.check import DatasetProblem, check_dataset
    from cellmap_flow.portable.pasted import pasted_path

    path = pasted_path(text)
    try:
        check_dataset(path)
    except DatasetProblem as e:
        raise StartupProblem(f"The dataset cannot be opened. {e}")
    return path


class StartupProblem(click.ClickException):
    """cellmap-flow cannot start, or had to stop; ``message`` says what is
    wrong and what to do, in plain words.

    Shown as the last lines of the command's output, set apart from the log
    above them: a Fileglancer app's job shows its output and nothing else
    when it ends before the dashboard's page exists, so those lines are all
    the person who started it has to go by.
    """

    def show(self, file=None):
        click.echo(f"\n{'=' * 80}\nCellMap Flow stopped.\n\n{self.format_message()}\n{'=' * 80}", err=True)


def plain_failures(command):
    """Wrap a command's function so that whatever stops it ends its output
    with a StartupProblem's lines: one it raises itself is shown as it is,
    and anything else (a bug, a library's error) is logged with its
    traceback, for whoever is asked for help, and then said in a sentence.
    """

    @functools.wraps(command)
    def run(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except (click.ClickException, click.exceptions.Exit, click.Abort):
            raise
        except Exception as e:
            logging.getLogger(command.__module__).exception("Stopped by an error")
            raise StartupProblem(
                f"Something went wrong that CellMap Flow has no explanation for: {e}\n"
                "The lines above this box say where; send them to whoever looks after CellMap Flow."
            )

    return run


class ModelTypeGroup(click.Group):
    """A group with a subcommand for each model type, besides its own.

    ``make_command(name, config_class)`` builds a type's command when click
    asks for it, from the registry as it is at that moment: a type a plugin
    defines has its command, and nothing is built at import.
    """

    def __init__(self, *args, make_command, **kwargs):
        super().__init__(*args, **kwargs)
        self._make_command = make_command

    def list_commands(self, ctx):
        # Sorted, as click lists the commands it was given.
        return sorted({*super().list_commands(ctx), *registry.model_types()})

    def get_command(self, ctx, name):
        command = super().get_command(ctx, name)
        if command is not None:
            return command
        config_class = registry.model_types().get(name)
        return self._make_command(name, config_class) if config_class else None


def deprecation_notice(old: str, new: str) -> None:
    """Tell the user, on stderr, that ``old`` is going and ``new`` replaces it."""
    click.echo(f"`{old}` is deprecated and goes in {REMOVED_IN}; use `{new}`.", err=True)


def deprecated(command: click.Command, old_name: str, old: str, new: str) -> click.Command:
    """``command`` as ``old_name``, its name before 0.3.0: hidden from --help,
    and saying that ``new`` replaces ``old`` each time before it runs."""

    def callback(*args, **kwargs):
        deprecation_notice(old, new)
        return command.callback(*args, **kwargs)

    return click.Command(
        old_name,
        params=command.params,
        callback=callback,
        help=f"Deprecated: use `{new}`.",
        hidden=True,
        context_settings=command.context_settings,
    )


def _can_ask() -> bool:
    """Whether a question on the terminal can be answered: stdin is one, and
    this process is in its foreground. A command put in the background from
    an interactive shell (``cellmap_flow yaml cfg.yaml &``) still has the
    terminal as its stdin, and reading from it stops the process (SIGTTIN)."""
    try:
        if not sys.stdin.isatty():
            return False
        if not hasattr(os, "tcgetpgrp"):  # Windows has no process groups to ask about
            return True
        return os.tcgetpgrp(sys.stdin.fileno()) == os.getpgrp()
    except (OSError, ValueError):
        return False


def agree_to_install(models) -> None:
    """Settle, before ``models`` (model configs) are launched, whether to
    install the pixi environments they run in that are not installed yet
    (``envs.to_install``), as the dashboard's Models tab asks before its
    Submit: ``yaml``, ``infer <type>`` and ``add --run``.

    At a terminal it asks, once for each; declined, that model's launch is
    refused, saying how to install it. With no terminal to ask (a
    Fileglancer app's run of a YAML, or a command run in the background of
    a shell: ``_can_ask``), the environment is installed: the run asked for
    these models, and nobody could answer. Either way it is
    installed before the model's job is submitted, never in it
    (``jobs.launch._install_env_first``).
    """
    from cellmap_flow.jobs.launch import allow_install
    from cellmap_flow.models import envs

    for env, names in envs.to_install(models).items():
        what = (f"{', '.join(names)} {'runs' if len(names) == 1 else 'run'} in the pixi environment "
                f"{env!r}, which is not installed yet")
        if _can_ask():
            if not click.confirm(f"{what}. Install it now (several minutes, once)?", default=True, err=True):
                continue
        else:
            click.echo(f"{what}: installing it before its job (several minutes, once)", err=True)
        allow_install([env])
