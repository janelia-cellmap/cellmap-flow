"""The lines the trainer prints for the job manager to find in its log.

The training job's loop (session_loop) and the trainer (trainer.loop) print these to
stdout, which tee copies into training_log.txt; the job manager reads them
back from there to follow the job, and the finetune tab reads the log it
streams. The two sides can be different versions -- a training job
outlives a dashboard upgrade -- so these only ever change compatibly.

The patterns are the ones the job manager has always used, unchanged.
"""

import re

from cellmap_flow.finetune.finetuned_model_templates import (
    FINETUNED_MODEL_YAML_MARKER as FINETUNED_MODEL_YAML,
)
from cellmap_flow.serving.protocol import IP_PATTERN

__all__ = [
    "TRAINING_ITERATION_COMPLETE",
    "FINETUNED_MODEL_YAML",
    "RESTART_FAILED",
    "INFERENCE_SERVER_FAILED",
    "TRAINING_DIVERGED",
    "RESTARTING_TRAINING",
    "WAITING_FOR_RESTART",
    "RESTART_STATUS",
    "NETWORK_PARAMETERS",
    "FAILURE_CAUSE",
    "NOTHING_PAINTED",
    "OUT_OF_GPU_MEMORY",
    "LOSS_NOT_FINITE",
    "FAILURE_CAUSES",
    "EPOCH_START_RE",
    "EPOCH_SUMMARY_RE",
    "ITERATION_COMPLETE_RE",
    "MODEL_YAML_RE",
    "NETWORK_PARAMETERS_RE",
    "STATUS_MARKER_RE",
    "SERVER_URL_RE",
    "emit",
]

# Followed by a value: "<marker> <value>".
TRAINING_ITERATION_COMPLETE = "TRAINING_ITERATION_COMPLETE:"  # the iteration's model name
# Why a restart could not be set up or trained; the job serves on and waits.
RESTART_FAILED = "RESTART_FAILED:"
INFERENCE_SERVER_FAILED = "INFERENCE_SERVER_FAILED:"  # why
# What a restart is doing before its first epoch. Only the finetune tab reads
# it (job-card.js shows it as the job's progress); the job manager needs
# nothing between RESTARTING_TRAINING and the epochs.
RESTART_STATUS = "RESTART_STATUS:"
# How many parameters the network has before any adapter: what the finetuned
# model's weights are once its finetune is folded in, so what a published
# copy of them costs (the Publish panel says it; 4 bytes each in float32).
NETWORK_PARAMETERS = "NETWORK_PARAMETERS:"
# Why the job is about to end as failed, when the trainer knows: one of the
# FAILURE_CAUSES below, printed as the job's last word (session_loop). Only
# the finetune tab reads it: its Training Status card shows that cause's
# sentence -- what happened and what to do -- in place of the Python line
# above it (static/js/dashboard/finetune/failure-causes.js, which has an
# entry for each cause here). A failure with no cause here prints none, and
# the card shows its log line as it always has.
FAILURE_CAUSE = "FAILURE_CAUSE:"
NOTHING_PAINTED = "nothing_painted"  # the volume has no annotated voxel to train on
# The GPU's memory ran out and nothing was left to try (recovery.survive_oom
# had halved the batch to 1 and dropped the teacher), or it ran out before
# the first epoch.
OUT_OF_GPU_MEMORY = "out_of_gpu_memory"
LOSS_NOT_FINITE = "loss_not_finite"  # an epoch's loss was NaN or infinite, in FP32
FAILURE_CAUSES = (NOTHING_PAINTED, OUT_OF_GPU_MEMORY, LOSS_NOT_FINITE)
# FINETUNED_MODEL_YAML, the iteration's serving YAML, is defined with the
# templates that write it and printed just before TRAINING_ITERATION_COMPLETE.

# On their own.
TRAINING_DIVERGED = "TRAINING_DIVERGED"
RESTARTING_TRAINING = "RESTARTING_TRAINING"
WAITING_FOR_RESTART = "WAITING_FOR_RESTART"

EPOCH_START_RE = re.compile(r"Starting\s+epoch\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
EPOCH_SUMMARY_RE = re.compile(r"Epoch\s+(\d+)/(\d+)\s*-\s*Loss:\s*([\d.]+)", re.IGNORECASE)
ITERATION_COMPLETE_RE = re.compile(r"TRAINING_ITERATION_COMPLETE:\s+(\S+)")
MODEL_YAML_RE = re.compile(r"^.*?FINETUNED_MODEL_YAML:\s*(.+?)\s*$", re.MULTILINE)
NETWORK_PARAMETERS_RE = re.compile(r"NETWORK_PARAMETERS:\s+(\d+)")
# Status markers, in the order they matter: the last one in a chunk of log
# decides.
STATUS_MARKER_RE = re.compile(r"TRAINING_DIVERGED|RESTARTING_TRAINING|WAITING_FOR_RESTART")
# The inference server's address, printed by ChunkmirageServer.run.
SERVER_URL_RE = re.compile(re.escape(IP_PATTERN[0]) + r"(.+?)" + re.escape(IP_PATTERN[1]))


def emit(marker: str, value=None) -> None:
    """Print ``marker`` (and its value) as a line of its own, at once.

    Flushed, because the job manager is reading the log while the job runs.
    """
    print(marker if value is None else f"{marker} {value}", flush=True)
