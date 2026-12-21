"""The finetune job's loop: train, export, serve, wait for a restart, reset, again.

``TrainingSession.run`` is the job. Each iteration builds its data, target
and trainer, trains, exports into its own iterations/NNN_<ts>/ (see
run_outputs), and announces the result on stdout (see markers). A served
job (--auto-serve) then starts, or keeps, its inference server, which shares
the model object, and waits for a restart: from the server's control
endpoint (JobControl) or a restart_signal.json in the output directory. A
restart may change training settings only (cli.RESTARTABLE_ARGS); training
then starts again from the model the job started from. Stop Early reaches
the trainer the same two ways, as a stop or a stop_signal.json, and ends
the iteration's training after the epoch it is in.

The job manager follows the job through those stdout lines, and a job
outlives a dashboard upgrade, so their text and order only change
compatibly.
"""

import gc
import json
import logging
import socket
import threading
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Collection, Optional

import torch
from worldarray.store import is_remote

from cellmap_flow.finetune import markers, run_outputs
from cellmap_flow.finetune.adaptation import strategy_for
from cellmap_flow.finetune.cli import apply_restart_params, build_target_transform, options_of, update_run_metadata
from cellmap_flow.finetune.data import create_dataloader
from cellmap_flow.finetune.data.loader import patch_refusal, training_patch_voxels
from cellmap_flow.finetune.data.sampler import NothingPainted
from cellmap_flow.finetune.trainer import Finetuner
from cellmap_flow.finetune.trainer.supervised import output_class_of
from cellmap_flow.jobs.spec import exists_now
from cellmap_flow.models.models_config import ModelConfig
from cellmap_flow.serving.restart_token import read_or_create_restart_token
from cellmap_flow.utils.device import best_device

logger = logging.getLogger(__name__)


class JobControl:
    """Hands what the inference server's control endpoints are asked, a
    restart or a stop, from the server's thread to the job's loop.

    The server's ``/__control__/restart`` and ``/__control__/stop``, once
    they have checked the job's token, call ``request_restart`` and
    ``request_stop`` with the request's body. The wait for a restart
    (_wait_for_restart_signal) takes a restart with ``take_restart``, and
    the trainer, before each epoch, a stop with ``take_stop`` (through
    TrainingSession._stop_requested). A request is kept until it is taken; a
    second one of the same kind replaces the first. A restart drops a stop
    that came before it: that stop was for the training before, which ended
    on its own before the stop was taken.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._restart = None
        self._stop = None

    def request_restart(self, payload: Optional[dict]) -> bool:
        signal_data = {
            "restart": True,
            "timestamp": datetime.now().isoformat(),
            "params": {},
        }
        if isinstance(payload, dict):
            if "timestamp" in payload and payload["timestamp"]:
                signal_data["timestamp"] = payload["timestamp"]
            if isinstance(payload.get("params"), dict):
                signal_data["params"] = payload["params"]

        with self._lock:
            self._restart = signal_data
            self._stop = None
        return True

    def take_restart(self) -> Optional[dict]:
        with self._lock:
            signal_data, self._restart = self._restart, None
        return signal_data

    def request_stop(self, payload: Optional[dict]) -> bool:
        with self._lock:
            self._stop = payload if isinstance(payload, dict) else {}
        return True

    def take_stop(self) -> Optional[dict]:
        with self._lock:
            signal_data, self._stop = self._stop, None
        return signal_data


def failure_cause(error) -> Optional[str]:
    """Which of markers.FAILURE_CAUSES ``error`` is, or None for any other error."""
    if isinstance(error, NothingPainted):
        return markers.NOTHING_PAINTED
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return markers.OUT_OF_GPU_MEMORY
    return None


def say_why_failed(cause: Optional[str]) -> None:
    """Print ``cause`` (one of markers.FAILURE_CAUSES) as the failing job's last word.

    The finetune tab's card shows the last line of the log that says what
    went wrong, so this goes after the error and its traceback; with no
    cause known nothing is printed, and the card shows the error's own line.
    """
    if cause:
        markers.emit(markers.FAILURE_CAUSE, cause)


def _wait_for_port_ready(host: str, port: int, timeout_s: float = 30.0, interval_s: float = 0.1) -> bool:
    """Wait until a TCP port is accepting connections."""
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with closing(socket.create_connection((host, port), timeout=0.5)):
                return True
        except OSError:
            time.sleep(interval_s)
    return False


def _start_inference_server_background(
    args, model_config: ModelConfig, trained_model, control: Optional[JobControl] = None, on_server=None,
):
    """
    Start inference server in a background daemon thread.

    The server shares the same model object, so retraining updates weights
    automatically without needing to restart the server.

    Args:
        args: Command-line arguments
        model_config: Base model configuration
        trained_model: The model just trained: LoRA-wrapped, or fully
            finetuned
        control: Where the server's restart and stop endpoints hand their
            requests, with the job's restart token required; None for a
            server that takes none
        on_server: Called with the server once it is built

    Returns:
        (thread, port) tuple
    """
    logger.info("=" * 60)
    logger.info("Starting inference server with finetuned model...")
    logger.info("=" * 60)

    startup_t0 = time.perf_counter()

    # Clear GPU cache from training
    cleanup_t0 = time.perf_counter()
    logger.info("Clearing GPU cache...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    cleanup_elapsed = time.perf_counter() - cleanup_t0

    # Validate serve data path
    if not args.serve_data_path:
        raise ValueError("--serve-data-path is required when --auto-serve is enabled")

    if not is_remote(args.serve_data_path) and not Path(args.serve_data_path).exists():
        raise ValueError(f"Data path not found: {args.serve_data_path}")

    # Use the already-trained model
    logger.info("Using the trained model for inference...")

    from cellmap_flow.models.configs.base import _get_device
    device = _get_device()
    trained_model.eval()
    logger.info(f"Model set to eval mode on {device}")

    # Serve our finetuned version, as the model's type serves it
    model_config.serve_trained(model_config.config, trained_model)

    # Start server
    from cellmap_flow.serving.engine import make_server
    from cellmap_flow.utils.address import get_free_port

    setup_t0 = time.perf_counter()
    logger.info(f"Creating server for dataset: {model_config.name}_finetuned")
    restart_token = read_or_create_restart_token(args.output_dir) if control is not None else None
    # Served the way it was trained: resampled when the volume is.
    from cellmap_flow.finetune.session.manifest import read_manifest

    resample = bool((read_manifest(args.corrections) or {}).get("resample", False))
    server = make_server(
        args.serve_data_path,
        model_config,
        restart_callback=control.request_restart if control is not None else None,
        stop_callback=control.request_stop if control is not None else None,
        control_token=restart_token,
        resample=resample,
    )
    if on_server is not None:
        on_server(server)

    # Get port
    port = args.serve_port if args.serve_port != 0 else get_free_port()

    # Start in daemon thread (server.run() prints CELLMAP_FLOW_SERVER_IP marker automatically)
    server_thread = threading.Thread(
        target=server.run,
        kwargs={'port': port},
        daemon=True
    )
    server_thread.start()
    setup_elapsed = time.perf_counter() - setup_t0

    wait_t0 = time.perf_counter()
    server_ready = _wait_for_port_ready("127.0.0.1", port)
    wait_elapsed = time.perf_counter() - wait_t0

    host_url = f"http://{socket.gethostname()}:{port}"
    total_elapsed = time.perf_counter() - startup_t0
    logger.info("=" * 60)
    if server_ready:
        logger.info(f"Inference server port is ready on 127.0.0.1:{port}")
    else:
        logger.warning(f"Inference server did not become ready within timeout on 127.0.0.1:{port}")
    logger.info(f"Inference server running at {host_url}")
    logger.info(
        f"Startup timings (s): cleanup={cleanup_elapsed:.2f}, setup={setup_elapsed:.2f}, "
        f"wait_for_bind={wait_elapsed:.2f}, total={total_elapsed:.2f}"
    )
    logger.info("Server is running in background. Watching for restart signals...")
    logger.info("=" * 60)

    return server_thread, port


def _restart_timestamp(signal_data: dict) -> Optional[str]:
    """The job manager's timestamp of a restart, which names it; None without one."""
    timestamp = signal_data.get("timestamp")
    return timestamp if isinstance(timestamp, str) and timestamp else None


def _wait_for_restart_signal(
    signal_file: Optional[Path],
    check_interval: float = 1.0,
    control: Optional[JobControl] = None,
    applied: Collection[str] = (),
):
    """Block until a restart is asked for, and return its signal.

    A restart comes from the inference server's control endpoint, through
    ``control``, or, when the job manager cannot reach that, as the
    ``signal_file`` it writes instead, looked for with jobs.spec.exists_now
    as it comes from another host. Both carry the job manager's timestamp;
    a signal whose timestamp is in ``applied`` has been acted on already
    and is dropped. That happens when the HTTP request got through but its
    reply timed out: the job manager then writes the file as well.

    The job manager writes the file from another host, so it can be seen
    empty or cut short. Until it parses, it is left alone and the wait goes
    on.

    Returns:
        The signal, a dict with the restart's ``params``; or None for a file
        that parses but is not a restart signal.
    """
    logger.info(f"Watching for restart signal (controller + file fallback: {signal_file})")
    # The job manager's cue that this job is idle and can take a restart.
    markers.emit(markers.WAITING_FOR_RESTART)

    unreadable = None  # what the file last failed with, so it is logged once
    while True:
        if control is not None:
            in_memory_signal = control.take_restart()
            if in_memory_signal is not None:
                if _restart_timestamp(in_memory_signal) in applied:
                    logger.info(f"Ignoring a restart that was applied already: {in_memory_signal}")
                    continue
                logger.info(f"Restart signal received via HTTP control endpoint: {in_memory_signal}")
                return in_memory_signal

        if signal_file and exists_now(signal_file):
            try:
                signal_data = json.loads(signal_file.read_text())
            except (OSError, ValueError) as e:
                if str(e) != unreadable:
                    logger.warning(f"Cannot read {signal_file} yet ({e}); waiting for it to be written.")
                    unreadable = str(e)
            else:
                unreadable = None
                signal_file.unlink(missing_ok=True)
                if not isinstance(signal_data, dict):
                    logger.error(f"Restart signal is not a restart request: {signal_data!r}")
                    return None
                if _restart_timestamp(signal_data) in applied:
                    logger.info(f"Ignoring a restart signal file for a restart applied already: {signal_data}")
                    continue
                logger.info(f"Restart signal received: {signal_data}")
                return signal_data
        time.sleep(check_interval)


class TrainingSession:
    """One finetune job, iteration after iteration, until it ends.

    ``model`` is the model to train, already prepared by ``strategy`` (the
    request decides the strategy, once, in finetune_cli.main; from then on
    the model does, through strategy_for). It is built once and reused
    across restarts: the inference server shares the object, so a restart
    retrains what is being served.
    """

    def __init__(self, args, model_config: ModelConfig, model, strategy):
        self.args = args
        self.model_config = model_config
        self.model = model
        # Where the job trains: the model is moved there before its output
        # is probed, and every trainer is built on it.
        self.device = best_device()
        # Given to the inference server when it starts, which hands it the
        # restarts and stops it is sent.
        self.control = JobControl()
        self.server_started = False
        self.inference_server = None
        self.iteration = 0
        # A full finetune's distillation teacher: a frozen copy of the
        # starting weights, made by the first trainer that needs one and
        # reused after, so a restart neither copies the model again nor
        # distils toward weights an earlier iteration already changed.
        self.teacher_model = None
        # The weights a full finetune starts from, on the CPU, to reset it to
        # on restart. LoRA resets by re-making its adapter and needs none.
        self.initial_state = strategy.initial_state(model)
        # Where the next iteration's TensorBoard curves start: (step, epoch).
        self.tb_position = (0, 0)
        # The timestamps of the restarts applied, so that the same restart
        # arriving twice (over HTTP and as a file) is applied once.
        self.applied_restarts = set()
        # Set by a restart; the reset waits until the next iteration is set
        # up, and stays pending until its trainer is built.
        self.pending_reset = False
        # What the shared model holds, so that a restart that fails can say
        # what goes on being served.
        self.model_holds = "the starting weights"

    def run(self) -> int:
        """Train (and serve, and retrain on each restart) until the job ends; its exit code."""
        args = self.args
        while True:
            self.iteration += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            if self.iteration > 1:
                logger.info("")
                logger.info("=" * 60)
                logger.info(f"Training Iteration {self.iteration}")
                logger.info("=" * 60)

            # Set up this iteration: its data, its target and its trainer. A
            # restart's new settings or annotations are first used here, so an
            # error here -- an empty volume, offsets that do not fit -- must
            # not end the whole job and take the served model down with it.
            try:
                trainer = self._set_up_iteration()
            except Exception as e:
                logger.error(f"Could not set up training iteration {self.iteration}: {e}", exc_info=True)
                if not self._keep_serving_after(e):
                    return 1
                continue

            try:
                # Training, too, can fail on what a restart changed: data that
                # cannot be read, a target the model's output does not fit.
                try:
                    if self.iteration > 1:
                        markers.emit(markers.RESTART_STATUS, "Starting training...")
                    stats = self._train(trainer)
                    if not stats.get('diverged'):
                        self._export(trainer, stats, timestamp)
                except Exception as e:
                    logger.error(f"Training failed: {e}", exc_info=True)
                    self.model_holds = f"the partly trained weights of training iteration {self.iteration}"
                    # The next iteration starts from the starting weights again.
                    self.pending_reset = True
                    if not self._keep_serving_after(e):
                        return 1
                    continue

                if stats.get('diverged'):
                    # Skip saving, and wait for a restart with other settings.
                    logger.warning("Training diverged — skipping model save.")
                    self.model_holds = f"the weights of training iteration {self.iteration}, which diverged"
                    if not args.auto_serve:
                        say_why_failed(stats.get('cause'))
                        return 1
                    if not self.server_started:
                        # No iteration has completed, so there is no model to
                        # serve while the job waits. A restart could still
                        # reach it through the signal file, but waiting holds
                        # the GPU, perhaps until walltime, for what a resubmit
                        # does as well. Exit so the job shows as failed and the
                        # GPU is freed.
                        logger.error(
                            "The first training iteration diverged, so no inference "
                            "server is running to receive a restart. Exiting; "
                            "resubmit with other settings (e.g. a lower learning rate)."
                        )
                        say_why_failed(stats.get('cause'))
                        return 1
                else:
                    if not args.auto_serve:
                        return 0
                    if not self._serve():
                        return 1

                if not self._await_restart():
                    return 1
                # A true restart: training starts again from the model it
                # started from, not from the previous iteration's weights --
                # once the next iteration is set up.
                self.pending_reset = True

            except KeyboardInterrupt:
                logger.info("\nTraining interrupted by user")
                logger.info("Saving current state...")
                trainer.save_checkpoint(is_best=False)
                return 1

            except Exception as e:
                logger.error(f"The finetune job failed: {e}", exc_info=True)
                return 1

    def _train(self, trainer) -> dict:
        """Train this iteration; what the next one carries on with is kept even if training fails."""
        try:
            return trainer.train()
        finally:
            # None again if an OOM made the trainer drop distillation.
            self.teacher_model = trainer.teacher_model
            self.tb_position = (trainer.tb.step, trainer.tb.epoch)
            trainer.close()

    def _keep_serving_after(self, error) -> bool:
        """Report an iteration that failed and wait for the next restart; False if the job ends instead.

        Only a job that is serving outlives the failure: its model is still
        of use, and the dashboard can restart it with other settings.
        Before that -- the first iteration, or a run that does not serve --
        nothing could restart it (see the divergence case in run), so it
        fails.
        """
        if not (self.args.auto_serve and self.server_started):
            say_why_failed(failure_cause(error))
            return False
        markers.emit(markers.RESTART_FAILED, error)
        # What the model holds depends on where the iteration failed: the
        # previous iteration's model if its data or target did, as the reset
        # waits for those (see _set_up_iteration); the starting weights if
        # its trainer did; partly trained weights if training did. The server
        # shares the model, and serves it in eval mode, whatever it holds.
        self.model.eval()
        logger.warning(f"Serving {self.model_holds} until a restart with settings that work.")
        return self._await_restart()

    def _set_up_iteration(self) -> Finetuner:
        """This iteration's data, target and trainer, with the model reset if a restart asked."""
        args = self.args
        options = options_of(args)
        # Re-created each iteration, to pick up new annotations.
        if self.iteration > 1:
            markers.emit(markers.RESTART_STATUS, "Loading corrections...")
        logger.info(f"Loading corrections from {args.corrections}...")
        # A volume made for another model, on another grid (a restart reads
        # the session's manifest again, which Use this model may have moved
        # to another model's volume), is refused before a patch is read.
        refusal = patch_refusal(args.corrections, self.model_config)
        if refusal:
            raise ValueError(refusal)
        dataloader = create_dataloader(
            args.corrections,
            batch_size=options.batch_size,
            augment=options.augment,
            num_workers=options.num_workers,
            # A network that trains on its own patch (a fixed tile) gets it.
            patch_voxels=training_patch_voxels(self.model_config),
        )
        logger.info(f"DataLoader created: {len(dataloader.dataset)} corrections")
        self._record_input_norm()

        # Re-built each iteration, to pick up restart params.
        # Measured at the annotation's voxel size, which the reader knows.
        reader = getattr(dataloader.dataset, "reader", None)
        target_transform = build_target_transform(
            options, self.model_config,
            output_voxel_size_nm=getattr(reader, "output_voxel_size", None), script=args.model_script,
        )
        logger.info(f"output_type={options.output_type}, select_channel={options.select_channel}")

        # Only now that its data and target are built: put the model back
        # where training started (see _reset_model). Until here it is still
        # the previous iteration's, which the server keeps serving. The
        # trainer has to be built on the reset model -- a LoRA reset makes
        # new adapter parameters for its optimizer -- so it comes after.
        if self.pending_reset:
            self._reset_model()

        # What the model's output is (a sigmoid baked in, a tanh, or logits),
        # which the losses compare it by: as its server reports it when the
        # dashboard knew (--output-class), else read here as the server reads
        # it, off the network's graph or else a probe, once per job -- the
        # model is built once and a restart does not change its head.
        self.model.to(self.device)
        if options.output_class is None:
            args.output_class = output_class_of(
                self.model_config, self.model, next(iter(dataloader))[0], select_channel=options.select_channel
            )
            options = options.replaced(output_class=args.output_class)

        # Re-created each iteration: a fresh AdamW, and with it a fresh
        # schedule, from this iteration's learning rate (a restart's, when
        # one changed it) down to LEARNING_RATE_FLOOR of it over this
        # iteration's steps, or kept at it, as this iteration's
        # learning_rate_schedule says (Finetuner._optimizer).
        if self.iteration > 1:
            markers.emit(markers.RESTART_STATUS, "Preparing trainer...")
        logger.info("Creating trainer...")
        trainer = Finetuner(
            self.model,
            dataloader,
            output_dir=args.output_dir,
            options=options,
            device=self.device,
            target_transform=target_transform,
            teacher_model=self.teacher_model,
            initial_state=self.initial_state,
            tb_start_step=self.tb_position[0],
            tb_start_epoch=self.tb_position[1],
            stop_requested=self._stop_requested,
        )
        # Done only now: had the trainer failed, the model would have been
        # reset all the same, and the next restart must reset it again, with
        # its own rank.
        self.pending_reset = False

        # Resume from checkpoint if specified (first iteration only)
        if args.resume and self.iteration == 1:
            logger.info(f"Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)
        return trainer

    def _stop_requested(self) -> bool:
        """Whether Stop Early was asked for: the trainer asks before each epoch.

        The job manager asks the server's control endpoint (self.control),
        or, when it cannot reach the server -- in the first iteration none is
        running yet -- writes stop_signal.json into the output directory.
        Either is used up here. The file is written on the dashboard's host,
        and a plain look for it here can miss it for up to a minute (NFS
        caches the miss; jobs.spec.exists_now). A stop asked for while the
        job sets up is kept until the first epoch; one left from the
        training before is the job manager's to clear, when it sends the
        restart (job_manager.restart).
        """
        if self.control.take_stop() is not None:
            logger.info("Stop received via HTTP control endpoint")
            return True
        stop_file = Path(self.args.output_dir) / "stop_signal.json"
        if exists_now(stop_file):
            stop_file.unlink(missing_ok=True)
            logger.info(f"Stop received: {stop_file}")
            return True
        return False

    def _record_input_norm(self) -> None:
        """Snapshot the manifest's input_norm into metadata.json.

        So any checkpoint saved in this iteration is reproducible: the
        metadata.json next to the .pth says which normalization the training
        data went through. It is stored as the manifest has it: the
        dashboard's ordered ``[{name, **params}]`` steps, or the older
        ``{Name: params}`` dict (build_corrections' default).
        """
        args = self.args
        try:
            from cellmap_flow.finetune.session.manifest import read_manifest

            manifest_norm = (read_manifest(args.corrections) or {}).get("input_norm")
            if manifest_norm is not None and args.output_dir:
                def record(metadata):
                    metadata.setdefault("params", {})["input_norm"] = manifest_norm

                if update_run_metadata(args.output_dir, record):
                    logger.info(f"Snapshot input_norm into {args.output_dir}/metadata.json: {manifest_norm}")
        except Exception as e:
            logger.warning(f"Could not snapshot input_norm into metadata.json: {e}")

    def _export(self, trainer, stats, timestamp) -> None:
        """Export this iteration, write the YAML that serves it, and announce both."""
        args = self.args
        output_dir = Path(args.output_dir)
        # What was exported is decided by the model, not by args.lora_r,
        # which a restart can change without changing the model.
        strategy = strategy_for(self.model)
        is_lora = strategy.kind == "lora"

        # The adapter (or, for a full finetune, the full weights), into this
        # iteration's own directory, so the YAML written for it keeps serving
        # these weights after the next restart.
        export_dir = run_outputs.iteration_dir(output_dir, self.iteration, timestamp)
        logger.info("\nSaving LoRA adapter..." if is_lora else "\nSaving full finetuned weights...")
        exported = trainer.save_adapter(export_dir=str(export_dir))
        run_outputs.point_latest_export(output_dir, export_dir, strategy.export_name)
        self.model_holds = f"the weights exported to {export_dir}"

        logger.info("\n" + "=" * 60)
        logger.info("Finetuning Complete!")
        logger.info(f"Best loss: {stats['best_loss']:.6f}")
        logger.info(
            f"{'Adapter' if is_lora else 'Weights'} saved to: {exported} "
            f"({output_dir / strategy.export_name} follows the latest iteration)"
        )
        logger.info("=" * 60)

        # The weights are saved by now, so a YAML that cannot be written is
        # reported, not treated as a failed training run.
        finetuned_model_name = run_outputs.finetuned_model_name(self.model_config, timestamp)
        try:
            finetuned_model_name, yaml_path = run_outputs.write_serving_yaml(
                args, self.model_config, timestamp, is_lora=is_lora, export_dir=export_dir
            )
        except Exception as e:
            logger.error(f"Training succeeded but the serving YAML could not be written: {e}", exc_info=True)
        else:
            # The job manager takes the YAML from here rather than guessing
            # where it went. Printed before the completion marker so both are
            # in the log when that is seen.
            markers.emit(markers.FINETUNED_MODEL_YAML, yaml_path)

        # The job manager's cue that the iteration is done, and its model's name.
        markers.emit(markers.TRAINING_ITERATION_COMPLETE, finetuned_model_name)

    def _serve(self) -> bool:
        """Serve the model just trained; False if the server could not start.

        The first iteration starts the inference server in a background
        thread. After that it is running, and serves the updated weights
        already: it shares the model object.
        """
        if self.server_started:
            self.model.eval()
            # The server caches predictions: told of the new weights, it
            # computes the new iteration's layer anew rather than serve what
            # the old weights made.
            self.inference_server.weights_changed()
            logger.info("Model updated and set to eval mode. Server continuing with new weights.")
            return True
        try:
            _start_inference_server_background(
                self.args, self.model_config, self.model, control=self.control,
                on_server=lambda server: setattr(self, "inference_server", server),
            )
        except Exception as e:
            logger.error(f"Failed to start inference server: {e}", exc_info=True)
            markers.emit(markers.INFERENCE_SERVER_FAILED, e)
            # The job was asked to train and serve, and cannot serve: it
            # fails rather than show as COMPLETED with nothing served and no
            # sign why. The weights and YAML are saved all the same.
            return False
        self.server_started = True
        return True

    def _await_restart(self) -> bool:
        """Wait for the next restart and apply its settings; False for a signal file that is not a restart request."""
        restart_data = _wait_for_restart_signal(
            signal_file=Path(self.args.output_dir) / "restart_signal.json",
            check_interval=1.0,
            control=self.control,
            applied=self.applied_restarts,
        )
        if restart_data is None:
            logger.error("Malformed restart signal, exiting")
            return False
        if _restart_timestamp(restart_data):
            self.applied_restarts.add(_restart_timestamp(restart_data))
        apply_restart_params(self.args, restart_data)
        markers.emit(markers.RESTARTING_TRAINING)
        return True

    def _reset_model(self) -> None:
        """Put the model back where training started, for the next iteration.

        LoRA: unload the adapter and wrap a fresh one around the base (which
        is how the rank can change on restart). Full finetune: load the
        starting weights back (see the strategies' restart()). The model
        object -- which the inference server shares -- is built once, so a
        restart cannot switch between the two kinds: the model decides, and
        a restart asking for the other kind is refused before it gets here
        (cli.apply_restart_params).
        """
        args = self.args
        strategy = strategy_for(
            self.model,
            args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
            min_channels=args.lora_min_channels,
        )
        self.model = strategy.restart(self.model, self.initial_state)
        self.model_holds = "the starting weights"
        self.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("Restarting training from the starting weights...")
