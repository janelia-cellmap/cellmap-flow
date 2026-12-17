"""``POST /api/models/resolve``: a model entry from whatever reference the user
pasted; ``POST /api/models/add``: run such an entry.

The body is ``{"ref": ..., "name": ..., "voxel_size": ...}`` (only ``ref``
is required; ``voxel_size`` is one number, one per axis, or "8,8,8"). The
answer is ``models.resolve``'s ``Resolved``::

    {"success": true, "type": "fly", "params": {"checkpoint_path": ...},
     "name": "run07_432000", "env": "fly", "how": "a fly_organelles training checkpoint",
     "needs": [], "notes": [...]}

``type``, ``params`` and ``name`` are the model entry, which the model form
submits once the user has given what ``needs`` lists. Nothing is built or
launched here. A reference that resolves to nothing, or to a model
cellmap-flow cannot serve, is a 400 with ``{"success": false, "error": ...}``.
``resolve_request`` is that resolve, which the Finetune tab's ranking adds a
model with too (``POST /api/finetune/rank/add``, routes/finetune/rank_routes.py).
"""

import logging
from typing import Annotated, Any, Optional

from flask import Blueprint, jsonify, request
from pydantic import BaseModel, Field

from cellmap_flow.dashboard.requests import _required, parse

logger = logging.getLogger(__name__)

model_resolve_bp = Blueprint("model_resolve", __name__)


class ResolveModel(BaseModel):
    """What the user pasted, and optionally the model's name and voxel size."""

    ref: Annotated[str, _required("ref", strip=True)] = Field(None, validate_default=True)
    name: Optional[str] = None
    voxel_size: Any = None


def resolve_request(data):
    """``(resolved, error)``: what the reference of ``data``, a ResolveModel's
    body, resolves to (``models.resolve``'s Resolved) and None; or None and
    the 400 answer saying why it resolves to nothing, or why the body is
    not one. Add a model's resolve, here and in the Finetune tab's ranking."""
    from cellmap_flow.models.resolve import resolve

    body, error = parse(ResolveModel, data)
    if error:
        return None, error
    try:
        return resolve(body.ref, name=(body.name or "").strip() or None, voxel_size=body.voxel_size), None
    except ValueError as e:
        logger.info(f"Could not resolve model {body.ref!r}: {e}")
        return None, (jsonify({"success": False, "error": str(e)}), 400)


@model_resolve_bp.route("/api/models/resolve", methods=["POST"])
def resolve_model():
    resolved, error = resolve_request(request.get_json(silent=True))
    if error:
        return error
    return jsonify({"success": True, **resolved.to_json()})


class AddModel(BaseModel):
    """A model entry to run: ``type``, its parameters and ``name``, as resolve
    answers them with what ``needs`` asked filled in. ``install_envs``: the
    pixi environments, not installed yet, that the person agreed to install
    (as a Submit's, dashboard/requests.py)."""

    entry: dict
    install_envs: list[str] = []


@model_resolve_bp.route("/api/models/add", methods=["POST"])
def add_model():
    """Build the entry and start its server, in its environment.

    The model joins the session's models and jobs like one Submit started, so
    it stays running while it is ticked on the Models tab (the page adds a
    ticked box for it) and is stopped when unticked. A 400 names what is
    wrong with the entry; a 409, a model of that name already running, or,
    with ``needs_install``, one whose pixi environment is not installed yet
    and was not agreed to (as the Models tab's Submit answers): the page
    asks, then sends the same entry again with ``install_envs``.
    """
    from cellmap_flow.config.yaml import ConfigError
    from cellmap_flow.dashboard.services.launch import (
        EnvsNotInstalled, _launch, agree_to_install, drop_config, run_model, running_names,
    )
    from cellmap_flow.dashboard.state import get_session
    from cellmap_flow.models.registry import build_model

    body, error = parse(AddModel, request.get_json(silent=True))
    if error:
        return error
    entry = dict(body.entry)
    name = str(entry.get("name") or "").strip()
    if not name:
        return jsonify({"success": False, "error": "The model needs a name"}), 400
    session = get_session()
    if name in running_names():
        return jsonify({"success": False, "error": f"A model named {name} is already running"}), 409
    try:
        model_config = build_model(entry, name)
    except (ConfigError, ValueError, TypeError) as e:
        return jsonify({"success": False, "error": str(e)}), 400
    try:
        agree_to_install([model_config], body.install_envs)
    except EnvsNotInstalled as e:
        return jsonify({"success": False, "error": str(e), "needs_install": e.needs}), 409
    staying = running_names()
    drop_config(name)
    session.models_config.append(model_config)
    # As Submit's start does: a chain with no input normalizers takes the ones
    # this model declares, before the blob its layer is drawn with is taken
    # (routes.pipeline.set_declared_input_norm); its postprocessing is set,
    # when the chain has none, once its server is up (run_model).
    # And postprocessing the dashboard set for models none of which is left
    # is cleared first (routes.pipeline.reset_postprocess_of_models_gone).
    from cellmap_flow.dashboard.routes.pipeline import reset_postprocess_of_models_gone, set_declared_input_norm

    reset_postprocess_of_models_gone(staying)
    set_declared_input_norm([model_config])
    _launch(name, run_model, model_config, session.layer_blob(), daemon=True)
    logger.info(f"Adding model {name} ({entry.get('type')})")
    return jsonify({"success": True, "name": name})
