import logging
from urllib.parse import urlparse

from flask import Blueprint, render_template, request, jsonify

from cellmap_flow.norm.input_normalize import get_input_normalizers
from cellmap_flow.post.postprocessors import get_postprocessors_list
from cellmap_flow.dashboard.requests import SetData, parse
from cellmap_flow.dashboard.state import get_session
from cellmap_flow.jobs.lsf import available as bsub_available
from cellmap_flow.jobs.site import current_site
from cellmap_flow.viewer.bootstrap import new_viewer, viewer_url

logger = logging.getLogger(__name__)

index_bp = Blueprint("index", __name__)


def viewer_url_for(viewer_url, headers, scheme):
    """The address the browser should load the neuroglancer viewer from.

    Behind a reverse proxy (the request carries X-Forwarded-Host), the browser
    can reach only the proxy, and an https page cannot embed the viewer's own
    http://<node>:<port> address; so it asks for the viewer at the same path
    on the proxy's host, which the proxy must route to the viewer. The scheme
    is the proxy's X-Forwarded-Proto, else this request's own. Without the
    header (direct access) the viewer's own address is returned unchanged.
    """
    forwarded_host = (headers.get("X-Forwarded-Host") or "").split(",")[0].strip()
    if not viewer_url or not forwarded_host or forwarded_host.startswith(("localhost", "127.")):
        return viewer_url
    parsed = urlparse(viewer_url)
    if not parsed.netloc or parsed.netloc == forwarded_host:
        return viewer_url
    proto = (headers.get("X-Forwarded-Proto") or scheme).split(",")[0].strip()
    return parsed._replace(scheme=proto, netloc=forwarded_host).geturl()


def _form_value(value):
    """A parameter as the Processing tab's lists show and send it back.

    A flat list or tuple is comma-joined, the form the constructors parse
    ("0,2" for ChannelSelection): rendered as it stands it became "[0, 2]",
    which Submit All sent back and the constructor could not read.
    """
    if isinstance(value, (list, tuple)) and not any(
        isinstance(v, (list, tuple, dict)) for v in value
    ):
        return ",".join(str(v) for v in value)
    return value


def chain_items(available, configured):
    """The rows of one of the Processing tab's lists, in the order to render them.

    The configured steps come first, in the order they run, each with its own
    parameter values; a step configured twice is listed twice. Every other
    available step follows, unticked, with its defaults. Submit All sends the
    ticked rows in display order, so rendering the configured chain in
    registry order instead would reorder it on the next submit.

    Each row also carries what the tab shows for its step, from the registry
    entry (input_normalize.op_listing): ``display_name``, ``description`` and
    ``param_labels``. ``name`` stays the class name, the value the row's
    checkbox holds and Apply sends. A configured step the registry does not
    list is shown by that name, with no description.

    ``available`` is get_input_normalizers() / get_postprocessors_list();
    ``configured`` is the live chain (the session's input_norms / postprocess).
    """
    defaults = {op["name"]: op.get("params", {}) for op in available}
    shown = {
        op["name"]: {key: op[key] for key in ("display_name", "description", "param_labels")}
        for op in available
    }

    def row(name, checked, params):
        return {"display_name": name, "description": "", "param_labels": {}, **shown.get(name, {}),
                "name": name, "checked": checked, "params": params}

    items = []
    configured_names = set()
    for step in configured or []:
        step_dict = step.to_dict()
        name = step_dict.get("name")
        configured_names.add(name)
        if name in defaults:
            # Only the constructor's parameters are editable, and to_dict can
            # lack one the op stores under another name; fall back to its
            # default rather than dropping the field.
            params = {
                key: step_dict.get(key, default)
                for key, default in defaults[name].items()
            }
        else:
            params = {k: v for k, v in step_dict.items() if k != "name"}
        params = {k: _form_value(v) for k, v in params.items()}
        items.append(row(name, True, params))
    for op in available:
        if op["name"] not in configured_names:
            params = {k: _form_value(v) for k, v in op.get("params", {}).items()}
            items.append(row(op["name"], False, params))
    return items


def step_labels(*listings):
    """What the page's scripts call each step and its parameters
    (static/js/shared/step-labels.js), where a step reaches them by its class
    name alone (the model advice, the Processing tab's notices, the ranking's
    rows): ``{class name: {"display_name", "param_labels"}}``, from the same
    registry entries (input_normalize.op_listing) as the Processing tab's rows
    (chain_items), so a step is named the same everywhere.

    ``listings`` are get_input_normalizers() and get_postprocessors_list().
    """
    return {
        op["name"]: {"display_name": op["display_name"], "param_labels": op["param_labels"]}
        for listing in listings
        for op in listing
    }


def cellpose_panel_data(models_config, running_job_names):
    """What the Models tab's Cellpose panel is built from (js/dashboard/models/cellpose.js):
    each model it lists, and the settings of those running, which start
    ticked.

    ``{"models": [{"model", "label", "description"}], "running": [{"model",
    "output", "do_3d", "voxel_size", "stitch_threshold"}]}``; a model
    running with two outputs (or in 2D and 3D) is two entries, so two rows.
    """
    from cellmap_flow.dashboard.services.launch import CELLPOSE_MODELS
    from cellmap_flow.models.models_config import CellposeModelConfig

    running = []
    for mc in models_config:
        if isinstance(mc, CellposeModelConfig) and mc.name in running_job_names:
            running.append({"model": mc.pretrained_model, "output": mc.output, "do_3d": mc.do_3d,
                            "voxel_size": list(mc.voxel_size), "stitch_threshold": mc.stitch_threshold})
    return {
        "models": [{"model": model, "label": label, "description": description}
                   for model, (label, description) in CELLPOSE_MODELS.items()],
        "running": running,
    }


def cellpose_panel_names(models_config):
    """The names of the Cellpose models the Cellpose panel lists as its own
    rows (services.launch.is_panel_cellpose)."""
    from cellmap_flow.dashboard.services.launch import is_panel_cellpose

    return {mc.name for mc in models_config if is_panel_cellpose(mc)}


@index_bp.route("/")
def index():
    # Render the main page with tabs
    session = get_session()
    input_normalizers, postprocessors = get_input_normalizers(), get_postprocessors_list()
    input_norm_items = chain_items(input_normalizers, session.input_norms)
    postprocess_items = chain_items(postprocessors, session.postprocess)
    # A copy: the "User" group lists this session's running models for the
    # Models tab only. Written into the session's catalog it outlived the request,
    # and everything else that walks the catalog (update_run_models, the
    # pipeline builder's palette) found entries with no path.
    # Not a Cellpose model the Cellpose panel shows ticked: listed twice, its
    # tick here kept it running after it was unticked there.
    model_catalog = dict(session.model_catalog)
    on_panel = cellpose_panel_names(session.models_config)
    model_catalog["User"] = {j.model_name: "" for j in session.jobs if j.model_name not in on_panel}
    logger.debug(f"Model catalog: {model_catalog}")
    logger.debug(f"Input norm rows: {input_norm_items}")
    logger.debug(f"Postprocess rows: {postprocess_items}")

    # The Hugging Face and zoo rows to tick: the loaded models', running or starting.
    from cellmap_flow.dashboard.services.launch import configs_by_name, loaded_models, served_at_run_voxel_size
    from cellmap_flow.models.hf_catalog import HUGGING_FACE_ORGS, folder_facts

    loaded, configs = loaded_models(), configs_by_name()
    default_hf_repos = [model["hf_id"] for model in loaded if model["hf_id"]]
    default_bioimage_models = [
        {"id": model["zoo_id"], "voxel_size": configs[model["name"]].to_dict().get("voxel_size")}
        for model in loaded if model["zoo_id"]
    ]
    running_job_names = {j.model_name for j in session.jobs}
    cellpose_panel = cellpose_panel_data(session.models_config, running_job_names)
    on_cluster = bsub_available()

    return render_template(
        "index.html",
        neuroglancer_url=viewer_url_for(session.neuroglancer_url, request.headers, request.scheme),
        input_norm_items=input_norm_items,
        postprocess_items=postprocess_items,
        # What each step and its parameters are called on those rows, for the
        # scripts that get a step by its class name alone (the page's data).
        step_labels=step_labels(input_normalizers, postprocessors),
        # The Local Catalog's groups for the Models tab's script to list
        # (js/dashboard/models/catalog.js), each with its models' names, in
        # order: lists, as tojson sorts a mapping's keys; and what each
        # model's folder holds, by name, for its row's tags
        # (models/hf_catalog.py folder_facts: its files listed, nothing
        # loaded). "User"'s running models have no folder here.
        catalog_groups=[[group, list(models), {name: folder_facts(folder) for name, folder in models.items() if folder}]
                        for group, models in model_catalog.items()],
        default_models=[j.model_name for j in session.jobs],
        # The voxel size each catalog row's model runs at, when not its own,
        # for its Run at (nm): {name: [z, y, x]}.
        run_voxel_sizes={mc.name: list(mc.run_voxel_size) for mc in served_at_run_voxel_size()},
        default_hf_repos=default_hf_repos,
        # The organizations the Hugging Face section lists, its group's title.
        hf_orgs=list(HUGGING_FACE_ORGS),
        default_bioimage_models=default_bioimage_models,
        cellpose_panel=cellpose_panel,
        resample=session.resample,
        # The first-run dialog asks for LSF settings (queue, charge group,
        # workers), which nothing reads where there is no bsub: a laptop
        # runs every server on itself (jobs.launch). It cannot be closed
        # without saving, so it is not shown there at all. Nor once the
        # settings are saved: `cellmap_flow yaml` and `infer` save theirs,
        # so it is `cellmap_flow view`'s first run that shows it (the
        # Fileglancer app's Browse a Dataset).
        ask_server_config=not session.server_config_cached and on_cluster,
        # What the dialog's fields start at: the settings as they stand.
        server_config=session.server_config,
        on_cluster=on_cluster,
        # The tab the page opens on (_dashboard.html): Models while no model
        # is running or starting, since picking one is the first thing to do;
        # Processing once there is one, as from `cellmap_flow yaml`.
        open_on_models=not loaded,
        # What a blank Time Limit means, said next to the field
        # (_models_tab.html): jobs.launch falls back to it.
        default_time_limit=current_site().default_walltime,
        startup_notices=session.startup_notices,
    )


@index_bp.route("/api/set-data", methods=["POST"])
def set_data():
    """Open a dataset: a new neuroglancer viewer showing its raw, and every
    running model on it.

    The models keep running: each server is asked to open the dataset
    (services.datasets.switch_all), in the background, and each model's
    layer appears on the new viewer as its own server has. The answer does
    not wait for them; one that cannot switch is listed on the Models tab
    as not on this volume, and Submit starts it again on it. A viewer that
    cannot be made changes nothing; a path that is not an image is a 400
    that says what to give instead (io.check.check_dataset).
    """
    body, error = parse(SetData, request.get_json(silent=True))
    if error:
        return error
    dataset_path = body.dataset_path
    # Checked before anything changes: a path that cannot be shown (not
    # there, a folder a level too high) answers what to give instead, which
    # the connect panel shows under the field.
    from cellmap_flow.io.check import DatasetProblem, check_dataset

    try:
        check_dataset(dataset_path)
    except DatasetProblem as e:
        return jsonify({"error": str(e)}), 400
    try:
        from cellmap_flow.dashboard.routes.pipeline import _save_shaders_from_viewer, forget_prediction_ranges
        from cellmap_flow.dashboard.services import datasets
        from cellmap_flow.dashboard.services.launch import watch_layer_deletes

        session = get_session()
        # 8 nm z, y, x, as this viewer always had; unlike the CLIs' viewer it
        # does not take its dimensions from the raw.
        viewer = new_viewer(dataset_path, scales=(8, 8, 8))
        watch_layer_deletes(viewer)
        # A job not known to serve any dataset in particular was started on
        # the one open until now; it is switched from that one.
        for job in list(session.jobs):
            if getattr(job, "dataset_path", None) is None and session.dataset_path:
                job.dataset_path = session.dataset_path
        # Each model is drawn on the new viewer with what the user set on
        # its layer on the old one, as a redraw keeps it; but for its
        # contrast range, which was fitted to its prediction on that one.
        _save_shaders_from_viewer()
        forget_prediction_ranges()
        session.dataset_path = dataset_path
        session.viewer = viewer
        session.neuroglancer_url = viewer_url(viewer)
        logger.debug(f"Neuroglancer viewer set up: {session.neuroglancer_url}")
        datasets.switch_all(dataset_path, viewer)

        return jsonify({
            "success": True,
            "neuroglancer_url": viewer_url_for(
                session.neuroglancer_url, request.headers, request.scheme
            ),
        })
    except Exception as e:
        logger.error(f"Error setting data: {str(e)}")
        return jsonify({"error": str(e)}), 500
