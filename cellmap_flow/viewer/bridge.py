"""The dashboard's script in neuroglancer's page (static/js/lib/viewer-bridge.js).

The viewer is served by neuroglancer's own Python server, on another port
than the dashboard: another origin, so the dashboard's page cannot reach
into the frame it shows the viewer in. What it needs done there (set the
paint value and arm the brush without a state push, which would make
neuroglancer build its layers again; see the script's head) is done by a
script in the viewer's page, which the dashboard posts its commands to.

``install_viewer_bridge`` has neuroglancer serve its client as it does, with
that script added to the page. The script is the dashboard's own module, the
one the browser mode calls directly, with its ``export`` keywords taken off.
"""
import logging
import re
from pathlib import Path

import neuroglancer
from neuroglancer import static

logger = logging.getLogger(__name__)

BRIDGE_MODULE = Path(__file__).parent.parent / "dashboard" / "static" / "js" / "lib" / "viewer-bridge.js"


def bridge_script() -> str:
    """The bridge module as a plain script that listens once it has run."""
    source = BRIDGE_MODULE.read_text()
    plain = re.sub(r"^export\s+", "", source, flags=re.MULTILINE)
    # Its names stay out of the page's globals.
    return f"(function () {{\n{plain}\nlisten();\n}})();"


class BridgedContentSource(static.StaticContentSource):
    """neuroglancer's client from ``inner``, its page with the bridge script in it."""

    def __init__(self, inner):
        self.inner = inner

    def get(self, name, query):
        data, content_type = self.inner.get(name, query)
        if name in ("", "index.html"):
            data = add_bridge(data)
        return data, content_type


def add_bridge(page: bytes) -> bytes:
    """``page`` (the client's index.html) with the bridge script before ``</body>``."""
    script = f"<script>{bridge_script()}</script>".encode()
    head, found, tail = page.rpartition(b"</body>")
    if not found:
        logger.warning("neuroglancer's page has no </body>: the viewer bridge is not installed")
        return page
    return head + script + found + tail


def install_viewer_bridge():
    """Serve neuroglancer's client with the bridge script in its page.

    Safe to call again: the source is wrapped once. A neuroglancer whose
    static source cannot be wrapped keeps its own, and painting works as
    neuroglancer has it (the brush by its key).
    """
    try:
        from neuroglancer import server

        current = server.global_static_content_source
        if isinstance(current, BridgedContentSource):
            return
        inner = current if current is not None else static.get_default_static_content_source()
        neuroglancer.set_static_content_source(source=BridgedContentSource(inner))
    except Exception as e:
        logger.warning(f"Could not install the viewer bridge: {e}")
