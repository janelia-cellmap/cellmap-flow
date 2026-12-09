"""The dashboard's script in neuroglancer's page (cellmap_flow/viewer/bridge.py)."""
import re
import shutil
import subprocess

import pytest
from neuroglancer import static

from cellmap_flow.viewer import bridge


def test_the_viewers_page_carries_the_bridge_and_its_other_files_are_untouched():
    class Client(static.StaticContentSource):
        def get_content(self, name):
            return {"index.html": b"<html><body><div></div></body></html>", "main.js": b"main()"}[name]

    source = bridge.BridgedContentSource(Client())

    for name in ("", "index.html"):
        page, content_type = source.get(name, "")
        assert content_type == "text/html"
        head, _, tail = page.partition(b"<script>")
        assert head == b"<html><body><div></div>" and tail.endswith(b"</script></body></html>")
        assert b"cellmap-flow:brush" in tail and b"listen();" in tail
    assert source.get("main.js", "")[0] == b"main()"


def test_a_page_without_a_body_end_is_served_as_it_is():
    assert bridge.add_bridge(b"<html>no body</html>") == b"<html>no body</html>"


def test_the_bridge_module_runs_as_a_plain_script():
    """The module's ``export``s are taken off for the page: what is left must
    be a script, or the viewer's page would stop at a syntax error."""
    script = bridge.bridge_script()
    assert not re.search(r"^\s*(export|import)\b", script, flags=re.MULTILINE)
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    checked = subprocess.run([node, "--check", "-"], input=script, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr
