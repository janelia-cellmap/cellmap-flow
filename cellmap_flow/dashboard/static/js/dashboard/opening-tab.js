// The tab the dashboard opens on (templates/_dashboard.html draws none open).
// With no model running or starting there is nothing for Processing's lists
// to act on, and picking a model is the first thing to do: Models. With one
// (from `cellmap_flow yaml`, or a browser tab reloaded with its models),
// Processing. GET /api/models/loaded says which, in both modes; with no
// answer, Models. A tab opened by hand before the answer is left open.
//
// _dashboard.html loads this module by itself; the browser mode's entry
// (web/src/main.ts) loads it once its backend answers.
import { getJSON } from "../lib/api.js";

export function openFirstTab() {
  return getJSON("/api/models/loaded")
    .then((data) => (data.models || []).length > 0, () => false)
    .then((loaded) => {
      if (document.querySelector("#myTab .nav-link.active")) return;
      const tab = document.getElementById(loaded ? "processing-tab" : "model-tab");
      bootstrap.Tab.getOrCreateInstance(tab).show();
    });
}

openFirstTab();
