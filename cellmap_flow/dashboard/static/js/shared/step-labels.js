// What the page calls a processing step (an input normalizer or a
// postprocessor) and its parameters, where a step reaches a script only as
// its class name: the model advice's suggestions, the Processing tab's
// notices, the ranking's rows. The names are the Processing tab's own
// (templates/_processing_tab.html shows each row's display_name and
// param_labels): the page's data carries them as step_labels, {class name:
// {display_name, param_labels}}, built from the same registry entries
// (routes/index_page.py step_labels; web/build/render.py for the browser's
// page).
//
// Only what is shown changes: a chain saved, applied or sent to the backend
// still names its steps by class.
import { pageData } from "../lib/page-data.js";

// A step's entry, or undefined for a class the page does not list (an op
// only some other build has) or on a page whose data carries no labels.
function entry(name) {
  const labels = pageData().step_labels || {};
  return Object.prototype.hasOwnProperty.call(labels, name) ? labels[name] : undefined;
}

// "Sigmoid" for "SigmoidPostprocessor"; a class the page does not list is
// shown by its class name.
export function stepLabel(name) {
  const known = entry(name);
  return (known && known.display_name) || name;
}

// "Cut-off" for ThresholdPostprocessor's "threshold"; a parameter with no
// label of its own is shown by its name.
export function paramLabel(name, param) {
  const known = entry(name);
  return (known && known.param_labels && known.param_labels[param]) || param;
}
