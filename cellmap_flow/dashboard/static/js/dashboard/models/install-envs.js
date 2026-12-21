// Asking before a pixi environment is installed: a model whose environment
// is not installed yet is refused with a 409 naming it (needs_install,
// [{env, models}]), and the same request sent again with install_envs
// installs it before that model's job. The Models tab's Submit and its Add
// a model both ask with this.
import { ApiError } from "../../lib/api.js";

// The question asked before installing the pixi environments some
// models need: `needs` is the 409's needs_install, [{env, models}].
function installQuestion(needs) {
  const lines = needs.map(({ env, models }) =>
    `${models.join(", ")} ${models.length === 1 ? "runs" : "run"} in the pixi environment "${env}", ` +
    "which is not installed yet.");
  const it = needs.length === 1 ? "it" : "them";
  return [...lines, "",
    `Install ${it} now? It takes several minutes, and only once: ${it === "it" ? "it is" : "they are"} ` +
    "installed beside this cellmap-flow, for everyone who runs it. Job Logs shows the progress, and the " +
    "model starts when it is done."]
    .join("\n");
}

// For a refused request's error: the environments to send it again with,
// once the person agrees to install them; null when it was refused for
// another reason, or they do not agree.
export function agreedToInstall(err) {
  const needs = err instanceof ApiError && err.status === 409 ? err.body?.needs_install : null;
  return needs?.length && confirm(installQuestion(needs)) ? needs.map((n) => n.env) : null;
}
