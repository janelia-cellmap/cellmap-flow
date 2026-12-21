// The pieces every model list of the dashboard is made of
// (cellmap_flow/dashboard/static/js/shared/model-list.js), which both modes
// run: the Models tab's Local Catalog and Hugging Face lists
// (dashboard/models/catalog.js, huggingface.js) and the Finetune tab's Which
// model to start from (dashboard/finetune/rank.js), which lists the same
// models in the same sections with the same rows. Each place's ticks are its
// own: ticking a model to score does not run it on Submit, nor the other way
// round, and each row's label is for its own box although the same model is
// listed on both tabs. In the ranking, a section's search hides the rows that
// do not match but a ticked one, which Rank scores: nothing is ranked unseen.
// On a server, a Hugging Face section shows only the models with a copy that
// runs in the browser to start, and a ticked one whatever it has. A ticked
// row of the Models tab's catalog or Hugging Face list takes the voxel size to
// run the model at, which Submit sends; the ranking's rows take none.
import { fileURLToPath } from "node:url";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { FakeElement, FakeNode } from "./dashboard-dom";

const JS = "../../../cellmap_flow/dashboard/static/js/";
const module = (path: string) => fileURLToPath(new URL(JS + path, import.meta.url));

// The page: the Models tab's form, with its sections' containers, and the
// ranking's beside it, all under one root, so a lookup by id finds the first
// in the page's order as a browser's does. Any other id is a detached element
// made on first lookup.
function fakePage(data: Record<string, unknown>) {
  const root = new FakeElement("body");
  const el = (tag: string, id: string, ...children: FakeElement[]) => {
    const made = new FakeElement(tag);
    made.setAttribute("id", id);
    made.append(...children);
    return made;
  };
  root.append(
    el("form", "modelSelectionForm", el("div", "addModel", el("div", "addedModels")), el("div", "modelAccordion"), el("div", "hfModelAccordion")),
    el("div", "rankSections"),
    el("div", "rankAdd"),
  );
  const loose = new Map<string, FakeElement>();
  for (const [id, value] of Object.entries(data)) {
    loose.set(id, el("script", id));
    loose.get(id)!.textContent = JSON.stringify(value);
  }
  const document = {
    body: root,
    createElement: (tag: string) => new FakeElement(tag),
    getElementById: (id: string) => root.descendants.find((e) => e.id === id)
      ?? loose.get(id) ?? loose.set(id, el("div", id)).get(id)!,
    querySelectorAll: (selector: string) => root.querySelectorAll(selector),
    addEventListener: () => {},
    removeEventListener: () => {},
    dispatchEvent: () => {},
    hidden: false,
  };
  return document;
}

// The answers of the routes the lists ask: the Models tab's Hugging Face list
// and the ranking's candidates, as a server lists them.
const HF = {
  "cellmap/nuc-model": { description: "nuclei", output_voxel_size: [8, 8, 8] },
  "cellmap/mito-aff": { description: "mitochondria affinities", output_voxel_size: [16, 16, 16] },
};
const zooModel = (key: string, name: string, em: boolean) => ({
  key, id: key, name, description: `${name}, from the zoo`, tags: [], dims: "3d", em, weight_formats: ["pytorch"],
  url: `https://bioimage.io/#/?id=${key}`, trained: null,
});
const CANDIDATES = {
  success: true, hf_cached: true, zoo_cached: true,
  volume: { id: "vol-1", model_name: "mito_16nm", painted_chunks: 2 },
  candidates: [
    { name: "mito_16nm", group: "Running", ticked: true, served: true, task: "cellmap", voxel_size_nm: [16, 16, 16], dims: 3, volume_model: true },
    { name: "nuc_model", group: "Hugging Face", ticked: false, task: "huggingface", voxel_size_nm: [8, 8, 8], dims: 3, source: "cellmap/nuc-model" },
    { name: "mito_aff", group: "Hugging Face", ticked: false, task: "huggingface", voxel_size_nm: [16, 16, 16], dims: 3, source: "cellmap/mito-aff" },
    { name: "impartial_shrimp", group: "BioImage Zoo", ticked: false, em: true, dims: 3, zoo: zooModel("impartial-shrimp", "Neurons in EM", true) },
    { name: "affable_shark", group: "BioImage Zoo", ticked: false, em: false, dims: 3, zoo: zooModel("affable-shark", "Nuclei in light", false) },
  ],
};

// The Local Catalog's page data: one group, its first model running.
const CATALOG = { groups: [["cellmap", ["mito_16nm", "nuc_8nm"]]], ticked: ["mito_16nm"] };

let page: ReturnType<typeof fakePage>;

// The page in `mode`, the server's or the browser's, whose ranking lists
// `candidates` and whose Hugging Face list is `hf`, with the repos of
// `running` running (ticked on the Models tab), and whose Local Catalog is
// `catalog`, the page data having `more` too.
function setUp(mode: string, candidates: unknown, hf: unknown = HF, running: string[] = [], catalog: unknown = CATALOG, more: Record<string, unknown> = {}) {
  vi.resetModules();
  page = fakePage({
    "page-data": { mode, default_hf_repos: running, ...more },
    "model-catalog-data": catalog,
  });
  const answers: Record<string, unknown> = { "/api/huggingface-models": hf, "/api/finetune/rank/candidates": candidates };
  vi.stubGlobal("document", page);
  vi.stubGlobal("Node", FakeNode);
  vi.stubGlobal("window", { localStorage: { getItem: () => null, setItem: () => {} } });
  vi.stubGlobal("fetch", async (url: string) => ({ ok: true, status: 200, json: async () => answers[url] ?? { success: false } }));
}

beforeEach(() => setUp("server", CANDIDATES));

afterEach(() => {
  vi.unstubAllGlobals();
});

// Until every request made so far has been answered and shown.
const settled = () => new Promise((resolve) => setTimeout(resolve, 0));

// What a row shows as its name: its label's first text.
const nameOf = (row: FakeElement) => row.querySelector("label")!.childNodes[0].textContent;

// The models tab and the ranking set up, the Hugging Face section of the
// first and the ranking's card opened, their lists in.
async function bothTabs() {
  const catalog = await import(/* @vite-ignore */ module("dashboard/models/catalog.js"));
  const huggingface = await import(/* @vite-ignore */ module("dashboard/models/huggingface.js"));
  const { initRank } = await import(/* @vite-ignore */ module("dashboard/finetune/rank.js"));
  catalog.init();
  huggingface.init();
  page.getElementById("collapse_hf").dispatchEvent({ type: "show.bs.collapse" });
  initRank({ form: { gpuQueues: () => [] } });
  page.getElementById("training").className = "tab-pane active";
  const card = page.getElementById("rankSection");
  card.open = true;
  card.dispatchEvent({ type: "toggle" });
  await settled();
  const sections = page.getElementById("rankSections").children;
  const titles = sections.map((item) => item.querySelector("button")!.childNodes[0].textContent);
  // A ranking section's rows, by the name each shows.
  const rowsOf = (title: string) => {
    const section = sections[titles.indexOf(title)];
    return Object.fromEntries(section.querySelectorAll(".form-check").filter((row) => row.querySelector("label")?.getAttribute("for")?.startsWith("rankCandidate"))
      .map((row) => [nameOf(row), row]));
  };
  return { catalog, huggingface, sections, titles, rowsOf };
}

it("lists both tabs' models with the same pieces, each tab's ticks its own", async () => {
  const { catalog, huggingface, sections, titles, rowsOf } = await bothTabs();

  // The ranking's sections are the Models tab's, the running models' first;
  // the Hugging Face one has its search bar and Refresh, the zoo's its filters.
  expect(titles).toEqual(["Running", "Hugging Face", "BioImage Zoo"]);
  expect(sections[1].querySelector("#rankHfSearchBar")?.tagName).toBe("input");
  expect(["rankZooEmOnly", "rankZoo2d", "rankZoo3d"].map((id) => page.getElementById(id).tagName)).toEqual(["input", "input", "input"]);

  // Submit runs what the Models tab ticks: the running model, from its catalog.
  expect(catalog.payload()).toEqual({ selected_models: ["mito_16nm"], run_voxel_sizes: {} });
  expect(huggingface.payload()).toEqual({ selected_hf_models: [], run_voxel_sizes: {} });

  // nuc-model ticked to score: the ranking counts it, Submit does not run it.
  const nuc = rowsOf("Hugging Face")["nuc_model"].querySelector("input")!;
  nuc.checked = true;
  nuc.dispatchEvent({ type: "change" });
  expect(page.getElementById("rankTickedCount").textContent).toBe("2 ticked");
  expect(huggingface.payload()).toEqual({ selected_hf_models: [], run_voxel_sizes: {} });

  // Ticked to run on the Models tab, then unticked in the ranking: Submit
  // runs it, and Rank does not score it.
  const tabRow = page.querySelectorAll("#hfModelAccordion .hf-model-item").find((row) => nameOf(row) === "nuc-model")!;
  const tabBox = tabRow.querySelector("input")!;
  tabBox.checked = true;
  tabBox.dispatchEvent({ type: "change" });
  const ranked = rowsOf("Hugging Face")["nuc_model"].querySelector("input")!;
  ranked.checked = false;
  ranked.dispatchEvent({ type: "change" });
  expect(page.getElementById("rankTickedCount").textContent).toBe("1 ticked");
  expect(huggingface.payload()).toEqual({ selected_hf_models: ["cellmap/nuc-model"], run_voxel_sizes: {} });

  // Each label is for its own box: the page's first element of that id,
  // though the same models are listed on both tabs.
  for (const row of [tabRow, ...Object.values(rowsOf("Hugging Face")), ...Object.values(rowsOf("Running"))]) {
    expect(page.getElementById(row.querySelector("label")!.getAttribute("for")!)).toBe(row.querySelector("input"));
  }
});

it("keeps a ticked model in view when its section's search hides it, and filters the zoo as the Models tab does", async () => {
  const { rowsOf } = await bothTabs();
  const search = page.getElementById("rankHfSearchBar");
  const shown = (title: string) => Object.entries(rowsOf(title)).filter(([, row]) => !row.hidden).map(([name]) => name);
  const type = (text: string) => {
    search.value = text;
    search.dispatchEvent({ type: "input" });
  };

  expect(shown("Hugging Face")).toEqual(["mito_aff", "nuc_model"]);
  type("mito aff");
  expect(shown("Hugging Face")).toEqual(["mito_aff"]);
  // Ticked, nuc_model is scored by Rank, so it shows whatever is typed.
  type("");
  const nuc = rowsOf("Hugging Face")["nuc_model"].querySelector("input")!;
  nuc.checked = true;
  nuc.dispatchEvent({ type: "change" });
  type("mito aff");
  expect(shown("Hugging Face")).toEqual(["mito_aff", "nuc_model"]);
  // A search in one section is that section's: the running model stays.
  expect(shown("Running")).toEqual(["mito_16nm (painted for)"]);

  // The zoo's rows are the Models tab's zoo rows, its EM only ticked to start.
  expect(shown("BioImage Zoo")).toEqual(["Neurons in EM (impartial_shrimp)"]);
  const emOnly = page.getElementById("rankZooEmOnly");
  emOnly.checked = false;
  emOnly.dispatchEvent({ type: "change" });
  expect(shown("BioImage Zoo")).toEqual(["Neurons in EM (impartial_shrimp)", "Nuclei in light (affable_shark)"]);
  expect(rowsOf("BioImage Zoo")["Neurons in EM (impartial_shrimp)"].querySelectorAll(".zoo-tag").map((tag) => tag.textContent)).toEqual(["3D", "pytorch"]);
});

it("gives the browser's Hugging Face list, cellmap's repo, the search bar, and lists no zoo", async () => {
  setUp("browser", {
    success: true, volume: null,
    candidates: [
      { name: "mito_aff", group: "Running", ticked: true, served: true, task: "mito", voxel_size_nm: [16, 16, 16], dims: 3 },
      { name: "nuc_model", group: "cellmap", ticked: true, task: "nuc", voxel_size_nm: [8, 8, 8], dims: 3 },
      { name: "mito_aff_ft1", group: "Finetuned", ticked: true, task: "mito", voxel_size_nm: [16, 16, 16], dims: 3, finetuned: true },
    ],
  });
  const { sections, titles } = await bothTabs();

  expect(titles).toEqual(["Running", "cellmap", "Finetuned"]);
  expect(sections[1].querySelector("#rankHfSearchBar")?.tagName).toBe("input");
  expect(page.body.querySelector("#rankZooEmOnly")).toBe(null);
  // Every model runs in the browser there: no box to show only those.
  expect(page.body.querySelector("#rankHfBrowser")).toBe(null);
  expect(page.body.querySelector("#hfBrowser")).toBe(null);
});

it("lists the browser's added repos and finetuned models after cellmap's, each in a section of its own, an added repo with its Forget", async () => {
  // A repo added on an earlier visit (a link that named it), which the
  // browser remembers: listed with cellmap's, it read as one of cellmap's.
  const hf = {
    "cellmap/onnx-web-models/setup_53": { description: "mito", group: "cellmap", repo: "cellmap/onnx-web-models" },
    "alice/mito-ft2/mito-ft2": { description: "alice's finetune", group: "Added", repo: "alice/mito-ft2" },
    "finetuned/mito_ft1": { description: "finetuned here", group: "Finetuned", repo: "finetuned" },
  };
  setUp("browser", { success: true, volume: null, candidates: [] }, hf);
  const { huggingface } = await bothTabs();
  const accordion = page.getElementById("hfModelAccordion");
  const titlesNow = () => accordion.children.map((item) => item.querySelector("button")!.childNodes[0].textContent);
  expect(titlesNow()).toEqual(["cellmap", "Added", "Finetuned here"]);
  expect(accordion.children.map((item) => item.querySelectorAll(".hf-model-item").map(nameOf))).toEqual([["setup_53"], ["mito-ft2"], ["mito_ft1"]]);
  // cellmap's count is its own models'.
  expect(page.getElementById("collapse_hf").textContent).toContain("1 / 1");

  // Ticked in its own section, it is submitted as any other.
  const box = accordion.children[1].querySelector("input")!;
  box.checked = true;
  expect(huggingface.payload().selected_hf_models).toEqual(["alice/mito-ft2/mito-ft2"]);

  // Forget asks the route, then the repo's rows, and its section with them, go.
  const asked: string[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: { body?: string }) => {
    asked.push(`${url} ${init?.body ?? ""}`);
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  accordion.children[1].querySelectorAll("button").find((b) => b.textContent === "Forget")!.dispatchEvent({ type: "click" });
  await settled();
  expect(asked).toEqual([`/api/huggingface-models/forget ${JSON.stringify({ repo: "alice/mito-ft2" })}`]);
  expect(titlesNow()).toEqual(["cellmap", "Finetuned here"]);
  expect(huggingface.payload().selected_hf_models).toEqual([]);
});

it("lists each organization's Hugging Face models in a group of its own", async () => {
  setUp("server", CANDIDATES, { ...HF, "ai-hhmi/lmd-vitl": { description: "organelles" } }, [], CATALOG, { hf_orgs: ["cellmap", "ai-hhmi"] });
  const huggingface = await import(/* @vite-ignore */ module("dashboard/models/huggingface.js"));
  huggingface.init();
  page.getElementById("collapse_hf").dispatchEvent({ type: "show.bs.collapse" });
  await settled();
  const groupNames = (bodyId: string) => page.getElementById(bodyId).querySelectorAll(".hf-model-item").map(nameOf);
  expect(groupNames("hfModelsContainer").sort()).toEqual(["mito-aff", "nuc-model"]);
  expect(groupNames("hf_ai_hhmiModelsContainer")).toEqual(["lmd-vitl"]);
  expect(page.getElementById("heading_hf_ai_hhmi").querySelector("button")!.childNodes[0].textContent).toBe("ai-hhmi");

  // A Refresh that lists none of ai-hhmi's: its group hides its search bar
  // and count, as before its first list, rather than keep the old count.
  const controlsOf = (id: string) => page.getElementById(`${id}SearchBar`).parentNode!.parentNode!;
  expect([controlsOf("hf_ai_hhmi").hidden, page.getElementById("hf_ai_hhmiCount").textContent]).toEqual([false, "1 / 1"]);
  vi.stubGlobal("fetch", async () => ({ ok: true, status: 200, json: async () => HF }));
  page.getElementById("hfRefreshBtn").dispatchEvent({ type: "click" });
  await settled();
  expect(groupNames("hf_ai_hhmiModelsContainer")).toEqual([]);
  expect(page.getElementById("hf_ai_hhmiModelsContainer").textContent).toContain("No models found.");
  expect(controlsOf("hf_ai_hhmi").hidden).toBe(true);
  expect([controlsOf("hf").hidden, page.getElementById("hfCount").textContent]).toEqual([false, "2 / 2"]);
});

it("shows on a server every Hugging Face model, or with Runs in the browser those with a browser copy and the ticked ones, by name or by size", async () => {
  // As models/hf_catalog.py lists them: two with a copy that runs in the
  // browser, two known to have none (one of them running), one its listing
  // says nothing of.
  const facts = (size_mb: number, browser_copy: string | null) => ({ formats: ["TorchScript"], finetune_modes: ["full"], size_mb, browser_copy });
  const hf = {
    "cellmap/setup-54": facts(56, "cellmap/onnx-web-models/setup_54"),
    "cellmap/fly-organelles": facts(3192, null),
    "cellmap/jrc-livers": facts(947, null),
    "cellmap/setup-54-2d": facts(16.5, "cellmap/onnx-web-models/setup_54_2d"),
    "cellmap/unknown": { description: "cached before its facts were listed" },
  };
  const candidates = {
    ...CANDIDATES,
    candidates: Object.entries(hf).map(([repo, meta]) => ({ name: repo.split("/")[1], group: "Hugging Face", ticked: repo === "cellmap/jrc-livers", ...meta })),
  };
  setUp("server", candidates, hf, ["cellmap/jrc-livers"]);
  const { rowsOf } = await bothTabs();
  const tabRows = () => page.querySelectorAll("#hfModelAccordion .hf-model-item");
  const onTab = () => tabRows().filter((row) => row.style.display !== "none").map(nameOf);
  const inRanking = () => Object.entries(rowsOf("Hugging Face")).filter(([, row]) => !row.hidden).map(([name]) => name);
  const change = (id: string, set: (el: FakeElement) => void) => {
    const el = page.getElementById(id);
    set(el);
    el.dispatchEvent({ type: "change" });
  };

  // Runs in the browser is unticked to start: a server runs every one.
  const everyOne = ["fly-organelles", "jrc-livers", "setup-54", "setup-54-2d", "unknown"];
  expect(onTab()).toEqual(everyOne);
  expect(inRanking()).toEqual(everyOne);

  // Ticked, fly-organelles is hidden, and jrc-livers, running and ticked,
  // stays, as one its listing says nothing of; by size, the smallest first,
  // the one of no size last.
  change("hfBrowser", (box) => { box.checked = true; });
  change("hfSort", (select) => { select.value = "size"; });
  expect(onTab()).toEqual(["setup-54-2d", "setup-54", "jrc-livers", "unknown"]);
  change("rankHfSort", (select) => { select.value = "size"; });
  expect(inRanking()).toEqual(["setup-54-2d", "setup-54", "jrc-livers", "fly-organelles", "unknown"]);
  // And the other way round, the largest first; the one of no size still last.
  change("rankHfSort", (select) => { select.value = "sizeDown"; });
  expect(inRanking()).toEqual(["fly-organelles", "jrc-livers", "setup-54", "setup-54-2d", "unknown"]);
});

it("shows a model under the name it runs as on both tabs, with what it finds and whether its output separates objects", async () => {
  // As a server lists them (routes/models.py _listed, rank_routes.py): the
  // repo mito-aff runs as mito_aff, its layer's name.
  const aff = { channels: ["mito_aff_z", "mito_aff_y", "mito_aff_x"], output_type: "affinities", voxel_size_nm: [16, 16, 16], input_voxel_size_nm: [16, 16, 16], dims: 3 };
  const nuc = { channels: ["nuc"], output_type: "binary", voxel_size_nm: [8, 8, 8], input_voxel_size_nm: [16, 16, 16], dims: 2 };
  const hf = { "cellmap/mito-aff": { name: "mito_aff", ...aff }, "cellmap/nuc-model": { name: "nuc_model", ...nuc }, "cellmap/bare": {} };
  const candidates = {
    ...CANDIDATES,
    candidates: [
      { name: "mito_aff", group: "Hugging Face", ticked: false, ...aff },
      { name: "nuc_model", group: "Hugging Face", ticked: false, ...nuc },
      { name: "bare", group: "Hugging Face", ticked: false },
    ],
  };
  setUp("server", candidates, hf);
  const { rowsOf } = await bothTabs();
  const tabRows = Object.fromEntries(page.querySelectorAll("#hfModelAccordion .hf-model-item").map((row) => [nameOf(row), row]));
  // What a row says beside its name, and its tags.
  const summary = (row: FakeElement) => row.querySelector("small")?.textContent ?? null;
  const tags = (row: FakeElement) => row.querySelectorAll(".zoo-tag").map((tag) => tag.textContent);

  // One name on both tabs; a listing that gives none, its repo's.
  expect(Object.keys(tabRows).sort()).toEqual(["bare", "mito_aff", "nuc_model"]);
  expect(Object.keys(rowsOf("Hugging Face")).sort()).toEqual(["bare", "mito_aff", "nuc_model"]);
  for (const rows of [tabRows, rowsOf("Hugging Face")]) {
    // An affinity model finds what its channels are named for (mito, not
    // mito_aff); its output's voxel size is said only when it is not the
    // one the model reads (nuc_model's 8 nm).
    expect(summary(rows.mito_aff)).toMatch(/\bmito\b/);
    expect(summary(rows.mito_aff)).not.toContain("mito_aff");
    expect([rows.mito_aff, rows.nuc_model].map((row) => /\b8 nm/.test(summary(row) ?? ""))).toEqual([false, true]);
    // One tag each for what the output is, affinities told apart from scores.
    const [affTags, nucTags] = [tags(rows.mito_aff), tags(rows.nuc_model)];
    expect([affTags.length, nucTags.length]).toEqual([1, 1]);
    expect(affTags[0]).not.toEqual(nucTags[0]);
    // Nothing is said of a model whose listing says nothing.
    expect([summary(rows.bare), tags(rows.bare)]).toEqual([null, []]);
  }
});

it("lists the models with the page where there is no Local Catalog, the first section open; else when a section opens", async () => {
  const asked: string[] = [];
  const listing = () => vi.stubGlobal("fetch", async (url: string) => {
    asked.push(url);
    return { ok: true, status: 200, json: async () => HF };
  });
  const start = async () => {
    const huggingface = await import(/* @vite-ignore */ module("dashboard/models/huggingface.js"));
    huggingface.init();
    await settled();
    return page.querySelectorAll("#hfModelAccordion .hf-model-item").length;
  };
  const open = () => page.getElementById("collapse_hf").className.split(" ").includes("show");

  // The browser's page: nothing else to pick from, so no click is needed.
  setUp("browser", { success: true, volume: null, candidates: [] }, HF, [], { groups: [], ticked: [] });
  listing();
  expect([await start(), open(), asked]).toEqual([2, true, ["/api/huggingface-models"]]);

  // A server with a Local Catalog starts as before: closed, nothing asked.
  asked.length = 0;
  setUp("server", CANDIDATES);
  listing();
  expect([await start(), open(), asked]).toEqual([0, false, []]);
});

// The Models tab with mito_16nm running at 32 nm from the catalog, where it is
// listed twice while it runs (its group's row and "User"'s), and mito-aff from
// Hugging Face at 32,16,16 nm, as the page data and the listing say.
async function runningAtOtherSizes() {
  const hf = { ...HF, "cellmap/mito-aff": { ...HF["cellmap/mito-aff"], run_voxel_size: [32, 16, 16] } };
  setUp("server", CANDIDATES, hf, ["cellmap/mito-aff"], {
    groups: [["cellmap", ["mito_16nm", "nuc_8nm"]], ["User", ["mito_16nm"]]],
    ticked: ["mito_16nm"],
    run_voxel_sizes: { mito_16nm: [32, 32, 32] },
  });
  const tabs = await bothTabs();
  const { submitBody } = await import(/* @vite-ignore */ module("dashboard/models/index.js"));
  const catalogRows = page.querySelectorAll("#modelAccordion .form-check");
  const hfRows = page.querySelectorAll("#hfModelAccordion .hf-model-item");
  const rowOf = (rows: FakeElement[], name: string, nth = 0) => rows.filter((row) => nameOf(row) === name)[nth];
  // A row's box, and the field under it to type a voxel size in.
  const box = (row: FakeElement) => row.querySelector("input")!;
  const field = (row: FakeElement) => row.querySelectorAll("input").find((input) => input.type === "text");
  const tick = (row: FakeElement, on: boolean) => {
    box(row).checked = on;
    box(row).dispatchEvent({ type: "change" });
  };
  const type = (row: FakeElement, text: string) => {
    field(row)!.value = text;
    field(row)!.dispatchEvent({ type: "input" });
  };
  // Whether nothing between `el` and the page hides it.
  const visible = (el: FakeElement) => {
    for (let up: FakeElement | null = el; up; up = up.parentNode) if (up.style.display === "none" || up.hidden) return false;
    return true;
  };
  const sent = () => submitBody([tabs.catalog.payload(), tabs.huggingface.payload()], false);
  return { ...tabs, catalogRows, hfRows, rowOf, field, tick, type, visible, sent };
}

it("runs the ticked catalog and Hugging Face models at the voxel sizes typed under them, and ranks each as it is", async () => {
  const { catalogRows, hfRows, rowOf, field, tick, type, visible, sent, rowsOf } = await runningAtOtherSizes();

  // The running models' fields show the sizes they run at; an unticked row's is hidden.
  expect(field(rowOf(catalogRows, "mito_16nm"))!.value).toBe("32,32,32");
  expect(field(rowOf(hfRows, "mito-aff"))!.value).toBe("32,16,16");
  expect(visible(field(rowOf(hfRows, "mito-aff"))!)).toBe(true);
  expect(visible(field(rowOf(catalogRows, "nuc_8nm"))!)).toBe(false);

  // Ticked, a row shows its field; Submit sends what is typed, trimmed, by
  // the model's name or repo, both lists' in one.
  tick(rowOf(catalogRows, "nuc_8nm"), true);
  expect(visible(field(rowOf(catalogRows, "nuc_8nm"))!)).toBe(true);
  type(rowOf(catalogRows, "nuc_8nm"), "16");
  tick(rowOf(hfRows, "nuc-model"), true);
  type(rowOf(hfRows, "nuc-model"), " 16,8,8 ");
  const body = sent();
  expect(body.selected_hf_models).toEqual(["cellmap/mito-aff", "cellmap/nuc-model"]);
  expect(body.run_voxel_sizes).toEqual({ mito_16nm: "32,32,32", nuc_8nm: "16", "cellmap/mito-aff": "32,16,16", "cellmap/nuc-model": "16,8,8" });

  // The ranking scores a model as it is: none of its rows takes a voxel size.
  for (const row of [...Object.values(rowsOf("Running")), ...Object.values(rowsOf("Hugging Face"))]) {
    expect(field(row)).toBe(undefined);
  }
});

it("sends no voxel size for a field left blank or a row unticked: the model runs at its own", async () => {
  const { huggingface, catalogRows, hfRows, rowOf, field, type, visible, sent } = await runningAtOtherSizes();

  // Blank under one of mito_16nm's rows is blank under the other too.
  type(rowOf(catalogRows, "mito_16nm"), "");
  expect(field(rowOf(catalogRows, "mito_16nm", 1))!.value).toBe("");
  // mito-aff removed from the Loaded models list: unticked, its field hidden.
  huggingface.untick({ hf_id: "cellmap/mito-aff" });
  expect(visible(field(rowOf(hfRows, "mito-aff"))!)).toBe(false);

  const body = sent();
  expect([body.selected_models, body.selected_hf_models]).toEqual([["mito_16nm", "mito_16nm"], []]);
  expect(body.run_voxel_sizes).toEqual({});
});
