// The tab the dashboard opens on (cellmap_flow/dashboard/static/js/dashboard/
// opening-tab.js), the one rule of both modes: Models while GET
// /api/models/loaded lists no model (or does not answer), Processing once it
// lists one; and a tab opened by hand before the answer is left open.
import { fileURLToPath } from "node:url";
import { afterAll, expect, it, vi } from "vitest";

const OPENING_TAB = fileURLToPath(new URL("../../../cellmap_flow/dashboard/static/js/dashboard/opening-tab.js", import.meta.url));

afterAll(() => {
  vi.unstubAllGlobals();
});

it("opens Models with no model loaded, Processing with one, and leaves a tab opened by hand", async () => {
  let answer: () => Promise<unknown> = async () => ({ ok: true, status: 200, json: async () => ({ success: true, models: [] }) });
  let openedByHand = false;
  const opened: string[] = [];
  vi.stubGlobal("fetch", () => answer());
  vi.stubGlobal("document", {
    querySelector: (selector: string) => (selector === "#myTab .nav-link.active" && openedByHand ? {} : null),
    getElementById: (id: string) => ({ id }),
  });
  vi.stubGlobal("bootstrap", { Tab: { getOrCreateInstance: (tab: { id: string }) => ({ show: () => opened.push(tab.id) }) } });

  // The module opens a tab as it loads.
  const { openFirstTab } = (await import(/* @vite-ignore */ OPENING_TAB)) as { openFirstTab: () => Promise<void> };
  await vi.waitFor(() => expect(opened).toEqual(["model-tab"]));

  answer = async () => ({ ok: true, status: 200, json: async () => ({ success: true, models: [{ name: "mito", status: "starting" }] }) });
  await openFirstTab();
  expect(opened.at(-1)).toBe("processing-tab");

  answer = () => Promise.reject(new TypeError("Failed to fetch"));
  await openFirstTab();
  expect(opened.at(-1)).toBe("model-tab");

  openedByHand = true;
  await openFirstTab();
  expect(opened).toHaveLength(3);
});
