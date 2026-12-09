// Painting as a new user does it, in the Neuroglancer the app embeds
// (web/neuroglancer.lock): Start painting, then a Ctrl+drag over the viewer
// paints an object, with no key pressed and no question answered; Background,
// and the next Ctrl+drag paints background. Each stroke arrives at the paint
// route as a PUT and reads back with its value in it. finetune.spec.ts writes
// its chunk itself, so it passes whatever the viewer can do; this is the test
// that fails when a bump of the lock renames a tool, changes how the viewer
// writes, or moves what the dashboard reaches for in it
// (static/js/lib/viewer-bridge.js).
//
// Opt-in with E2E=1 (see playwright.config.ts): it reads a public dataset
// from S3 and a model from Hugging Face. The model computes nothing the test
// waits for, so it takes well under a minute.
import { expect, test, type Page } from "@playwright/test";

const DATASET =
  process.env.E2E_DATASET ??
  "https://janelia-cosem-datasets.s3.amazonaws.com/jrc_mus-liver/jrc_mus-liver.zarr/recon-1/em/fibsem-uint8";
/** The 2D mito student, as finetune.spec.ts: the volume is made on its grid. */
const MODEL = process.env.E2E_FINETUNE_MODEL ?? "setup_53_2d";

/** The label values in the chunk at `path`, as the page reads it back. */
async function valuesIn(page: Page, path: string): Promise<number[]> {
  return page.evaluate(async (path) => [...new Set(new Uint8Array(await (await fetch(path)).arrayBuffer()))].sort(), path);
}

test.describe("painting with Neuroglancer's brush", () => {
  test.skip(process.env.E2E !== "1", "set E2E=1 to run the end-to-end tests (needs the network)");

  test("Start painting, then a Ctrl+drag paints an object; Background, then background", async ({ page }) => {
    await page.goto(`./?dataset=${encodeURIComponent(DATASET)}&model=${MODEL}`);
    await expect(page.locator('html[data-session="restored"]')).toBeAttached({ timeout: 180_000 });

    await page.locator("#finetune-tab").click();
    await expect(page.locator("#modelSelect option")).toHaveCount(1, { timeout: 60_000 });
    await expect(page.locator("#createVolumeBtn")).toBeEnabled({ timeout: 60_000 });
    await page.locator("#createVolumeBtn").click();
    // The brush is armed on Object once the layer is in the viewer.
    await expect(page.locator("#brushObjectBtn")).toHaveClass(/active/, { timeout: 60_000 });
    await expect(page.locator("#brushStatus")).toHaveText("The brush paints object.");
    // With a layer to paint in, Start painting makes way for the brush strip.
    await expect(page.locator("#createVolumeBtn")).toBeHidden();

    const viewer = page.frameLocator("#my_iframe");
    const box = (await viewer.locator(".neuroglancer-rendered-data-panel").first().boundingBox())!;
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    /** A Ctrl+drag `dy` below the panel's centre; the chunk it was written to. */
    const stroke = async (dy: number) => {
      const written = page.waitForRequest((r) => r.method() === "PUT" && /\/paint\/vol-[^/]+\/annotation\/s0\/[\d.]+$/.test(new URL(r.url()).pathname), { timeout: 60_000 });
      await page.mouse.move(x - 30, y + dy);
      await page.keyboard.down("Control");
      await page.mouse.down();
      await page.mouse.move(x + 30, y + dy + 10, { steps: 12 });
      await page.mouse.up();
      await page.keyboard.up("Control");
      return new URL((await written).url()).pathname;
    };

    // The first stroke paints: no Shift+A, and no "write to this source?".
    const chunk = await stroke(0);
    await expect.poll(() => valuesIn(page, chunk)).toEqual([0, 2]);

    await page.locator("#brushBackgroundBtn").click();
    await expect(page.locator("#brushBackgroundBtn")).toHaveClass(/active/);
    await stroke(40);
    await expect.poll(() => valuesIn(page, chunk)).toEqual([0, 1, 2]);

    // Undo takes the background stroke back, in the viewer and in the store.
    await page.locator("#brushUndoBtn").click();
    await expect.poll(() => valuesIn(page, chunk)).toEqual([0, 2]);

    // The size is the viewer's brush size.
    await page.locator("#brushSize").fill("9");
    await page.locator("#brushSize").dispatchEvent("change");
    await expect(viewer.locator('input[type="number"]').last()).toHaveValue("9");

    // An object id typed is what Object paints next.
    await page.locator("#brushValue").fill("7");
    await page.locator("#brushValue").dispatchEvent("change");
    await expect(page.locator("#brushStatus")).toHaveText("The brush paints object 7.");
    await stroke(80);
    await expect.poll(() => valuesIn(page, chunk)).toEqual([0, 2, 7]);
    // The field shows what the brush paints: 1 under Background, and Object
    // goes back to the object it held.
    await page.locator("#brushBackgroundBtn").click();
    await expect(page.locator("#brushValue")).toHaveValue("1");
    await page.locator("#brushObjectBtn").click();
    await expect(page.locator("#brushValue")).toHaveValue("7");
    // 1 typed there is Background, with no button clicked.
    await page.locator("#brushValue").fill("1");
    await page.locator("#brushValue").dispatchEvent("change");
    await expect(page.locator("#brushBackgroundBtn")).toHaveClass(/active/);

    // Pick, then a click on the first stroke: the brush paints its object again.
    await page.locator("#brushPickBtn").click();
    await expect(page.locator("#brushStatus")).toContainText("Click a painted voxel");
    await page.mouse.click(x, y + 5);
    await expect(page.locator("#brushValue")).toHaveValue("2");
    await expect(page.locator("#brushObjectBtn")).toHaveClass(/active/);
    await page.locator("#brushValue").fill("7");
    await page.locator("#brushValue").dispatchEvent("change");
    await page.locator("#brushBackgroundBtn").click();

    // Erase paints 0, which takes paint away: the same stroke again takes
    // most of object 7 with it (the viewer samples a drag as it comes, so two
    // drags alike need not cover the very same voxels).
    const sevens = () => page.evaluate(async (path) => new Uint8Array(await (await fetch(path)).arrayBuffer()).filter((v) => v === 7).length, chunk);
    const painted = await sevens();
    await page.locator("#brushEraseBtn").click();
    await expect(page.locator("#brushStatus")).toHaveText("The brush erases.");
    await stroke(80);
    await expect.poll(sevens).toBeLessThan(painted / 2);
    await page.locator("#brushBackgroundBtn").click();

    // Fill arms Neuroglancer's flood fill, keeping what it paints.
    await page.locator("#brushTool").selectOption("fill");
    await expect(page.locator("#brushSize")).toBeHidden();
    await expect(page.locator("#brushMaxFill")).toHaveValue("10000");
    await expect(page.locator("#brushStatus")).toHaveText("Ctrl+click fills with background.");
    await expect(viewer.getByText("Flood fill tool").last()).toBeVisible();

    // Another paint layer keeps the brush's size, where its own was back at 3.
    await page.locator("#brushTool").selectOption("disk");
    await page.locator("#paintLayers > summary").click();
    await page.locator("#newPaintLayerBtn").click();
    await expect(page.locator("#brushObjectBtn")).toHaveClass(/active/);
    await page.waitForTimeout(3500);  // two of the strip's looks at the viewer
    await expect(page.locator("#brushSize")).toHaveValue("9");

    // So do layers the viewer builds again (a model picked or served pushes it a state).
    type Rebuilt = { state: { toJSON(): unknown; restoreState(json: unknown): void }; layerManager: { managedLayers: { layer?: { brushRadius?: { value: number } } }[] } };
    const radii = () => page.evaluate(() => {
      const built = (document.querySelector<HTMLIFrameElement>("#my_iframe")!.contentWindow as unknown as { viewer: Rebuilt }).viewer;
      return built.layerManager.managedLayers.map((managed) => managed.layer?.brushRadius?.value).filter((radius) => radius !== undefined);
    });
    await page.evaluate(() => {
      const { state } = (document.querySelector<HTMLIFrameElement>("#my_iframe")!.contentWindow as unknown as { viewer: Rebuilt }).viewer;
      // As the page builds a layer anew (Use this model's new volume): with no brush of its own.
      const json = JSON.parse(JSON.stringify(state.toJSON(), (key, value) => (/brush/i.test(key) ? undefined : value))) as { layers: unknown[] };
      state.restoreState({ ...json, layers: [] });
      state.restoreState(json);
    });
    expect(await radii()).not.toContain(9);
    await expect.poll(radii, { timeout: 10_000 }).toContain(9);
    await page.waitForTimeout(3500);
    await expect(page.locator("#brushSize")).toHaveValue("9");

    // The first Train of a model shows what it will train with, in the
    // settings dialog, instead of starting; the line under Train says it too.
    // The Train step is folded until it is wanted.
    await page.locator("#trainStepSection > summary").click();
    await expect(page.locator("#trainSummaryText")).toContainText("epochs");
    await page.locator("#startFinetuningBtn").click();
    await expect(page.locator("#trainSettingsModal")).toBeVisible();
    await expect(page.locator("#trainConfirmBtn")).toHaveText("Train");
  });
});
