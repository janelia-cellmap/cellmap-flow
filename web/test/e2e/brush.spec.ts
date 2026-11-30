// The brush itself, in the Neuroglancer the app embeds (web/neuroglancer.lock):
// a new annotation volume, Shift+A for the brush its layer binds to A, a
// Ctrl+drag over the viewer, "Yes" to Neuroglancer's question about writing,
// a second Ctrl+drag, and the stroke arrives at the paint route as a PUT and
// reads back with painted voxels in it. finetune.spec.ts writes its chunk
// itself, so it passes whatever the viewer can do; this is the test that
// fails when a bump of the lock renames a tool, moves the Draw tab or changes
// how the viewer writes.
//
// Opt-in with E2E=1 (see playwright.config.ts): it reads a public dataset
// from S3 and a model from Hugging Face. The model computes nothing the test
// waits for, so it takes well under a minute.
import { expect, test } from "@playwright/test";

const DATASET =
  process.env.E2E_DATASET ??
  "https://janelia-cosem-datasets.s3.amazonaws.com/jrc_mus-liver/jrc_mus-liver.zarr/recon-1/em/fibsem-uint8";
/** The 2D mito student, as finetune.spec.ts: the volume is made on its grid. */
const MODEL = process.env.E2E_FINETUNE_MODEL ?? "setup_53_2d";

test.describe("painting with Neuroglancer's brush", () => {
  test.skip(process.env.E2E !== "1", "set E2E=1 to run the end-to-end tests (needs the network)");

  test("a Ctrl+drag with the brush writes the stroke to the paint store", async ({ page }) => {
    await page.goto(`./?dataset=${encodeURIComponent(DATASET)}&model=${MODEL}`);
    await expect(page.locator('html[data-session="restored"]')).toBeAttached({ timeout: 180_000 });

    await page.locator("#finetune-tab").click();
    await expect(page.locator("#modelSelect option")).toHaveCount(1, { timeout: 60_000 });
    await expect(page.locator("#createVolumeBtn")).toBeEnabled({ timeout: 60_000 });
    await page.locator("#createVolumeBtn").click();
    await expect(page.locator("#finetuneLog")).toHaveValue(/Created annotation volume/, { timeout: 60_000 });

    const viewer = page.frameLocator("#my_iframe");
    // The layer is selected with its panel on the Draw tab, where the brush is.
    await expect(viewer.getByRole("button", { name: "Random" })).toBeVisible({ timeout: 60_000 });

    const panel = viewer.locator(".neuroglancer-rendered-data-panel").first();
    const box = (await panel.boundingBox())!;
    const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
    const stroke = async () => {
      await page.mouse.move(x - 30, y);
      await page.keyboard.down("Control");
      await page.mouse.down();
      await page.mouse.move(x + 30, y + 10, { steps: 12 });
      await page.mouse.up();
      await page.keyboard.up("Control");
    };

    // Shift+A activates the tool bound to A. The first stroke only asks
    // whether to write, and is dropped; the one after "Yes" paints.
    // (A click first, so that the key goes to the viewer's frame.)
    await page.mouse.click(x, y);
    await page.keyboard.press("Shift+A");
    await stroke();
    await viewer.getByRole("button", { name: "Yes" }).click({ timeout: 30_000 });

    const written = page.waitForRequest((r) => r.method() === "PUT" && /\/paint\/vol-[^/]+\/annotation\/s0\/[\d.]+$/.test(new URL(r.url()).pathname), { timeout: 120_000 });
    await stroke();
    const chunk = new URL((await written).url()).pathname;

    const painted = await page.evaluate(async (path) => {
      const response = await fetch(path);
      return { status: response.status, nonzero: new Uint8Array(await response.arrayBuffer()).some((v) => v !== 0) };
    }, chunk);
    expect(painted).toEqual({ status: 200, nonzero: true });
  });
});
