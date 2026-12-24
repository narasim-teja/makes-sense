// Look at the page: open it in a headless browser, type at it, and save screenshots of the full page, of ?embed
// (typed into through its field on a phone), and of the two recording frames. For checking by eye; not a test. Serve
// the page first (bun run dev, or vite preview).
//
//   bun tools/shots.ts <url> <folder>
import { mkdirSync } from "node:fs";
import { chromium, type BrowserContextOptions, type Page } from "playwright";

const [url, folder] = process.argv.slice(2);
if (!url || !folder) throw new Error("usage: bun tools/shots.ts <url> <folder>");
mkdirSync(folder, { recursive: true });
const browser = await chromium.launch({ args: ["--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"] });
const at = (flags: string) => `${url}${url.includes("?") ? "&" : "?"}${flags}`;
const PHONE: BrowserContextOptions = { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true };

async function shoot(name: string, address: string, options: BrowserContextOptions, act: (page: Page) => Promise<void>) {
  const context = await browser.newContext({ deviceScaleFactor: 2, ...options });
  const page = await context.newPage();
  const problems: string[] = [];
  page.on("console", (message) => message.type() === "error" && problems.push(message.text()));
  page.on("pageerror", (error) => problems.push(String(error)));
  await page.goto(address, { waitUntil: "networkidle" });
  await act(page);
  await page.screenshot({ path: `${folder}/${name}.png`, fullPage: !address.includes("rec=") });
  console.log(name, problems.length ? `problems: ${problems.join(" | ")}` : "ok");
  await context.close();
}

/** Type as a person does, with a beat after each space: at the chip's pace a key before a fix lands stops it. */
const type = async (page: Page, text: string, delay = 90) => {
  for (const char of text) {
    await page.keyboard.press(char === " " ? "Space" : char);
    await page.waitForTimeout(char === " " ? 3 * delay : delay);
  }
};
const desktop = (width = 1600, height = 900): BrowserContextOptions => ({ viewport: { width, height } });

await shoot("full-desktop", url, desktop(), (page) => page.waitForTimeout(7000));
await shoot("full-suggest", at("rec"), desktop(), async (page) => {
  await page.waitForTimeout(2600);
  await type(page, "the keybaord fixes slips. see you tomorr");
  await page.waitForTimeout(1500);
});
await shoot("full-held", at("rec"), desktop(), async (page) => {
  await page.waitForTimeout(2600);
  await type(page, "my pin is 4921");
  await page.keyboard.press("Enter");
  await page.waitForTimeout(800);
});
await shoot("full-phone", url, PHONE, (page) => page.waitForTimeout(7000));
await shoot("embed-desktop", at("embed"), desktop(760, 420), (page) => page.waitForTimeout(7000));
await shoot("embed-phone-typing", at("embed"), PHONE, async (page) => {
  await page.waitForTimeout(1500);
  await page.tap("#field");
  await type(page, "i think teh keybaord can finish the docu");
  await page.waitForTimeout(1500);
  if (!(await page.isVisible("#accept"))) console.log("embed-phone-typing: no Tab button while a suggestion is shown");
  const value = await page.inputValue("#field");
  if (value) console.log(`embed-phone-typing: the field kept "${value}"`);
});
await shoot("rec-16x9", at("rec=16x9"), desktop(1600, 900), async (page) => {
  await page.waitForTimeout(2600);
  await type(page, "it fixes teh slips and finishes the docu");
  await page.waitForTimeout(1500);
});
await shoot("rec-1x1", at("rec=1x1"), desktop(1200, 1200), async (page) => {
  await page.waitForTimeout(2600);
  await type(page, "it fixes teh slips and finishes the docu");
  await page.waitForTimeout(1500);
});

// The embed never fetches three.js: the 3D scene is a chunk of its own.
{
  const page = await browser.newPage();
  const fetched: string[] = [];
  page.on("request", (request) => fetched.push(request.url()));
  await page.goto(at("embed"), { waitUntil: "networkidle" });
  const scene = fetched.filter((address) => /scene|three/.test(address));
  console.log("embed fetches the 3D scene:", scene.length ? scene.join(" ") : "no");
  // Esc lets go: after it, Tab moves focus instead of being taken for a suggestion.
  await page.keyboard.press("a");
  await page.keyboard.press("Escape");
  await page.keyboard.press("Tab");
  console.log("after Esc, Tab moved focus to:", await page.evaluate(() => document.activeElement?.id || document.activeElement?.tagName));
  await page.close();
}
await browser.close();
