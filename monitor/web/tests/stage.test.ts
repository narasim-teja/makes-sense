import { beforeEach, expect, test } from "bun:test";
import type { Place } from "../src/link";
import { type Screen, Stage } from "../src/stage";
import { STEP_MS, World } from "../src/world";

const read = async (name: string) =>
  new Uint8Array(await Bun.file(new URL(`../public/${name}`, import.meta.url)).arrayBuffer());
const [wasm, model] = await Promise.all([read("world.wasm"), read("model.bin")]);

// the little of a browser that the stage touches: its next frame, and a colour set on the page
let next: FrameRequestCallback = () => {};
let now = 0;
Object.assign(globalThis, {
  requestAnimationFrame: (frame: FrameRequestCallback) => {
    next = frame;
    return 1;
  },
  cancelAnimationFrame: () => {
    next = () => {};
  },
  document: { documentElement: { style: { setProperty: () => {} } } },
});
const pass = (ms: number) => {
  for (const end = now + ms; now < end; ) {
    now += 50;
    next(now);
  }
};

const home: Place = { land: "mountain", open: false, board: null };
const staged = (place: Place, page = { solid: true, paused: false }) => new Stage(new World(wasm, model), place, page);

/** A screen that only counts what it is given. */
function counting() {
  const seen = { shown: 0, lit: 0, drawn: 0 };
  const screen: Screen = {
    show: () => void seen.shown++,
    light: () => void seen.lit++,
    draw: () => void seen.drawn++,
    arrive: () => {},
    setOpen: () => {},
    roll: () => {},
    look: () => {},
    dispose: () => {},
  };
  return { seen, screen };
}

beforeEach(() => {
  now = performance.now();
});

test("an address leads to the same place on arriving and after", () => {
  const places: Place[] = [
    { land: "island", open: true, board: null },
    { land: "desert", open: true, board: "fates" },
    { land: "desert", open: false, board: null },
    home,
  ];
  const stage = staged(home);
  for (const place of places) {
    expect(staged(place).state).toMatchObject(place);
    stage.go(place);
    expect(stage.state).toMatchObject(place);
  }
});

test("an address in the land the page is in leaves its world living", () => {
  const stage = staged(home);
  stage.world.step("rain");
  const { hash } = stage.world;
  stage.go({ ...home, open: true });
  expect(stage.world.hash).toBe(hash);
});

test("with no 3D, no address opens the monitor", () => {
  const place: Place = { land: "island", open: true, board: "plants" };
  const stage = staged(place, { solid: false, paused: false });
  const shut = { land: "island", open: false, board: null };
  expect(stage.state).toMatchObject(shut);
  stage.go(place);
  expect(stage.state).toMatchObject(shut);
});

test("paused, the world stands still, is still shown, and its monitor can still be moved", () => {
  const stage = staged(home, { solid: true, paused: true });
  const { seen, screen } = counting();
  const { time } = stage.world;
  stage.attach(screen);
  pass(8 * STEP_MS);
  expect(stage.world.time).toBe(time);
  expect(seen).toMatchObject({ shown: 1, lit: 1 });
  expect(seen.drawn).toBeGreaterThan(8);

  stage.visit("island"); // another land is shown, and stands still too
  pass(8 * STEP_MS);
  expect(seen).toMatchObject({ shown: 2, lit: 2 });

  stage.pause(false);
  const from = stage.world.time;
  pass(8 * STEP_MS);
  expect(stage.world.time).toBeGreaterThan(from + 6);
});

test("a press and hurrying need time to pass, so they end a pause", () => {
  const stage = staged(home, { solid: true, paused: true });
  stage.hurry(false);
  expect(stage.state.paused).toBe(true);
  stage.hurry(true);
  expect(stage.state.paused).toBe(false);
  stage.pause(true);
  stage.press("rain");
  expect(stage.state).toMatchObject({ paused: false, press: "rain", left: stage.world.pressSteps });
});

test("a monitor that can no longer be drawn is shut, and the next screen is waited for", () => {
  const stage = staged({ land: "island", open: true, board: "plants" });
  const detach = stage.attach(counting().screen);
  expect(stage.state.screen).toBe("here");
  stage.flatten();
  detach();
  expect(stage.state).toMatchObject({ land: "island", solid: false, open: false, board: null, screen: "coming" });
});
