import { describe, expect, test } from "bun:test";
import { boards, drawn } from "../src/boards";
import golden from "../src/generated/golden.json";
import { lands, layers, OPEN, type Press, presses, World } from "../src/world";

const read = async (name: string) =>
  new Uint8Array(await Bun.file(new URL(`../public/${name}`, import.meta.url)).arrayBuffer());
const [wasm, model] = await Promise.all([read("world.wasm"), read("model.bin")]);
const named = Object.keys(presses) as Press[];

describe("the world in the browser", () => {
  for (const { land, hash } of golden.worlds)
    test(`${land} is the Python rule's after ${golden.buttons.length} steps, to the last bit`, () => {
      const world = new World(wasm, model);
      world.start(land as (typeof lands)[number]);
      for (const button of golden.buttons) world.step(named[Number(button)]);
      expect(world.hash).toBe(hash);
    });

  for (const land of lands)
    test(`${land}: its layers laid over one another are the monitor's picture`, () => {
      const world = new World(wasm, model);
      world.start(land);
      let rained = 0,
        dark = 0;
      for (let round = 0; round < 24; round++) {
        for (let k = 0; k < 97; k++) world.step(round % 4 === 1 ? "rain" : round % 4 === 3 ? "call" : "none");
        world.frame(70 * (round % 4), 1000 * round);
        const stacked = new Uint8Array(world.width * world.height).fill(OPEN);
        for (const layer of layers) {
          const inks = world.layer(layer);
          let any = 0;
          for (let i = 0; i < inks.length; i++)
            if (inks[i] !== OPEN) {
              stacked[i] = inks[i];
              any++;
            }
          if (layer === "falling" && any) rained++;
        }
        const whole = world.whole();
        let wrong = 0;
        for (let i = 0; i < whole.length; i++) wrong += Number(whole[i] !== stacked[i]);
        expect(wrong).toBe(0);
        const hour = (world.time % world.day) / world.day;
        dark += Number(hour < 0.2 || hour > 0.8);
      }
      expect(rained).toBeGreaterThan(0);
      expect(dark).toBeGreaterThan(0);
    });
});

describe("the model's boards", () => {
  const world = new World(wasm, model);
  test("every matrix is on one board, and every weight is a pixel", () => {
    expect(boards.flatMap((b) => b.matrices).sort((a, b) => a - b)).toEqual(
      Array.from({ length: world.matrices }, (_, k) => k),
    );
    const all = boards.map((b) => drawn(world, b, world.width / world.height));
    expect(all.reduce((sum, b) => sum + b.weights, 0)).toBe(golden.weights);
    for (const b of all) {
      let pixels = 0;
      for (let i = 3; i < b.pixels.length; i += 4) pixels += Number(b.pixels[i] === 255);
      expect(pixels).toBe(b.weights);
    }
  });
  test("its units light with the step, and differently under a press", () => {
    world.start("mountain");
    for (let k = 0; k < 9; k++) world.step("none");
    const other = new World(wasm, model);
    other.start("mountain");
    for (let k = 0; k < 8; k++) other.step("none");
    other.step("rain");
    expect(Math.max(...world.lit())).toBeGreaterThan(50);
    expect([...other.lit()]).not.toEqual([...world.lit()]);
  });
});
