import { expect, test } from "bun:test";
import { Motion } from "../src/motion";

// the little of a browser that it asks
Object.assign(globalThis, {
  window: globalThis,
  matchMedia: () => ({ matches: false }),
  document: { documentElement: { scrollHeight: 800 } },
  innerHeight: 800,
});

test("the page around it can roll it open part of the way, and back", () => {
  const told: boolean[] = [];
  const canvas = new EventTarget() as HTMLCanvasElement;
  const motion = new Motion(canvas, { opened: (open) => void told.push(open), sided: () => {} });
  motion.roll(0.3);
  motion.advance(5000);
  expect(motion.open).toBeCloseTo(0.3);
  motion.roll(0.9);
  motion.advance(5000);
  expect(motion.open).toBe(1);
  motion.roll(-1);
  motion.advance(5000);
  expect(motion.open).toBe(0);
  motion.dispose();
  expect(told).toEqual([false, true, false]);
});

/** Turns the wheel over the monitor: whether the page took it from the browser, and how far the monitor then opens. */
function wheel(ctrlKey: boolean) {
  const canvas = new EventTarget();
  const motion = new Motion(canvas as HTMLCanvasElement, { opened: () => {}, sided: () => {} });
  const event = Object.assign(new Event("wheel", { cancelable: true }), { ctrlKey, deltaY: 400, deltaMode: 0 });
  canvas.dispatchEvent(event);
  motion.advance(1000);
  motion.dispose();
  return { taken: event.defaultPrevented, open: motion.open };
}

test("the wheel opens the monitor", () => {
  const { taken, open } = wheel(false);
  expect(taken).toBe(true);
  expect(open).toBeGreaterThan(0.3);
});

test("a pinch, or the wheel with ctrl, is left to the browser to zoom with", () => {
  expect(wheel(true)).toEqual({ taken: false, open: 0 });
});
