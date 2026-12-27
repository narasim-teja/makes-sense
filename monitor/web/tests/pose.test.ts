import { expect, test } from "bun:test";
import {
  boardNames,
  depth,
  depths,
  fit,
  outline,
  type Part,
  type Point,
  RAD,
  resting,
  SCREEN,
  turned,
  view,
} from "../src/pose";
import { layers } from "../src/world";

test("open or shut, the picture's layers keep their order in depth, and the model stands behind them", () => {
  for (const open of [0, 0.3, 1]) {
    const inOrder: Part[] = [...layers, "case"];
    const z = inOrder.map((part) => depth(part, open));
    expect(z).toEqual([...z].sort((a, b) => a - b));
  }
  const behind = ["sky", "chip", ...boardNames, "back"].map((part) => depths[part as Part][1]);
  expect(behind).toEqual([...behind].sort((a, b) => b - a));
});

test("the whole monitor fits its room, at any opening and on any page", () => {
  for (const room of [
    { width: 1300, height: 640 },
    { width: 340, height: 420 },
  ])
    for (const open of [0, 0.2, 0.6, 1]) {
      const pose = resting(open, room.height > room.width, -1);
      const { distance, shift } = fit(outline(open), pose, room, 1500);
      const at = outline(open)
        .map((p) => turned(p, pose))
        .map(([x, y, z]) => [(1500 * x) / (distance - z) + shift[0], (-1500 * y) / (distance - z) + shift[1]]);
      for (const [x, y] of at) {
        expect(Math.abs(x)).toBeLessThanOrEqual(room.width / 2 + 0.01);
        expect(Math.abs(y)).toBeLessThanOrEqual(room.height / 2 + 0.01);
      }
      const used = Math.max(
        (Math.max(...at.map((p) => p[0])) - Math.min(...at.map((p) => p[0]))) / room.width,
        (Math.max(...at.map((p) => p[1])) - Math.min(...at.map((p) => p[1]))) / room.height,
      );
      expect(used).toBeGreaterThan(0.99);
    }
});

test("a board looked at alone is whole and faces the eye", () => {
  const page = { width: 1300, height: 640 },
    focal = 2100,
    still = { yaw: 0, pitch: 0 };
  for (const last of boardNames) {
    const { pose, seen } = view(
      { open: 1, side: 1, near: 1, last, arriving: 0, hand: still, drift: still },
      page,
      focal,
    );
    expect(Math.abs(pose.yaw)).toBeLessThan(15 * RAD);
    for (const x of [-1, 1])
      for (const y of [-1, 1]) {
        const corner: Point = [(x * SCREEN.width) / 2, (y * SCREEN.height) / 2, depth(last, 1)];
        const [px, py, pz] = turned(corner, pose);
        expect(Math.abs((focal * px) / (seen.distance - pz) + seen.shift[0])).toBeLessThanOrEqual(page.width / 2);
        expect(Math.abs((-focal * py) / (seen.distance - pz) + seen.shift[1])).toBeLessThanOrEqual(page.height / 2);
      }
  }
});

test("however far it is turned, every part still faces the eye", () => {
  for (const page of [
    { width: 1300, height: 640 },
    { width: 366, height: 380 },
  ])
    for (const open of [0, 0.25, 0.5, 0.75, 1])
      for (const yaw of [-3, 0, 3])
        for (const pitch of [-1, 0, 1]) {
          const standing = {
            open,
            side: 1 as const,
            near: 0,
            last: boardNames[0],
            arriving: 0,
            drift: { yaw: 0, pitch: 0 },
          };
          const { pose, seen } = view({ ...standing, hand: { yaw, pitch } }, page, 2100);
          const eye = pose.pivot + seen.distance * Math.cos(pose.yaw) * Math.cos(pose.pitch); // its depth in the monitor's room
          expect(eye).toBeGreaterThan(depth("case", open));
        }
});
