// Where the monitor's parts stand, closed and pulled apart, and how it is turned to be looked at.
// Pure numbers, in the picture's own pixels: the screen is 480 wide, 270 high, its glass at z = 0.

import type { Layer } from "./world";

export const SCREEN = { width: 480, height: 270 };
export const BEZEL = { side: 5, chin: 13 };

export const boardNames = ["weather", "plants", "animals", "fates"] as const;
export type BoardName = (typeof boardNames)[number];
export type Part = Layer | BoardName | "case" | "chip" | "back";

/** Each part's place in depth: [closed, open]. Closed, the world is a box behind the glass. */
export const depths: Record<Part, [number, number]> = {
  case: [0, 210],
  falling: [-2, 165],
  grass: [-4, 140],
  trees: [-10, 105],
  lane2: [-22, 65],
  lane1: [-32, 35],
  lane0: [-42, 5],
  birds: [-52, -25],
  land: [-58, -55],
  lake: [-84, -110],
  nearLand: [-112, -165],
  farLand: [-140, -220],
  clouds: [-172, -275],
  sky: [-200, -330],
  chip: [-12, -640],
  weather: [-13, -810],
  plants: [-13, -970],
  animals: [-13, -1130],
  fates: [-13, -1290],
  back: [-14, -1430],
};

export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));
export const depth = (part: Part, open: number) => mix(depths[part][0], depths[part][1], open);

export const RAD = Math.PI / 180;
export interface Pose {
  /** Turned about the upright axis, then tipped towards the eye; radians. */
  yaw: number;
  pitch: number;
  /** The depth it turns about. */
  pivot: number;
}

/** How it stands when nobody is turning it. `side`: 1 with its right edge nearer, -1 with its left. */
export function resting(open: number, tall: boolean, side: 1 | -1): Pose {
  const wide = { yaw: mix(-8, -53, open), pitch: mix(1.5, 11, open) };
  const high = { yaw: mix(-6, -34, open), pitch: mix(1.5, 35, open) }; // on a phone the line climbs the screen
  const { yaw, pitch } = tall ? high : wide;
  return { yaw: side * yaw * RAD, pitch: pitch * RAD, pivot: mix(-40, (depths.case[1] + depths.back[1]) / 2, open) };
}

/** One of the model's boards, looked at alone. */
const facing = (board: BoardName, open: number): Pose => ({
  yaw: -10 * RAD,
  pitch: 4 * RAD,
  pivot: depth(board, open),
});

export type Point = [number, number, number];

/** A point of the monitor as the eye has it: x right, y up, z towards the eye, about the pivot. */
export function turned([x, y, z]: Point, pose: Pose): Point {
  const d = z - pose.pivot;
  const cy = Math.cos(pose.yaw),
    sy = Math.sin(pose.yaw),
    cp = Math.cos(pose.pitch),
    sp = Math.sin(pose.pitch);
  const x1 = x * cy + d * sy,
    z1 = -x * sy + d * cy;
  return [x1, y * cp - z1 * sp, y * sp + z1 * cp];
}

const corners = (z: number): Point[] => {
  const w = SCREEN.width / 2 + BEZEL.side,
    top = SCREEN.height / 2 + BEZEL.side,
    bottom = -SCREEN.height / 2 - BEZEL.chin;
  return [
    [-w, top, z],
    [w, top, z],
    [-w, bottom, z],
    [w, bottom, z],
  ];
};

/** The corners of a part the size of the screen. */
const plate = (z: number): Point[] =>
  [-1, 1].flatMap((x) => [-1, 1].map((y): Point => [(x * SCREEN.width) / 2, (y * SCREEN.height) / 2, z]));

/** The corners that have to be in view. */
export const outline = (open: number): Point[] => [
  ...corners(depth("case", open)),
  ...(open > 0 ? corners(depth("back", open)) : []),
];

export interface Fit {
  /** From the eye to the pivot. */
  distance: number;
  /** Where the eye's axis meets the page, from the room's middle, in page pixels. */
  shift: [number, number];
}

/** The nearest the eye can be with every point inside a room of the page; `focal` is the lens in page pixels. */
export function fit(points: Point[], pose: Pose, room: { width: number; height: number }, focal: number): Fit {
  const seen = points.map((p) => turned(p, pose));
  const box = (distance: number) => {
    const xs = seen.map(([x, , z]) => (focal * x) / (distance - z)),
      ys = seen.map(([, y, z]) => (focal * y) / (distance - z));
    return [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  };
  let near = Math.max(...seen.map(([, , z]) => z)) + 1,
    far = 60000;
  for (let k = 0; k < 40; k++) {
    const middle = (near + far) / 2,
      [left, right, low, high] = box(middle);
    if (right - left <= room.width && high - low <= room.height) far = middle;
    else near = middle;
  }
  const [left, right, low, high] = box(far);
  return { distance: far, shift: [-(left + right) / 2, (low + high) / 2] };
}

/** The most the pointer passing by turns it, and what it turns through as it arrives. */
export const DRIFT = { yaw: 3.5 * RAD, pitch: 2 * RAD };
const ARRIVES = 12 * RAD;
/** How far before the nearest part the eye is kept, so that no part is seen quite edge on. */
const CLEAR = 240;

interface Turn {
  yaw: number;
  pitch: number;
}

/** All that says how the monitor stands at a moment (motion.ts). */
export interface Standing {
  /** 0 shut, 1 pulled apart. */
  open: number;
  /** 1 opened with its right edge nearer the eye, -1 with its left. */
  side: 1 | -1;
  /** 1 while `last`, one of the model's boards, is looked at alone. */
  near: number;
  last: BoardName;
  /** 1 as the page begins, 0 once it has arrived. */
  arriving: number;
  /** What a hand has added to how it rests, and what the pointer passing by has. */
  hand: Turn;
  drift: Turn;
}

/** How it is turned at that moment, and where the eye is so that all of it is in the room. */
export function view(at: Standing, page: { width: number; height: number }, focal: number): { pose: Pose; seen: Fit } {
  const { open } = at,
    tall = page.height > page.width * 0.9;
  const room = { width: page.width - 12, height: page.height - 12 - 48 * open }; // open, the names want a line above and below
  const rest = resting(open, tall, at.side);
  const whole = fit(outline(open), rest, room, focal);
  // room enough for all it does unasked: arriving, and following the pointer
  for (const yaw of [-DRIFT.yaw - at.side * at.arriving * ARRIVES, DRIFT.yaw])
    for (const pitch of [-DRIFT.pitch, DRIFT.pitch]) {
      const swayed = { ...rest, yaw: rest.yaw + yaw * (1 - open), pitch: rest.pitch + pitch * (1 - open) };
      whole.distance = Math.max(whole.distance, fit(outline(open), swayed, room, focal).distance);
    }
  if (tall) whole.shift[1] += 0.18 * (1 - open) * Math.max(0, room.height - room.width * 0.6); // nearer the words under it

  const alone = facing(at.last, open),
    one = at.near > 0 ? fit(plate(depth(at.last, open)), alone, room, focal) : whole;
  const t = at.near * at.near * (3 - 2 * at.near),
    calm = 1 - 0.6 * open;
  const yaw = mix(rest.yaw, alone.yaw, t) + at.hand.yaw + at.drift.yaw * calm - at.side * at.arriving * ARRIVES;
  const pitch = mix(rest.pitch, alone.pitch, t) + at.hand.pitch + at.drift.pitch * calm;
  const pivot = mix(rest.pivot, alone.pivot, t),
    distance = mix(whole.distance, one.distance, t);
  const tipped = clamp(pitch, -20 * RAD, 50 * RAD);
  // the eye stays before the nearest part: past that it would see it from behind
  const front = mix(depth("case", open), depth(at.last, open), t) + CLEAR;
  const most = Math.acos(clamp((front - pivot) / (distance * Math.cos(tipped)), Math.cos(80 * RAD), 1));
  return {
    pose: { yaw: clamp(yaw, -most, most), pitch: tipped, pivot },
    seen: { distance, shift: [mix(whole.shift[0], one.shift[0], t), mix(whole.shift[1], one.shift[1], t)] },
  };
}
