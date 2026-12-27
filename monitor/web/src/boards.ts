// The model laid out as four boards, one for each thing it decides: every weight is a pixel, and a
// row of them is what one unit reads. Pure numbers, for scene.ts to draw.

import { boardNames, type Part } from "./pose";
import type { Matrix, World } from "./world";

export interface Board {
  name: string;
  /** What this part of the model decides. */
  says: string;
  /** Its matrices, by their place in the model (tiles.chip.blob.shapes). */
  matrices: number[];
}

export const boards: Board[] = [
  { name: "Weather", says: "Rain, wind, warmth and the lake's level, one step on.", matrices: [0, 1, 2] },
  { name: "Plants", says: "What each strip of ground grows, drinks and loses.", matrices: [6, 7, 8, 9, 10] },
  { name: "Animals", says: "What each animal senses, and what it does about it.", matrices: [3, 4, 5, 11, 12] },
  { name: "Fates", says: "Who is caught, who has young, who wanders in.", matrices: [13, 14, 15, 16, 17] },
];

/** What is labelled on the open monitor: the world's parts hang their names below, the model's stand on top. */
export interface Label {
  part: Part;
  name: string;
  below: boolean;
  /** Where on the part the name points, in half screens from its middle; x is towards the edge nearer the eye. */
  at: [number, number];
  /** Which pages show it: a phone has room for the few that tell the story. */
  on: "all" | "wide" | "phone";
}

export const labelled: Label[] = [
  { part: "case", name: "Glass", below: true, at: [1, -1.08], on: "all" },
  { part: "land", name: "Living land", below: true, at: [0.15, -1], on: "wide" },
  { part: "lake", name: "Water", below: true, at: [1, -1], on: "wide" },
  { part: "farLand", name: "Far land", below: true, at: [0.97, -0.1], on: "wide" },
  { part: "sky", name: "Sky", below: true, at: [1, -1], on: "all" },
  { part: "chip", name: "The chip", below: false, at: [-1, 1], on: "all" },
  ...boards.map((b, k): Label => ({ part: boardNames[k], name: b.name, below: false, at: [-1, 1], on: "wide" })),
  { part: "fates", name: "The model", below: false, at: [-1, 1], on: "phone" },
];

const GAP = 6;

/** A board as four bytes a pixel: how large the weight is, then its unit's place (low, high), then 255 where there is one. */
export interface Drawn {
  width: number;
  height: number;
  pixels: Uint8Array;
  weights: number;
}

/** Shelves of matrices, each pushed to one side of the board (1: right): the side an open monitor leaves in view. */
function placed(
  all: Matrix[],
  width: number,
  side: 1 | -1,
): { at: [number, number][]; height: number; shelves: number } {
  const at: [number, number][] = [];
  const row: number[] = []; // the shelf each stands on
  const used = [GAP];
  let y = GAP,
    tall = 0;
  for (const m of all) {
    let shelf = used.length - 1;
    if (used[shelf] > GAP && used[shelf] + m.columns + GAP > width) {
      shelf = used.push(GAP) - 1;
      y += tall + GAP;
      tall = 0;
    }
    at.push([used[shelf], y]);
    row.push(shelf);
    used[shelf] += m.columns + GAP;
    tall = Math.max(tall, m.rows);
  }
  return {
    at: at.map(([x, top], k) => [side > 0 ? x + width - used[row[k]] : x, top]),
    height: y + tall + GAP,
    shelves: used.length,
  };
}

export function drawn(world: World, board: Board, shape: number, side: 1 | -1 = 1): Drawn {
  const all = board.matrices.map((k) => world.matrix(k));
  const widest = Math.max(...all.map((m) => m.columns)) + 2 * GAP;
  let best = { width: widest, height: 0, at: [] as [number, number][], size: Infinity, worth: Infinity };
  for (let width = widest; width < 4 * widest; width++) {
    const p = placed(all, width, side);
    const size = Math.max(width / shape, p.height); // the smaller, the larger each weight can be drawn
    const worth = size * (1 + 0.05 * p.shelves); // and a row reads in the order the model runs
    if (worth < best.worth) best = { width, size, worth, ...p };
  }
  const height = Math.ceil(best.size),
    width = Math.ceil(best.size * shape);
  const left = side > 0 ? width - best.width : 0,
    top = Math.floor((height - best.height) / 2);
  const pixels = new Uint8Array(4 * width * height);
  let weights = 0;
  all.forEach((m, k) => {
    const [x0, y0] = best.at[k];
    // against the matrix's own usual size, so a matrix of small weights is not a dark one
    const usual = Math.sqrt(m.weights.reduce((sum, w) => sum + w * w, 0) / m.weights.length);
    for (let row = 0; row < m.rows; row++)
      for (let column = 0; column < m.columns; column++) {
        const to = 4 * ((top + y0 + row) * width + left + x0 + column),
          unit = m.unit + row;
        pixels[to] = Math.min(255, Math.round((Math.abs(m.weights[row * m.columns + column]) / (2.5 * usual)) * 255));
        pixels[to + 1] = unit & 255;
        pixels[to + 2] = unit >> 8;
        pixels[to + 3] = 255;
      }
    weights += m.weights.length;
  });
  return { width, height, pixels, weights };
}
