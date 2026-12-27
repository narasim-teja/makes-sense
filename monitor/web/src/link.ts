// What the page's address says: a land, and how far in to look. "#island", "#snowfield+open", "#desert+weather".

import { type BoardName, boardNames } from "./pose";
import { type Land, lands } from "./world";

export interface Place {
  land: Land;
  open: boolean;
  board: BoardName | null;
}

export function read(hash: string): Place {
  const words = hash.replace(/^#/, "").toLowerCase().split("+");
  const board = boardNames.find((name) => words.includes(name)) ?? null;
  return {
    land: lands.find((name) => words.includes(name)) ?? "mountain",
    open: board !== null || words.includes("open"),
    board,
  };
}

/** The address of a place; the one a visitor arrives at is the page's own. */
export function written({ land, open, board }: Place): string {
  const words = [...(land === "mountain" ? [] : [land]), ...(board ? [board] : open ? ["open"] : [])];
  return words.length ? `#${words.join("+")}` : "";
}
