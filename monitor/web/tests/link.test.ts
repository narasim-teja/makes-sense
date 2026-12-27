import { expect, test } from "bun:test";
import { read, written } from "../src/link";
import { boardNames } from "../src/pose";
import { lands } from "../src/world";

test("every place has an address that leads back to it", () => {
  for (const land of lands)
    for (const [open, board] of [[false, null], [true, null], ...boardNames.map((b) => [true, b] as const)] as const) {
      const place = { land, open, board };
      expect(read(written(place))).toEqual(place);
    }
});

test("an address that says nothing known is the first page", () => {
  expect(read("#moon+teapot")).toEqual({ land: "mountain", open: false, board: null });
});
