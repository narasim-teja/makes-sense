// Write src/generated/board.json: where every key of a board sits and what it is.
//
//   bun tools/layout.ts [board]          (default keychron_v1_ansi_encoder)
//
// Positions and sizes come from QMK's description of the keyboard, in key units (1 is one ordinary key, 19.05 mm).
// What each key is comes from the board's keymap, first layer. Needs QMK in makes_sense/firmware/qmk_firmware
// (python -m makes_sense.firmware.build setup fetches it).
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";

const board = process.argv[2] ?? "keychron_v1_ansi_encoder";
const firmware = new URL("../../firmware/", import.meta.url).pathname;
const device = readFileSync(`${firmware}boards/${board}/device.toml`, "utf8");
const qmk = /qmk_keyboard\s*=\s*"([^"]+)"/.exec(device)?.[1];
if (!qmk) throw new Error("device.toml has no qmk_keyboard");

const described = JSON.parse(readFileSync(`${firmware}qmk_firmware/keyboards/${qmk}/keyboard.json`, "utf8"));
const [layoutName, layout] = Object.entries(described.layouts)[0] as [string, { layout: any[] }];

const keymap = readFileSync(`${firmware}boards/${board}/keymap/keymap.c`, "utf8");
const first = new RegExp(`=\\s*${layoutName}\\(([\\s\\S]*?)\\),\\s*\\n\\s*\\[`).exec(keymap)?.[1];
if (!first) throw new Error(`no ${layoutName}(...) layer in keymap.c`);
// Split on commas that are not inside brackets: MO(MAC_FN) is one key.
const codes = first.split(/,(?![^()]*\))/).map((code) => code.trim()).filter(Boolean);
if (codes.length !== layout.layout.length) {
  throw new Error(`${codes.length} keys in the keymap, ${layout.layout.length} in QMK's layout`);
}

const keys = layout.layout.map((key, i) => ({ x: key.x, y: key.y, w: key.w ?? 1, h: key.h ?? 1, code: codes[i] }));
const out = {
  board,
  name: described.keyboard_name ?? board,
  encoder: (described.encoder?.rotary?.length ?? 0) > 0,
  keys,
};
mkdirSync(new URL("../src/generated/", import.meta.url), { recursive: true });
writeFileSync(new URL("../src/generated/board.json", import.meta.url), JSON.stringify(out, null, 1) + "\n");
console.log(`${keys.length} keys of ${out.name} (${layoutName})`);
