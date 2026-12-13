// The board's keys: where they sit (generated/board.json, from QMK) and which key a character or a named key is on.
// US layout, as the firmware assumes.
import board from "./generated/board.json";

export interface BoardKey {
  x: number;
  y: number;
  w: number;
  h: number;
  /** QMK's name for the key, from the board's keymap. */
  code: string;
  /** What is printed on it. */
  legend: string;
  /** A letter, digit or mark key, as against a modifier or function key. */
  typing: boolean;
}

// QMK name -> [legend, the characters it types without and with Shift].
const TYPING: Record<string, [string, string]> = {
  KC_GRV: ["`", "`~"], KC_MINS: ["-", "-_"], KC_EQL: ["=", "=+"], KC_LBRC: ["[", "[{"], KC_RBRC: ["]", "]}"],
  KC_BSLS: ["\\", "\\|"], KC_SCLN: [";", ";:"], KC_QUOT: ["'", "'\""], KC_COMM: [",", ",<"], KC_DOT: [".", ".>"],
  KC_SLSH: ["/", "/?"], KC_SPC: ["", " "],
};
"abcdefghijklmnopqrstuvwxyz".split("").forEach((c) => (TYPING[`KC_${c.toUpperCase()}`] = [c.toUpperCase(), c + c.toUpperCase()]));
"1234567890".split("").forEach((c, i) => (TYPING[`KC_${c}`] = [c, c + "!@#$%^&*()"[i]]));

const OTHER: Record<string, string> = {
  KC_ESC: "esc", KC_TAB: "tab", KC_CAPS: "caps", KC_LSFT: "shift", KC_RSFT: "shift", KC_LCTL: "ctrl", KC_RCTL: "ctrl",
  KC_LOPT: "opt", KC_LCMD: "cmd", KC_RCMD: "cmd", KC_ENT: "enter", KC_BSPC: "delete", KC_DEL: "del", KC_PGUP: "pgup",
  KC_PGDN: "pgdn", KC_HOME: "home", KC_UP: "↑", KC_DOWN: "↓", KC_LEFT: "←", KC_RGHT: "→", KC_MUTE: "",
};

// The keys the page names, by the name a Press carries.
const NAMED: Record<string, string> = {
  backspace: "KC_BSPC", tab: "KC_TAB", enter: "KC_ENT", left: "KC_LEFT", right: "KC_RGHT",
};

export const name = board.name;
export const hasKnob = board.encoder;

export const keys: BoardKey[] = board.keys.map((key) => {
  const typing = TYPING[key.code];
  const legend = typing ? typing[0] : (OTHER[key.code] ?? (key.code.startsWith("MO(") ? "fn" : ""));
  return { ...key, legend, typing: Boolean(typing) };
});

/** The knob sits where QMK's layout has a key for pressing it; it is drawn as a knob. */
export const knobAt = hasKnob ? keys.findIndex((key) => key.code === "KC_MUTE" && key.y === 0 && key.x > 14) : -1;

const byChar = new Map<string, number>();
keys.forEach((key, index) => {
  for (const char of TYPING[key.code]?.[1] ?? "") byChar.set(char, index);
});

/** The key that types `char`, or the key a name in NAMED stands for. -1 if the board has none. */
export function keyFor(char: string): number {
  return char.length === 1 ? (byChar.get(char) ?? -1) : keys.findIndex((key) => key.code === NAMED[char]);
}

/** What pressing key `index` alone does on this page: types a character, or is a key the page acts on. Null for the rest. */
export function pressed(index: number): { char: string } | "backspace" | "enter" | "tab" | null {
  const code = keys[index]?.code;
  const typed = TYPING[code]?.[1][0];
  if (typed) return { char: typed };
  return code === "KC_BSPC" ? "backspace" : code === "KC_ENT" ? "enter" : code === "KC_TAB" ? "tab" : null;
}

/** The board's size in key units. */
export const extent = {
  w: Math.max(...keys.map((key) => key.x + key.w)),
  h: Math.max(...keys.map((key) => key.y + key.h)),
};
