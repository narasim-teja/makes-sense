// What the page states about the keyboard: sizes and the chip's measured pace from generated/facts.json (written by
// makes_sense.firmware.web_inputs from the packed inputs and the board's device.toml), the board's name from QMK,
// and the model's counts from the model itself.
import facts from "./generated/facts.json";
import { name } from "./keys";

const kb = (bytes: number) => `${Math.round(bytes / 1000)} KB`; // decimal, as every other page states sizes
const count = (n: number) => n.toLocaleString("en");

export const chip = facts.board;

/** The model's numbers, as the packed model holds them. */
export interface Counts {
  layers: number;
  /** The weights of the layers' seven tables each: what the boards draw, a pixel each. */
  drawn: number;
  /** The symbol table's weights. */
  symbols: number;
  /** The norms' gains. */
  norms: number;
}

/** Beside the project's name. */
export const what = "a small language model that lives in a keyboard";

/** The paragraph beside the headline. */
export const fact = (layers: number) =>
  `A ${name} running a ${layers}-layer transformer (${kb(facts.files["model.bin"].bytes)}) on its own chip, with a ` +
  `${count(facts.words)}-word dictionary. It completes words, fixes typos, lights the keys you will likely press next, ` +
  `and holds Enter before you send something sensitive. This page runs the keyboard's own C code in your browser.`;

/** What the boards under the keys are. */
export const model = ({ layers, drawn, symbols, norms }: Counts) =>
  `Under the keys, the model's ${layers} layers: ${count(drawn)} weights, a pixel each. A pad lights with what its ` +
  `layer keeps for the last letter typed, its key and then its value. The model has ` +
  `${count(drawn + symbols + norms)} parameters in all; its symbol table (${count(symbols)}) and norms ` +
  `(${count(norms)}) are not drawn.`;

/** What the attention rows are. */
export const looks = (layers: number) =>
  `Each row is one of the ${layers} layers. A brighter square means that layer used the letter above it more to guess ` +
  `the next key.`;

/** Model steps as time on the keyboard's chip, at its measured pace. */
export const onChip = (steps: number) =>
  `${steps} model step${steps === 1 ? "" : "s"} (about ${Math.round(steps * chip.ms_per_step)} ms on the keyboard's chip)`;
