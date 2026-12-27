// The monitor's program, running here: a thin layer over world.wasm (see wasm/web.c). It is the C the
// monitor's chip runs, on the same bytes of model.

import sizes from "./generated/sizes.json";

/** A press, as the model reads it: one of five numbers that say what is being done to the world. */
export const presses = { none: 0, rain: 1, sun: 2, seeds: 3, call: 4 } as const;
export type Press = keyof typeof presses;

/** The lands, in the model's order. */
export const lands = ["mountain", "desert", "island", "snowfield"] as const;
export type Land = (typeof lands)[number];

/** The picture's layers from the back, as web.h names them. */
export const layers = [
  "sky",
  "clouds",
  "farLand",
  "nearLand",
  "lake",
  "land",
  "birds",
  "lane0",
  "lane1",
  "lane2",
  "trees",
  "grass",
  "falling",
] as const;
export type Layer = (typeof layers)[number];

/** What an open pixel of a layer holds in place of an ink. */
export const OPEN = 255;
/** The ms of the world's time from one step to the next, as the monitor keeps it. */
export const STEP_MS = sizes.stepMs;

type Fn = (...args: number[]) => number;

export class World {
  readonly width: number;
  readonly height: number;
  readonly inks: number;
  /** The row the far water begins at. */
  readonly water: number;
  /** Steps in a day, and how many a short press lasts. */
  readonly day: number;
  readonly pressSteps: number;
  /** Hidden and output units of the whole model, each with a place in `lit`. */
  readonly units: number;
  private readonly call: Record<string, Fn>;
  private readonly memory: WebAssembly.Memory;

  constructor(wasm: Uint8Array, model: Uint8Array) {
    const instance = new WebAssembly.Instance(new WebAssembly.Module(wasm as BufferSource), {});
    this.call = instance.exports as unknown as Record<string, Fn>;
    this.memory = instance.exports.memory as WebAssembly.Memory;
    this.call._initialize();
    if (model.length > this.call.web_blob_room()) throw new Error("the model does not fit");
    this.bytes(this.call.web_blob(), model.length).set(model);
    this.width = this.call.web_width();
    this.height = this.call.web_height();
    this.inks = this.call.web_inks();
    this.water = this.call.web_water();
    this.day = this.call.web_day();
    this.pressSteps = this.call.web_press_steps();
    this.units = this.call.web_units();
    if (!this.units || this.call.web_layers() !== layers.length) throw new Error("world.wasm is not this page's");
  }

  private bytes(at: number, length: number): Uint8Array {
    return new Uint8Array(this.memory.buffer, at, length);
  }

  /** A new world. Without a seed, the one the monitor begins with. */
  start(land: Land, seed = 0): void {
    this.call.web_start(lands.indexOf(land), seed);
  }

  step(press: Press): void {
    this.call.web_step(presses[press]);
  }

  /** The step count: a day is `day` steps from midnight. */
  get time(): number {
    return this.call.web_time();
  }

  get hash(): number {
    return this.call.web_hash() >>> 0;
  }

  /** The moment the layers and colours below are of: ms after the last step, and a clock for rain, stars and wings. */
  frame(ms: number, clock: number): void {
    this.call.web_frame(Math.round(ms), Math.round(clock));
  }

  /** An ink a pixel, row by row; good until the next call. */
  layer(layer: Layer): Uint8Array {
    return this.bytes(this.call.web_layer(layers.indexOf(layer)), this.width * this.height);
  }

  whole(): Uint8Array {
    return this.bytes(this.call.web_whole(), this.width * this.height);
  }

  /** Red, green and blue of each ink. */
  colours(): Uint8Array {
    return this.bytes(this.call.web_colours(), 3 * this.inks);
  }

  /** How strongly each unit fired in the last step, 0 to 255. */
  lit(): Uint8Array {
    return this.bytes(this.call.web_lit(), this.units);
  }

  /** One of the model's matrices: a row for each unit, a column for each thing it reads. */
  matrix(layer: number): Matrix {
    const rows = this.call.web_rows(layer);
    const columns = this.call.web_columns(layer);
    const weights = new Float32Array(rows * columns);
    for (let row = 0; row < rows; row++)
      for (let column = 0; column < columns; column++)
        weights[row * columns + column] = this.call.web_weight(layer, row, column);
    return { rows, columns, weights, unit: this.call.web_unit_from(layer) };
  }

  get matrices(): number {
    return this.call.web_model_layers();
  }
}

export interface Matrix {
  rows: number;
  columns: number;
  weights: Float32Array;
  /** Its first unit's place in `lit`. */
  unit: number;
}
