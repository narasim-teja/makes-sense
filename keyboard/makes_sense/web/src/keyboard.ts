// The keyboard's own C, running here: a thin layer over keyboard.wasm (wasm/web.c). It is typed at as the chip is,
// and the text field it types into (desk.c) is the line the page shows. Beside that it hands over what the page
// draws: the model's weights, what it did with the last typed character, and each decision as the keyboard traced it.

export interface Packed {
  wasm: Uint8Array;
  model: Uint8Array;
  words: Uint8Array;
  guard: Uint8Array;
}

/** A key that is not a character. "enter-modified" is Enter with Cmd, Ctrl or Alt. */
export type Key = "backspace" | "tab" | "enter" | "enter-modified" | "other";
const KEYS: Record<Key, number> = { backspace: 0, tab: 1, enter: 2, "enter-modified": 3, other: 4 }; // desk_key_t

export type Mode = "off" | "ghost" | "tab";
const MODES: Record<Mode, number> = { off: 0, ghost: 1, tab: 2 }; // kb_mode_t

/** One decision, as kb_trace reports it (keyboard.h lists what `detail`, `a` and `b` are for each event). */
export interface Trace {
  event: string;
  detail: string;
  a: number;
  b: number;
  /** Model steps taken since the keyboard opened, when it was traced. */
  steps: number;
}

/** The text field: its text, how many of its last characters are selected, and which the keyboard typed. */
export interface Field {
  text: string;
  selection: number;
  byKeyboard: Uint8Array;
}

export interface Lit {
  letter: string;
  chance: number;
  /** How bright the firmware lights it, up to 255. */
  level: number;
}

/** What the model did with the last typed character it read. Lists per layer run first layer first. */
export interface Scope {
  /** The character at each position it held then; null for the start of text. */
  chars: (string | null)[];
  /** Each layer's attention over those positions, averaged over its heads. */
  looks: number[][];
  /** What each layer kept for the character: its key, then its value. */
  kept: number[][];
}

export interface Shape {
  symbols: number;
  layers: number;
  width: number;
  heads: number;
}

const TRACE_BYTES = 84; // web.c's trace_t: event[16], detail[56], a, b, steps
type Fn = (...args: number[]) => number;

export class Keyboard {
  readonly shape: Shape;
  private readonly call: Record<string, Fn>;
  private readonly memory: WebAssembly.Memory;
  private readonly inputs: [number, number, number];

  constructor(packed: Packed) {
    const instance = new WebAssembly.Instance(new WebAssembly.Module(packed.wasm as BufferSource), {});
    this.call = instance.exports as unknown as Record<string, Fn>;
    this.memory = instance.exports.memory as WebAssembly.Memory;
    this.call._initialize();
    // Views are made at each read: memory that grows leaves an old one detached.
    this.inputs = [this.copy(packed.model), this.copy(packed.words), this.copy(packed.guard)];
    this.reset();
    this.shape = {
      symbols: this.call.web_symbols(),
      layers: this.call.web_layers(),
      width: this.call.web_width(),
      heads: this.call.web_heads(),
    };
  }

  /** Start again: an empty field, the keyboard as it is when plugged in. */
  reset(): void {
    if (!this.call.web_open(...this.inputs)) throw new Error("the packed model, word list or guard is not usable");
  }

  setMode(mode: Mode): void {
    this.call.web_set_mode(MODES[mode]);
  }

  /** A printable ASCII character typed at `now` (ms). True if it passed to the field. */
  char(char: string, now: number): boolean {
    return this.call.web_char(char.charCodeAt(0), now >>> 0) === 0;
  }

  /** Any other key. True if it passed to the field. */
  key(key: Key, now: number): boolean {
    return this.call.web_key(KEYS[key], now >>> 0) === 0;
  }

  /** One call of kb_work; returns how many model steps it took (0 or 1). */
  work(now: number): number {
    return this.call.web_work(now >>> 0);
  }

  get steps(): number {
    return this.call.web_steps() >>> 0;
  }

  get showing(): boolean {
    return Boolean(this.call.web_showing());
  }

  get offering(): boolean {
    return Boolean(this.call.web_offering());
  }

  get holding(): boolean {
    return Boolean(this.call.web_holding());
  }

  field(): Field {
    const length = this.call.web_length();
    return {
      text: this.ascii(this.call.web_text(), length),
      selection: this.call.web_selection(),
      byKeyboard: new Uint8Array(this.memory.buffer, this.call.web_typed_by_keyboard(), length).slice(),
    };
  }

  /** The likeliest next letters, up to three, likeliest first. */
  light(): Lit[] {
    const count = this.call.web_light();
    const letters = new Uint8Array(this.memory.buffer, this.call.web_light_letters(), 3);
    const chances = new Float32Array(this.memory.buffer, this.call.web_light_chances(), 3);
    const levels = new Uint8Array(this.memory.buffer, this.call.web_light_levels(), 3);
    return Array.from({ length: count }, (_, i) => ({
      letter: String.fromCharCode(97 + letters[i]),
      chance: chances[i],
      level: levels[i],
    }));
  }

  /** The decisions traced since the last call, oldest first. */
  traces(): Trace[] {
    const taken: Trace[] = [];
    for (let at = this.call.web_trace_take(); at; at = this.call.web_trace_take()) {
      const view = new DataView(this.memory.buffer, at, TRACE_BYTES);
      taken.push({
        event: this.cString(at, 16),
        detail: this.cString(at + 16, 56),
        a: view.getInt32(72, true),
        b: view.getInt32(76, true),
        steps: view.getUint32(80, true),
      });
    }
    return taken;
  }

  /** Every weight of each layer's seven tables, a signed byte each: one list per layer. */
  layerWeights(): Int8Array[] {
    return Array.from({ length: this.shape.layers }, (_, layer) => {
      const at = this.call.web_layer_weights(layer);
      return new Int8Array(this.memory.buffer, at, this.call.web_layer_weights_count()).slice();
    });
  }

  /** The symbol table, which is also the output layer. */
  symbolWeights(): Int8Array {
    return new Int8Array(this.memory.buffer, this.call.web_symbol_weights(), this.shape.symbols * this.shape.width).slice();
  }

  /** What the model did with the last typed character of the line, or null before one was read. */
  scope(): Scope | null {
    const count = this.call.web_scope_count();
    if (!count) return null;
    const chars = new Uint8Array(this.memory.buffer, this.call.web_scope_chars(), count);
    const each = (read: (layer: number) => number, length: number) =>
      Array.from({ length: this.shape.layers }, (_, layer) => Array.from(new Float32Array(this.memory.buffer, read(layer), length)));
    return {
      chars: Array.from(chars, (code) => (code ? String.fromCharCode(code) : null)),
      looks: each((layer) => this.call.web_scope_looks(layer), count),
      kept: each((layer) => this.call.web_scope_kept(layer), 2 * this.shape.width),
    };
  }

  /** The keyboard's own numbers, for what the page says about it. */
  get rules(): { pauseMs: number; holdMs: number; fixAt: number } {
    return { pauseMs: this.call.web_pause_ms(), holdMs: this.call.web_hold_ms(), fixAt: this.call.web_fix_at() };
  }

  private copy(bytes: Uint8Array): number {
    const at = this.call.web_alloc(bytes.length);
    new Uint8Array(this.memory.buffer, at, bytes.length).set(bytes);
    return at;
  }

  private ascii(at: number, length: number): string {
    return String.fromCharCode(...new Uint8Array(this.memory.buffer, at, length));
  }

  private cString(at: number, most: number): string {
    const bytes = new Uint8Array(this.memory.buffer, at, most);
    const end = bytes.indexOf(0);
    return String.fromCharCode(...bytes.subarray(0, end < 0 ? most : end));
  }
}
