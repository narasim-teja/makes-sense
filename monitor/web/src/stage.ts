// The world's life on the page: its clock, the press being held on it, and what the page shows of it.
// React reads `state` and calls the verbs; the scene is told of every frame without going through React.

import type { Place } from "./link";
import type { BoardName } from "./pose";
import type { Mark, Scene } from "./scene";
import { type Land, OPEN, type Press, STEP_MS, type World } from "./world";

export interface State {
  land: Land;
  press: Press;
  /** The steps the press still has to run, of world.pressSteps. */
  left: number;
  fast: boolean;
  /** The world stands still. The monitor around it can still be turned and opened. */
  paused: boolean;
  open: boolean;
  board: BoardName | null;
  /** The browser draws the monitor as an object. If not there is only its picture, and nothing to open. */
  solid: boolean;
  /** Whether anything draws the world yet, or can. */
  screen: "coming" | "here" | "failed";
}

/** What the page shows while the world is on its way. */
export const beginning: State = {
  land: "mountain",
  press: "none",
  left: 0,
  fast: false,
  paused: false,
  open: false,
  board: null,
  solid: true,
  screen: "coming",
};

/** What draws the world: the 3D scene, or a flat picture where there is no WebGL. */
export type Screen = Pick<Scene, "show" | "light" | "arrive" | "setOpen" | "roll" | "look" | "draw" | "dispose">;
export type MarkListener = (marks: Mark[], strength: number) => void;

export const FAST = 16; // times the monitor's own pace
const FRAME_MS = 1000 / 30; // the monitor shows 14 to 23 frames a second
const SPILL_MS = 400;
const LATEST_MS = 250; // a page that was away does not catch up

export class Stage {
  state: State;
  onMarks: MarkListener = () => {};
  private readonly listeners = new Set<() => void>();
  private screen: Screen | null = null;
  private since = 0; // ms the world has lived past its last step
  private owed = FRAME_MS;
  private clock = 0;
  private spilt = -Infinity;
  private before = 0;
  private ticking = 0;

  constructor(
    readonly world: World,
    place: Place,
    page: Pick<State, "solid" | "paused">,
  ) {
    this.state = { ...beginning, ...page };
    this.visit(place.land);
    this.go(place);
  }

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };
  snapshot = (): State => this.state;

  private set(change: Partial<State>): void {
    this.state = { ...this.state, ...change };
    for (const listener of this.listeners) listener();
  }

  attach(screen: Screen): () => void {
    this.screen = screen;
    screen.arrive(this.state.open, this.state.board);
    this.renew();
    this.set({ screen: "here" });
    this.before = performance.now();
    const tick = (now: number) => {
      this.ticking = requestAnimationFrame(tick);
      this.live(Math.min(now - this.before, LATEST_MS));
      this.before = now;
    };
    this.ticking = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(this.ticking);
      this.screen = null;
      screen.dispose();
      this.set({ screen: "coming" });
    };
  }

  /** Has all of the world shown again at the next frame, though it may be standing still. */
  private renew(): void {
    this.owed = FRAME_MS;
    this.spilt = -Infinity;
    this.screen?.light(this.world.lit());
  }

  private live(ms: number): void {
    if (!this.state.paused) this.pass(ms);
    if (this.owed >= FRAME_MS) {
      this.owed %= FRAME_MS;
      this.world.frame(this.since, this.clock);
      this.screen?.show(this.world);
      this.spill();
    }
    this.screen?.draw(ms);
  }

  /** Time goes by in the world. */
  private pass(ms: number): void {
    this.clock += ms;
    this.owed += ms;
    this.since += ms * (this.state.fast ? FAST : 1);
    let { press, left } = this.state;
    while (this.since >= STEP_MS) {
      this.world.step(press);
      this.since -= STEP_MS;
      if (press !== "none" && --left <= 0) press = "none";
      this.screen?.light(this.world.lit());
    }
    if (press !== this.state.press || left !== this.state.left) this.set({ press, left });
  }

  /** The light the screen throws on the bench: the mean colour of its sky and its land. */
  private spill(): void {
    if (this.clock < this.spilt + SPILL_MS) return;
    this.spilt = this.clock;
    const colours = this.world.colours().slice();
    const sum = [0, 0, 0];
    let many = 0;
    for (const layer of ["sky", "land"] as const) {
      const inks = this.world.layer(layer);
      for (let i = 0; i < inks.length; i += 97) {
        if (inks[i] === OPEN) continue;
        many++;
        for (let k = 0; k < 3; k++) sum[k] += colours[3 * inks[i] + k];
      }
    }
    document.documentElement.style.setProperty("--spill", `rgb(${sum.map((v) => Math.round(v / many)).join(" ")})`);
  }

  // ---- what a visitor can do

  /** Goes to a place an address names, on arriving and after. A world already there lives on. */
  go({ land, open, board }: Place): void {
    if (land !== this.state.land) this.visit(land);
    if (!this.state.solid) return; // nothing to open
    this.open(open);
    if (open) this.look(board);
  }

  /** As a short press on the monitor: it lasts the same number of steps. It needs time to pass, so it ends a pause. */
  press(press: Press): void {
    this.set({ press, left: this.world.pressSteps, paused: false });
  }

  visit(land: Land): void {
    this.world.start(land);
    this.world.step("none");
    this.since = 0;
    this.renew();
    this.set({ land, press: "none", left: 0 });
  }

  /** Hurrying ends a pause too. */
  hurry(fast: boolean): void {
    this.set({ fast, paused: this.state.paused && !fast });
  }

  pause(paused: boolean): void {
    this.set({ paused });
  }

  /** Opens or shuts the monitor. `told`: a hand has already moved it. */
  open(open: boolean, told = false): void {
    if (!told) this.screen?.setOpen(open);
    if (!open) this.screen?.look(null);
    if (open !== this.state.open || (!open && this.state.board))
      this.set({ open, board: open ? this.state.board : null });
  }

  /** Opens or shuts it by a share of the way, as the page around it scrolls. That leaves a board, too. */
  roll(by: number): void {
    if (!this.state.solid) return;
    if (this.state.board) this.look(null);
    this.screen?.roll(by);
  }

  /** The object could not be drawn after all, or no longer can be. */
  flatten(): void {
    this.set({ solid: false, open: false, board: null });
  }

  /** Nor could the picture alone. */
  fail(): void {
    this.set({ screen: "failed" });
  }

  look(board: BoardName | null): void {
    this.screen?.look(board);
    this.set({ board });
  }
}
