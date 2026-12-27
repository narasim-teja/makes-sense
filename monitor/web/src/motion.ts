// What moves the monitor: a hand dragging it, the arrow keys, the wheel, the pointer passing by, and the page
// asking for it to be opened or for one board. It keeps how the monitor stands (pose.ts, Standing) and eases it there.

import { type BoardName, clamp, DRIFT, RAD, type Standing } from "./pose";

/** How far a hand turns it before it begins to open, and how much further opens it whole. */
const OPENS_AT = 24 * RAD,
  OPENS_OVER = 26 * RAD;
const WHEEL_RESTS_MS = 160;

export interface Told {
  /** A hand has opened it, or shut it. */
  opened(open: boolean): void;
  /** It is about to open to this side. */
  sided(side: 1 | -1): void;
}

export class Motion implements Standing {
  open = 0;
  side: 1 | -1 = 1;
  near = 0;
  last: BoardName = "weather";
  arriving = 1;
  hand = { yaw: 0, pitch: 0 };
  drift = { yaw: 0, pitch: 0 };
  private openTo = 0;
  private board: BoardName | null = null;
  private driftTo = { yaw: 0, pitch: 0 };
  private settling = 0;
  private holding: { id: number; x: number; y: number; moved: boolean } | null = null;
  private readonly still = matchMedia("(prefers-reduced-motion: reduce)");
  private readonly stop = new AbortController();

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly told: Told,
  ) {
    if (this.still.matches) this.arriving = 0;
    this.listen();
  }

  dispose(): void {
    this.stop.abort();
    clearTimeout(this.settling);
  }

  // ---- asked for by the page

  /** Stands at once as a visitor finds it. */
  arrive(open: boolean, board: BoardName | null): void {
    this.open = this.openTo = Number(open);
    this.look(board);
    this.near = Number(board !== null);
    if (open) this.arriving = 0;
  }

  setOpen(open: boolean): void {
    this.openTo = Number(open);
    if (!open) this.board = null;
  }

  /** Rolls it a share of the way open (or shut, below 0), and leaves it there. */
  roll(by: number): void {
    this.openTo = clamp(this.openTo + by, 0, 1);
    this.told.opened(this.openTo > 0.5);
  }

  look(board: BoardName | null): void {
    if (board !== this.board) this.hand = { yaw: 0, pitch: 0 };
    this.board = board;
    if (board) this.last = board;
  }

  /** Moves everything on by ms. */
  advance(ms: number): void {
    const ease = (rate: number) => this.eased(ms, rate);
    this.open += (this.openTo - this.open) * ease(this.holding ? 9 : 3.4);
    if (Math.abs(this.openTo - this.open) < 0.0005) this.open = this.openTo;
    this.near += (Number(this.board !== null) - this.near) * ease(5);
    if (this.near < 0.001 && !this.board) this.near = 0;
    this.arriving -= this.arriving * ease(2.2);
    for (const axis of ["yaw", "pitch"] as const) {
      this.drift[axis] += (this.driftTo[axis] - this.drift[axis]) * ease(4);
      // what was turned to open it has done its work
      if (!this.holding && this.openTo > 0 && this.open < 0.985) this.hand[axis] -= this.hand[axis] * ease(3);
    }
  }

  /** The share of its way a thing goes in ms; all of it at once for who asked for less motion. */
  eased(ms: number, rate: number): number {
    return this.still.matches ? 1 : 1 - Math.exp((-ms / 1000) * rate);
  }

  // ---- by hand

  /** The arrow keys: turns it by so many degrees. */
  nudge(yaw: number, pitch: number): void {
    this.turn(yaw * RAD, pitch * RAD);
    if (this.between) this.decide(true);
  }

  private get between(): boolean {
    return !this.board && this.openTo > 0 && this.openTo < 1;
  }

  private decide(open: boolean): void {
    this.openTo = Number(open);
    this.told.opened(open);
  }

  private turn(yaw: number, pitch: number): void {
    const { hand } = this;
    hand.yaw += yaw;
    hand.pitch = clamp(hand.pitch + pitch, -14 * RAD, 26 * RAD);
    if (this.board) hand.yaw = clamp(hand.yaw, -38 * RAD, 38 * RAD);
    else if (this.openTo === 1) hand.yaw = clamp(hand.yaw, -34 * RAD, 34 * RAD);
    else {
      hand.yaw = clamp(hand.yaw, -OPENS_AT - OPENS_OVER, OPENS_AT + OPENS_OVER);
      this.openBy(Math.abs(hand.yaw) - OPENS_AT);
    }
  }

  /** Turned this far past where it begins to open. */
  private openBy(far: number): void {
    if (far <= 0) return;
    if (this.open < 0.05) {
      this.side = this.hand.yaw < 0 ? 1 : -1;
      this.told.sided(this.side);
    }
    this.openTo = Math.max(this.openTo, clamp(far / (OPENS_OVER - RAD), 0, 1));
    if (this.openTo === 1) this.decide(true);
  }

  private listen(): void {
    const { canvas } = this,
      { signal } = this.stop;
    canvas.addEventListener("pointerdown", (event) => this.take(event), { signal });
    canvas.addEventListener("pointermove", (event) => this.move(event), { signal });
    for (const end of ["pointerup", "pointercancel"] as const)
      canvas.addEventListener(end, () => this.letGo(), { signal });
    canvas.addEventListener("wheel", (event) => this.wheel(event), { signal, passive: false });
  }

  private take(event: PointerEvent): void {
    if (event.button) return;
    this.canvas.setPointerCapture(event.pointerId);
    this.holding = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
  }

  private move(event: PointerEvent): void {
    const { clientWidth: width, clientHeight: height } = this.canvas,
      held = this.holding;
    if (held?.id === event.pointerId) {
      const each = 0.28 * RAD * clamp(1000 / width, 0.8, 1.8);
      this.turn((event.clientX - held.x) * each, (event.clientY - held.y) * each * 0.7);
      Object.assign(held, { x: event.clientX, y: event.clientY, moved: true });
    } else if (event.pointerType === "mouse" && !this.still.matches)
      this.driftTo = {
        yaw: (event.clientX / width - 0.5) * 2 * DRIFT.yaw,
        pitch: (event.clientY / height - 0.5) * 2 * DRIFT.pitch,
      };
  }

  private letGo(): void {
    if (this.holding?.moved && this.between) this.decide(this.openTo > 0.35);
    this.holding = null;
  }

  /** Rolls it open or shut; left between, it goes on the way it was rolled. */
  private wheel(event: WheelEvent): void {
    if (event.ctrlKey) return; // zooming the page; a pinch on a trackpad says so too
    if (document.documentElement.scrollHeight > innerHeight + 1) return; // the page has somewhere to go
    event.preventDefault();
    if (this.board) return;
    this.openTo = clamp(this.openTo + event.deltaY * (event.deltaMode ? 0.03 : 0.0011), 0, 1);
    clearTimeout(this.settling);
    const enough = event.deltaY > 0 ? 0.12 : 0.88;
    this.settling = window.setTimeout(() => this.decide(this.openTo > enough), WHEEL_RESTS_MS);
  }
}
