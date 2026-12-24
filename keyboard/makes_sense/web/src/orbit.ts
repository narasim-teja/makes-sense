// Handling the object: drag to turn it, scroll or pinch to zoom in on what is under the
// pointer, double-click to put it back, and a click that did not drag is a touch on
// whatever is there. It turns within limits, so the keyboard is never seen from below.

const TURN = 0.006; // radians per pixel dragged
const YAW = 1.15; // the furthest it turns to either side
const TILT = { down: -0.38, up: 0.75 }; // from the resting angle: lower, and higher (towards overhead)
const CLOSEST = 14; // times the resting size: near enough to read one weight
const EASE = 11; // how fast the picture follows the hand, per second
const SLIP = 5; // pixels a press may move and still be a click

export interface View {
  yaw: number;
  tilt: number; // added to the resting angle
  zoom: number;
  /** The corner of the part of the picture that is seen, as shares of the whole picture. */
  x: number;
  y: number;
}

/** What the hand did that is not turning or zooming. Places are in the surface's pixels. */
export interface Touches {
  click(x: number, y: number): void;
  hover(x: number, y: number): void;
}

const REST: View = { yaw: 0, tilt: 0, zoom: 1, x: 0, y: 0 };
const PARTS = ["yaw", "tilt", "zoom", "x", "y"] as const;
const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

export class Orbit {
  /** What is drawn now; it follows `wanted`. */
  readonly view: View = { ...REST };
  private wanted: View = { ...REST };
  private drag: { id: number; x: number; y: number; moved: number } | null = null;

  /** `pinchOnly`: zoom only on a pinch, and leave every plain wheel to scroll the page around this one. */
  constructor(surface: HTMLElement, touches: Touches, pinchOnly = false) {
    surface.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: 0 };
      surface.setPointerCapture(event.pointerId);
    });
    surface.addEventListener("pointermove", (event) => {
      if (this.drag?.id !== event.pointerId) return touches.hover(event.offsetX, event.offsetY);
      const dx = event.clientX - this.drag.x;
      const dy = event.clientY - this.drag.y;
      this.drag.moved += Math.abs(dx) + Math.abs(dy);
      this.drag.x = event.clientX;
      this.drag.y = event.clientY;
      if (this.drag.moved <= SLIP) return;
      surface.classList.add("turning");
      this.wanted.yaw = clamp(this.wanted.yaw - dx * TURN, -YAW, YAW);
      this.wanted.tilt = clamp(this.wanted.tilt + dy * TURN, TILT.down, TILT.up);
    });
    surface.addEventListener("pointerup", (event) => {
      if (this.drag?.id !== event.pointerId) return;
      if (this.drag.moved <= SLIP) touches.click(event.offsetX, event.offsetY);
      this.drag = null;
      surface.classList.remove("turning");
    });
    surface.addEventListener("pointercancel", () => {
      this.drag = null;
      surface.classList.remove("turning");
    });
    surface.addEventListener(
      "wheel",
      (event) => {
        // A pinch on a trackpad arrives as a wheel with Ctrl. A plain scroll zooms only when
        // the page has nowhere to scroll to; otherwise it is left to scroll the page.
        const page = document.documentElement;
        if (!event.ctrlKey && (pinchOnly || page.scrollHeight > page.clientHeight + 1)) return;
        event.preventDefault();
        const zoom = clamp(this.wanted.zoom * Math.exp(-event.deltaY * (event.ctrlKey ? 0.012 : 0.0018)), 1, CLOSEST);
        // What is under the pointer stays under it.
        const at = { x: event.offsetX / surface.clientWidth, y: event.offsetY / surface.clientHeight };
        for (const side of ["x", "y"] as const) {
          const corner = this.wanted[side] + at[side] / this.wanted.zoom - at[side] / zoom;
          this.wanted[side] = clamp(corner, 0, 1 - 1 / zoom);
        }
        this.wanted.zoom = zoom;
      },
      { passive: false },
    );
    surface.addEventListener("dblclick", () => (this.wanted = { ...REST }));
  }

  /** True while the object is not as it rests. */
  get moved(): boolean {
    return PARTS.some((part) => Math.abs(this.wanted[part] - REST[part]) > 0.01);
  }

  /** Follow the hand. `still`: at once. */
  frame(dt: number, still: boolean): void {
    const share = still ? 1 : Math.min(1, dt * EASE);
    for (const part of PARTS) {
      const gap = this.wanted[part] - this.view[part];
      this.view[part] = Math.abs(gap) < 1e-5 ? this.wanted[part] : this.view[part] + gap * share;
    }
  }
}
