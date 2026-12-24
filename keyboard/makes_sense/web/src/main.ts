import "@fontsource-variable/archivo/wdth.css";
import "@fontsource-variable/azeret-mono";
import "./style.css";

import { backlight } from "./backlight";
import { $ } from "./dom";
import { chip, type Counts } from "./facts";
import { attachField } from "./field";
import { Keyboard, type Packed } from "./keyboard";
import { keyFor, pressed } from "./keys";
import { Replay } from "./replay";
import type { Scene } from "./scene";
import { Session, type PageKey } from "./session";
import { Sound } from "./sound";
import { View } from "./view";

const SYMBOLS = 43; // the model's symbols (keyboard/symbols.h)
// A recording's fixed frame, laid out at this size and scaled to the window: ?rec=16x9 or ?rec=1x1.
const FRAMES: Record<string, { width: number; height: number }> = {
  "16x9": { width: 1920, height: 1080 },
  "1x1": { width: 1080, height: 1080 },
};

const flags = new URLSearchParams(location.search);
const recording = flags.has("rec"); // a steady clock, no replay, no hints
const frame = FRAMES[flags.get("rec") ?? ""];
const embed = flags.has("embed"); // the compact demo for an iframe: no 3D keyboard
const hero = flags.has("hero"); // the writeup's first screen, in an iframe under its header: no bar, no footer
const touch = matchMedia("(hover: none) and (pointer: coarse)").matches;
// The 3D scene loads while the keyboard's own files do.
const sceneModule = embed ? null : import("./scene");

async function bytes(name: string): Promise<Uint8Array> {
  const response = await fetch(`${import.meta.env.BASE_URL}${name}`);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

/** The key a browser event stands for, or null for one the page leaves to the browser. */
function keyOf(event: KeyboardEvent): PageKey | null {
  const modified = event.metaKey || event.ctrlKey || event.altKey;
  if (event.key === "Enter") return { kind: modified ? "enter-modified" : "enter" };
  if (modified) return { kind: "other" };
  if (event.key === "Backspace") return { kind: "backspace" };
  if (event.key === "Tab") return event.shiftKey ? null : { kind: "tab" };
  if (event.key.length === 1 && event.key >= " " && event.key <= "~") return { kind: "char", char: event.key };
  if (/^(Arrow|Home|End|Page|Delete)/.test(event.key)) return { kind: "other" };
  return null;
}

/** Leave the page's typing with Esc: in an iframe, focus goes back to the page around it; here, to what comes next. */
function release(): void {
  const from = document.activeElement as HTMLElement | null;
  from?.blur();
  if (window.parent !== window) {
    window.parent.focus();
    return;
  }
  const focusable = [...document.querySelectorAll<HTMLElement>("a[href], button:not([hidden]), input")].filter(
    (element) => element.offsetParent !== null,
  );
  const at = from ? focusable.indexOf(from) : -1;
  focusable[(at + 1) % focusable.length]?.focus();
}

document.body.classList.toggle("rec", recording);
document.body.classList.toggle("frame", Boolean(frame));
document.body.classList.toggle("square", frame === FRAMES["1x1"]);
document.body.classList.toggle("embed", embed);
document.body.classList.toggle("hero", hero);
if (hero) $("headline").setAttribute("aria-hidden", "true"); // the page around it holds the heading
document.body.classList.toggle("touch", touch);

async function start(): Promise<void> {
  const [wasm, model, words, guard] = await Promise.all(["keyboard.wasm", "model.bin", "words.bin", "guard.bin"].map(bytes));
  const packed: Packed = { wasm, model, words, guard };
  await document.fonts.ready; // the keycaps' legends are drawn with the page's type
  const keyboard = new Keyboard(packed);
  const weights = keyboard.layerWeights();
  const { layers, width } = keyboard.shape;
  const counts: Counts = {
    layers,
    drawn: weights.reduce((sum, layer) => sum + layer.length, 0),
    symbols: keyboard.symbolWeights(SYMBOLS).length,
    norms: (2 * layers + 1) * width, // each layer's two RMSNorm gains, and the final one
  };
  const view = new View(keyboard.rules, counts, !embed);
  const sound = new Sound();
  const page = $("page");
  if (frame) {
    const fit = () => page.style.setProperty("--frame-scale", String(Math.min(innerWidth / frame.width, innerHeight / frame.height)));
    window.addEventListener("resize", fit);
    fit();
  }
  let scene: Scene | null = null;
  if (sceneModule) {
    const { Scene } = await sceneModule;
    const callouts = { holder: $("callouts"), keys: $("callout-keys"), layers: view.layers };
    try {
      scene = new Scene($("scene") as HTMLCanvasElement, page, 2 * width, weights, callouts, hero);
    } catch {
      document.body.classList.add("embed"); // no WebGL here: the compact demo, not a blank space
    }
  }

  const accept = $<HTMLButtonElement>("accept");
  const session: Session = new Session(
    keyboard,
    {
      pressed(press) {
        scene?.press(keyFor(press.key), press.by);
        sound.key(press.by, 0);
      },
      traced: (trace) => view.traced(trace, trace.steps - session.stepsAtKey),
      changed() {
        view.field(keyboard.field(), keyboard.holding);
        accept.hidden = !keyboard.offering;
        view.light(keyboard.light());
        scene?.backlight(backlight(keyboard));
        const scope = keyboard.scope();
        view.scope(scope);
        scene?.keep(scope?.kept ?? null);
      },
    },
    chip.ms_per_step,
    true,
  );
  const replay = new Replay((key) => session.press(key));
  const typing = touch || embed ? "type in the field" : "type anything, or click a key";
  $("handling").textContent = touch
    ? "Tap a key or the field to type. Drag sideways to turn the keyboard."
    : "Click a key to type. Drag to turn. Scroll to zoom into the weights. Double-click to reset.";
  let watching = false;
  const hint = (replaying: boolean) => {
    watching = replaying;
    view.typist(watching);
    if (hero) {
      const start = touch
        ? "<b>Tap the field under the keyboard to type.</b> On a computer you can click its keys and turn it."
        : "<b>Click the keyboard, then type.</b>";
      view.hint(`${watching ? "This is a replay. " : ""}${document.hasFocus() ? "<kbd>Esc</kbd> leaves." : start}`);
      return;
    }
    view.hint(
      watching
        ? `This is a replay. <b>Your turn:</b> ${typing}.`
        : touch
          ? "Stop in the middle of a word and the rest appears, selected. <b>Tab: keep</b> takes it. " +
            "Make a slip and type a space to see it fixed."
          : "Stop in the middle of a word and the rest appears, selected: <kbd>Tab</kbd> keeps it. Make a slip and " +
            "hit space to see it fixed (try <kbd>teh</kbd> or <kbd>becuase</kbd>). Type <kbd>my pin is 4921</kbd> " +
            'and press <kbd>Enter</kbd>. <kbd>Esc</kbd> to leave. <button type="button" id="watch">Replay</button>',
    );
  };
  const watch = () => {
    session.reset();
    session.steady = true;
    replay.start(session.now);
    hint(true);
  };
  document.addEventListener("click", (event) => {
    if ((event.target as HTMLElement).id === "watch") watch();
  });

  /** A key from the visitor: their keyboard, the field, a drawn key or the Tab button. */
  const press = (key: PageKey) => {
    if (replay.running) {
      replay.stop();
      session.reset();
      session.steady = recording;
      hint(false);
    }
    session.press(key);
  };
  const field = $<HTMLInputElement>("field");
  attachField(field, press);
  // Esc hands focus back; until the visitor types again, Tab moves focus as it usually does.
  let released = false;
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      released = true;
      release();
      return;
    }
    if (event.target instanceof HTMLButtonElement && (event.key === " " || event.key === "Enter")) return;
    if (event.target === field && event.key.length === 1) return; // the field's own input event types it
    const key = keyOf(event);
    if (!key || (released && key.kind === "tab")) return;
    released = false;
    if (!(key.kind === "other" && (event.metaKey || event.ctrlKey))) event.preventDefault(); // no scroll, no focus move
    press(key);
  });
  accept.addEventListener("pointerdown", (event) => event.preventDefault()); // the field keeps focus and its keyboard
  accept.addEventListener("click", () => press({ kind: "tab" }));
  if (scene) {
    scene.onKey = (index) => {
      const does = pressed(index);
      if (does) press(typeof does === "string" ? { kind: does } : { kind: "char", char: does.char });
    };
    const bench = $("bench");
    const canvas = $("scene");
    const seat = () => {
      const space = bench.getBoundingClientRect();
      const whole = canvas.getBoundingClientRect();
      const scale = whole.width / canvas.clientWidth || 1; // a recording's frame is scaled to the window
      scene.seat({
        x: (space.left - whole.left) / scale,
        y: (space.top - whole.top) / scale,
        width: space.width / scale,
        height: space.height / scale,
      });
    };
    new ResizeObserver(seat).observe(bench);
    window.addEventListener("resize", seat);
    seat();
  }
  const switchSound = $("sound");
  switchSound.addEventListener("click", () => switchSound.setAttribute("aria-pressed", String(sound.toggle())));
  if (embed || hero) {
    const focused = () => {
      const now = document.hasFocus();
      document.body.classList.toggle("focused", now);
      $("focus-note").textContent = now ? "Esc leaves the demo." : "Click here, then type.";
      hint(watching);
    };
    window.addEventListener("focus", focused);
    window.addEventListener("blur", focused);
    focused();
  }
  if (hero && window.parent !== window) {
    // Stacked, the layout is as tall as what it holds and the page around sizes the iframe to that; side by side, it
    // fills whatever height it is given (height: null). The layout says which it is (--stacked in style.css).
    const layout = $("layout");
    new ResizeObserver(() => {
      const stacked = getComputedStyle(layout).getPropertyValue("--stacked").trim() === "1";
      const height = stacked ? Math.ceil(layout.getBoundingClientRect().height) : null;
      window.parent.postMessage({ type: "makes-sense:height", height }, location.origin);
    }).observe(layout);
  }

  // The keyboard works, the replay types and the scene draws only while the page is in view.
  let last = performance.now();
  let running = false;
  const tick = (now: number) => {
    if (!running) return;
    replay.tick(session.now);
    session.frame(now - last);
    last = now;
    requestAnimationFrame(tick);
  };
  const run = (on: boolean) => {
    if (on === running) return;
    running = on;
    document.body.dataset.running = String(on);
    scene?.run(on);
    last = performance.now();
    if (on) requestAnimationFrame(tick);
  };
  run(true);
  new IntersectionObserver(([entry]) => run(entry.isIntersecting)).observe(document.documentElement);
  session.reset();
  if (recording) hint(false);
  else watch();
}

start().catch((error) => {
  $("hint").textContent = `The keyboard could not start: ${error.message}`;
  throw error;
});
