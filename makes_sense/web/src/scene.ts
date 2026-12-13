// The object on the bench: the keyboard, built from QMK's own key positions and drawn opened up: its keys lifted high
// off the board, and the model's layers standing between. Keys move only when a key was pressed, by fingers or by the
// keyboard; the keyboard's presses are in its colour, and its backlight (backlight.ts) shows under the keys it lights. The
// model is in lattice.ts, the lines to and from it in threads.ts, and turning it by hand in orbit.ts.

import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { extent, keyFor, keys, knobAt } from "./keys";
import { Lattice } from "./lattice";
import { Orbit } from "./orbit";
import { Threads, TRAVEL_MS } from "./threads";
import type { Lamp } from "./backlight";
import type { By } from "./session";
import { cssColor } from "./dom";

// Everything is in key units: 1 is the pitch of an ordinary key, 19.05 mm.
const GAP = 0.07;
const CAP_HEIGHT = 0.42;
const CAP_REST = 0.62; // a key's middle above the board's, when the keys are on it
const TRAVEL = 0.16;
const SPILL = 0.7; // how far a lit key's light reaches past its cap, all round
const SEEN_DEPTH = 40; // the camera draws this far in front of and behind the keyboard's middle
const BOARD_TOP = 0.385;
const MARGIN = 0.55; // the case around the keys
const RISE = 3.0; // from one layer of the model to the next, and from the first layer to the keys
const LIFT_AFTER_MS = 500;
const LIFT_MS = 1700;
const FOV = 24;
const TILT = THREE.MathUtils.degToRad(21);

/** A CSS colour (oklch or a variable's value) as three.js wants it. */
function color(css: string): THREE.Color {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 1;
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.fillStyle = css;
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
}

const token = (name: string) => color(cssColor(name));

function legendTexture(text: string, ink: string): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const context = canvas.getContext("2d")!;
  const small = text.length > 1;
  context.font = `${small ? 560 : 620} ${small ? 30 : 64}px "Archivo Variable", sans-serif`;
  context.fillStyle = ink;
  context.textAlign = "left";
  context.textBaseline = "top";
  context.fillText(text, 16, 14);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

// The light an LED under a cap throws round it, in key units on a plane at the cap's top: none on the cap (its own
// glow is the cap's), brightest at its edge and gone `SPILL` out.
const SPILL_VERTEX = `
  varying vec2 vAt;
  void main() {
    vAt = position.xz;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;
const SPILL_FRAGMENT = `
  uniform vec2 edge;
  uniform float reach;
  uniform vec3 tone;
  uniform float level;
  varying vec2 vAt;
  void main() {
    float out_ = length(max(abs(vAt) - edge, 0.0));
    float glow = level * (out_ > 0.0 ? pow(max(0.0, 1.0 - out_ / reach), 2.0) : 0.0);
    gl_FragColor = vec4(tone * glow, glow); // added as light, and as cover where the canvas shows the page through
  }`;

interface Cap {
  group: THREE.Group;
  material: THREE.MeshStandardMaterial;
  rest: THREE.Color;
  depth: number; // how far down it is, 0 to 1
  until: number; // held down until this time
  flash: number; // how much of the keyboard's colour is on it, 1 fading to 0
  due: number; // the keyboard presses it at this time (its signal is still on the way), or 0
  shine: number; // how bright its backlight is, as drawn
  lamp: number; // and as the firmware sets it
  tone: THREE.Color; // the backlight's colour
  catches: number; // how much of it the cap itself takes on: less on a grey cap, whose legend is pale
  spill: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial> | null; // the light round it, for a key that can light
}

/**
 * Labels the scene keeps beside what they name: the keys, and each layer, first to last.
 * On `holder`, which they are in, it sets `tight` when the keyboard's space is too narrow to give them room, and
 * `moved` while the keyboard is turned by hand.
 */
export interface Callouts {
  holder: HTMLElement;
  keys: HTMLElement;
  layers: HTMLElement[];
}

const LABEL_ROOM = 96; // pixels a label needs to the left of what it names, kept inside the keyboard's space
const LABELLED = 480; // the keyboard's space must still be this wide beside them, or it goes without labels

const easeOutExpo = (t: number) => (t >= 1 ? 1 : 1 - 2 ** (-10 * t));

export class Scene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 200);
  private readonly board = new THREE.Group();
  private readonly lid = new THREE.Group(); // the keys, all lifted together
  private readonly caps: Cap[] = [];
  private readonly lattice: Lattice;
  private readonly threads: Threads;
  private readonly signal = token("--color-signal");
  private readonly tones = { light: token("--color-light"), signal: token("--color-signal") };
  private readonly lightable = new Set(["tab", "enter", ..."abcdefghijklmnopqrstuvwxyz"].map(keyFor));
  private readonly still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  private readonly born = performance.now();
  private readonly lift: number; // how far the keys are raised when the keyboard is open
  private first = 0; // how high the first layer stands above the last, now
  private space = { x: 0, y: 0, width: 1, height: 1 };
  private last = performance.now();
  private readonly orbit: Orbit;
  private distance = 40; // from the camera to the keyboard at rest, once fitted
  private slide = { x: 0, y: 0 }; // how far the picture is moved to put the keyboard in its seat
  private readonly ray = new THREE.Raycaster();
  /** A key was clicked. */
  onKey: (index: number) => void = () => {};
  private fitted = ""; // the canvas and seat the camera was last aimed for

  constructor(
    private readonly canvas: HTMLCanvasElement,
    /** The page the canvas lies under: it is given `close` while the keyboard is zoomed in. */
    private readonly page: HTMLElement,
    /** Numbers each layer keeps for a letter (a pad each), and each layer's weights. */
    pads: number,
    weights: Int8Array[],
    private readonly callouts: Callouts,
    /** Zoom only on a pinch, as in a page that scrolls around this one. */
    pinchOnly = false,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.board.rotation.x = 0.1; // the typing angle
    this.scene.add(this.board);
    this.board.add(this.lid);
    this.light();
    this.build();

    this.lift = RISE * weights.length;
    this.lattice = new Lattice(pads, weights, { across: extent.w, deep: extent.h }, {
      dark: token("--color-cell"),
      light: token("--color-light"),
      board: token("--color-plate"),
    });
    // The last layer lies on the board in the case; the rest stand above it.
    this.lattice.group.position.y = BOARD_TOP + 0.11;
    this.board.add(this.lattice.group);
    this.threads = new Threads((index, by) => this.path(index, by), { you: token("--color-light"), keyboard: this.signal });
    this.board.add(this.threads.group);

    const touches = {
      click: (x: number, y: number) => {
        const index = this.keyAt(x, y);
        if (index >= 0) this.onKey(index);
      },
      hover: (x: number, y: number) => canvas.classList.toggle("on-key", this.keyAt(x, y) >= 0),
    };
    this.orbit = new Orbit(canvas, touches, pinchOnly);
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.run(true);
  }

  /** Draw every frame, or stop drawing (while the page is out of view). */
  run(on: boolean): void {
    this.last = performance.now();
    this.renderer.setAnimationLoop(on ? (now) => this.frame(now) : null);
  }

  /** A key went down: `by` the person's fingers or the keyboard itself. */
  press(index: number, by: By): void {
    const cap = this.caps[index];
    if (!cap) return;
    const now = performance.now();
    if (!this.still && this.lid.position.y > this.lift / 2) this.threads.send(index, by, now); // not while the keys are still on the board
    if (by === "you") cap.until = now + 110;
    // The keyboard's press is drawn when its signal has come up from the model.
    else cap.due = now + (this.still ? 0 : TRAVEL_MS);
  }

  /** What each layer keeps for the last letter typed (a row per layer), or null for nothing. */
  keep(kept: number[][] | null): void {
    this.lattice.show(kept, performance.now() + TRAVEL_MS);
  }

  /** The keys the backlight lights now; every other key goes dark. */
  backlight(lamps: Lamp[]): void {
    for (const cap of this.caps) cap.lamp = 0;
    for (const { index, tone, level } of lamps) {
      const cap = this.caps[index];
      if (!cap?.spill) continue;
      cap.lamp = level;
      cap.tone = this.tones[tone];
    }
  }

  /** Where on the canvas the keyboard should sit, in CSS pixels: it is fitted inside. */
  seat(space: { x: number; y: number; width: number; height: number }): void {
    this.space = space;
  }

  // ---------- building ----------

  private light(): void {
    this.scene.add(new THREE.HemisphereLight(0xffffff, token("--color-ground"), 1.15));
    const sun = new THREE.DirectionalLight(0xffffff, 2.3);
    sun.position.set(-4, 20, 5);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.left = sun.shadow.camera.bottom = -13;
    sun.shadow.camera.right = sun.shadow.camera.top = 13;
    sun.shadow.radius = 9;
    sun.shadow.bias = -0.0004;
    this.scene.add(sun);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.ShadowMaterial({ opacity: 0.32 }));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.62;
    floor.receiveShadow = true;
    this.scene.add(floor);
  }

  /**
   * Where the signal for key `index` runs: from under the key down to the first layer, or
   * out of the last layer, at the bottom, up to the key the keyboard presses.
   */
  private path(index: number, by: By): { from: THREE.Vector3; to: THREE.Vector3 } {
    const { x, z } = this.place(index);
    const stack = this.lattice.group.position.y;
    const key = new THREE.Vector3(x, this.lid.position.y + CAP_REST - CAP_HEIGHT / 2, z);
    const layer = new THREE.Vector3(x, by === "you" ? stack + this.first : stack, z);
    return by === "you" ? { from: key, to: layer } : { from: layer, to: key };
  }

  /** Where key `index` is on the board, across and front to back. */
  private place(index: number): { x: number; z: number } {
    const key = keys[index];
    return { x: key.x + key.w / 2 - extent.w / 2, z: key.y + key.h / 2 - extent.h / 2 };
  }

  private build(): void {
    const ink = cssColor("--color-cap-ink");
    const paleInk = cssColor("--color-cap-mod-ink");
    const pale = token("--color-cap");
    const grey = token("--color-cap-mod");

    const body = new THREE.Mesh(
      new RoundedBoxGeometry(extent.w + 2 * MARGIN, 0.9, extent.h + 2 * MARGIN, 4, 0.22),
      new THREE.MeshStandardMaterial({ color: token("--color-case"), roughness: 0.58 }),
    );
    body.position.y = -0.2;
    body.castShadow = true;
    this.board.add(body);
    // The board inside the case: the keys sit on it, and the model stands on it.
    const plate = new THREE.Mesh(
      new THREE.BoxGeometry(extent.w + 0.3, 0.05, extent.h + 0.3),
      new THREE.MeshStandardMaterial({ color: token("--color-plate"), roughness: 0.8 }),
    );
    plate.position.y = BOARD_TOP - 0.025;
    this.board.add(plate);

    // The keys.
    const shapes = new Map<string, RoundedBoxGeometry>();
    const textures = new Map<string, THREE.CanvasTexture>();
    keys.forEach((key, index) => {
      const group = new THREE.Group();
      const { x, z } = this.place(index);
      group.position.set(x, CAP_REST, z);
      group.userData.key = index;
      this.lid.add(group);
      const rest = key.typing ? pale : grey;
      const material = new THREE.MeshStandardMaterial({ color: rest.clone(), roughness: 0.74 });
      const cap: Cap = { group, material, rest, depth: 0, until: 0, flash: 0, due: 0, shine: 0, lamp: 0, tone: this.tones.light, catches: key.typing ? 0.7 : 0.25, spill: null };
      this.caps.push(cap);
      if (index === knobAt) {
        const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.44, 0.62, 48), material);
        knob.position.y = 0.1;
        group.add(knob);
        return;
      }
      const size = `${key.w}x${key.h}`;
      if (!shapes.has(size)) shapes.set(size, new RoundedBoxGeometry(key.w - GAP, CAP_HEIGHT, key.h - GAP, 3, 0.085));
      const body = new THREE.Mesh(shapes.get(size)!, material); // lifted keys cast no shadow: it would float apart
      group.add(body);
      if (this.lightable.has(index)) {
        // The LED under the cap: its light comes up round the key and over the caps beside it.
        const light = new THREE.ShaderMaterial({
          vertexShader: SPILL_VERTEX,
          fragmentShader: SPILL_FRAGMENT,
          uniforms: {
            edge: { value: new THREE.Vector2((key.w - GAP) / 2, (key.h - GAP) / 2) },
            reach: { value: SPILL },
            tone: { value: this.tones.light.clone() },
            level: { value: 0 },
          },
          transparent: true,
          depthTest: false,
          depthWrite: false,
          blending: THREE.CustomBlending,
          blendSrc: THREE.OneFactor,
          blendDst: THREE.OneFactor,
          blendSrcAlpha: THREE.OneFactor,
          blendDstAlpha: THREE.OneFactor,
        });
        const glow = new THREE.Mesh(new THREE.PlaneGeometry(key.w + 2 * SPILL, key.h + 2 * SPILL).rotateX(-Math.PI / 2), light);
        glow.position.y = CAP_HEIGHT / 2;
        glow.renderOrder = 50; // after the caps it lights
        glow.visible = false;
        glow.raycast = () => {}; // a click goes through the light to the key
        group.add(glow);
        cap.spill = glow;
      }
      if (!key.legend) return;
      const tone = key.typing ? ink : paleInk;
      const id = `${key.legend}/${tone}`;
      if (!textures.has(id)) textures.set(id, legendTexture(key.legend, tone));
      const legendMaterial = new THREE.MeshBasicMaterial({ map: textures.get(id)!, transparent: true, depthWrite: false });
      const side = Math.min(key.w, key.h) - GAP - 0.1;
      const legend = new THREE.Mesh(new THREE.PlaneGeometry(side, side), legendMaterial);
      legend.rotation.x = -Math.PI / 2;
      legend.position.set(-(key.w - GAP) / 2 + side / 2 + 0.05, CAP_HEIGHT / 2 + 0.003, 0);
      group.add(legend);
    });
  }

  // ---------- each frame ----------

  private resize(): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.fitted = "";
  }

  private frame(now: number): void {
    const dt = Math.min(0.05, (now - this.last) / 1000);
    this.last = now;
    // The keyboard opens once, when the page does: the keys rise and the layers stand apart.
    const open = this.still ? 1 : easeOutExpo(Math.max(0, now - this.born - LIFT_AFTER_MS) / LIFT_MS);
    this.lid.position.y = open * this.lift;
    this.first = this.lattice.spread(open * RISE);
    // Keys: down while held, the keyboard's colour fading off them.
    this.caps.forEach((cap) => {
      if (cap.due && now >= cap.due) {
        cap.until = now + 70;
        cap.flash = 1;
        cap.due = 0;
      }
      const target = now < cap.until ? 1 : 0;
      cap.depth += (target - cap.depth) * Math.min(1, dt * (target ? 60 : 22));
      cap.flash = Math.max(0, cap.flash - dt * 1.1);
      cap.group.position.y = CAP_REST - (this.still ? 0 : cap.depth * TRAVEL);
      cap.shine += (cap.lamp - cap.shine) * (this.still ? 1 : Math.min(1, dt * 12));
      cap.material.color.copy(cap.rest).lerp(this.signal, Math.sqrt(cap.flash));
      cap.material.emissive.copy(cap.tone).multiplyScalar(cap.catches * cap.shine); // the cap glows with the light under it
      if (cap.spill) {
        cap.spill.visible = cap.shine > 0.01;
        cap.spill.material.uniforms.tone.value.copy(cap.tone);
        cap.spill.material.uniforms.level.value = cap.shine;
      }
      if (!cap.flash && cap.depth > 0.01) cap.material.color.multiplyScalar(1 - 0.2 * cap.depth);
    });
    this.lattice.frame(now, dt, this.still);
    this.threads.frame(now);
    this.aim();
    this.orbit.frame(dt, this.still);
    const view = this.orbit.view;
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    this.look(view.yaw, TILT + view.tilt, this.distance);
    // Zooming shows a part of the same picture, larger.
    this.camera.setViewOffset(
      width,
      height,
      this.slide.x + view.x * width,
      this.slide.y + view.y * height,
      width / view.zoom,
      height / view.zoom,
    );
    this.mark();
    this.renderer.render(this.scene, this.camera);
    this.canvas.classList.add("shown"); // the canvas fades in on its first frame
  }

  /**
   * Point the camera so the keyboard with its keys lifted, seen from above and in front,
   * fits its seat: the corners of the box around it are measured as the camera sees them.
   */
  private aim(): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    // Labels take their room from the keyboard's space, so they never reach into what is beside it.
    const labelled = this.space.width - LABEL_ROOM >= LABELLED;
    this.callouts.holder.classList.toggle("tight", !labelled);
    const seat = labelled ? { ...this.space, x: this.space.x + LABEL_ROOM, width: this.space.width - LABEL_ROOM } : this.space;
    const fit = `${width} ${height} ${seat.x} ${seat.y} ${seat.width} ${seat.height}`;
    if (fit === this.fitted || !width || !height) return;
    this.fitted = fit;
    const reach = { x: extent.w / 2 + MARGIN, z: extent.h / 2 + MARGIN, low: -0.65, high: this.lift + CAP_REST + 0.45 };
    const corners = [-1, 1].flatMap((x) =>
      [reach.low, reach.high].flatMap((y) => [-1, 1].map((z) => new THREE.Vector3(x * reach.x, y, z * reach.z))),
    );
    this.board.updateMatrixWorld();
    this.camera.clearViewOffset();
    let distance = 40;
    let box = { left: 0, right: 0, bottom: 0, top: 0 };
    // Twice: the first measure is from too far or too near, the second from about right.
    for (let pass = 0; pass < 3; pass++) {
      this.look(0, TILT, distance);
      const seen = corners.map((corner) => this.board.localToWorld(corner.clone()).project(this.camera));
      box = {
        left: Math.min(...seen.map((p) => p.x)),
        right: Math.max(...seen.map((p) => p.x)),
        bottom: Math.min(...seen.map((p) => p.y)),
        top: Math.max(...seen.map((p) => p.y)),
      };
      // The picture is 2 across and 2 high; the seat is a share of it.
      if (pass === 2) break; // measured from where it will be drawn
      distance *= Math.max((box.right - box.left) / (2 * (seat.width / width)), (box.top - box.bottom) / (2 * (seat.height / height)));
    }
    // Slide the picture so the middle of what is seen is the seat's middle.
    const seenX = ((box.left + box.right) / 4 + 0.5) * width;
    const seenY = (0.5 - (box.bottom + box.top) / 4) * height;
    this.slide = { x: seenX - (seat.x + seat.width / 2), y: seenY - (seat.y + seat.height / 2) };
    this.distance = distance;
    // A tall, narrow seat puts the camera far away: draw as deep as the keyboard reaches from there, or the far
    // boards are cut off.
    this.camera.near = Math.max(0.05, distance - SEEN_DEPTH);
    this.camera.far = distance + SEEN_DEPTH;
    this.camera.updateProjectionMatrix();
  }

  /** Put the camera `distance` from the middle of the lifted keyboard, turned by `yaw` and raised by `tilt`. */
  private look(yaw: number, tilt: number, distance: number): void {
    const middle = this.lift / 2;
    const out = Math.cos(tilt) * distance;
    this.camera.position.set(Math.sin(yaw) * out, middle + Math.sin(tilt) * distance, Math.cos(yaw) * out);
    this.camera.lookAt(0, middle, 0);
    this.camera.updateMatrixWorld();
  }

  /** The key drawn at a place on the canvas, in CSS pixels; -1 for none. */
  private keyAt(x: number, y: number): number {
    const place = new THREE.Vector2((x / this.canvas.clientWidth) * 2 - 1, 1 - (y / this.canvas.clientHeight) * 2);
    this.ray.setFromCamera(place, this.camera);
    const hit = this.ray.intersectObjects(this.lid.children, true)[0];
    for (let object: THREE.Object3D | null = hit?.object ?? null; object; object = object.parent) {
      if (object.userData.key !== undefined) return object.userData.key as number;
    }
    return -1;
  }

  /** Keep the two labels beside the keys and the board. */
  private mark(): void {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    // Each label stands at the near left corner of what it names.
    const at = (element: HTMLElement, y: number) => {
      const corner = new THREE.Vector3(-(extent.w / 2 + 0.15), y, extent.h / 2 + 0.15);
      const point = this.board.localToWorld(corner).project(this.camera);
      element.style.setProperty("--x", `${((point.x / 2 + 0.5) * width).toFixed(1)}px`);
      element.style.setProperty("--y", `${((0.5 - point.y / 2) * height).toFixed(1)}px`);
    };
    at(this.callouts.keys, this.lid.position.y + CAP_REST);
    const stack = this.lattice.group.position.y;
    const layers = this.callouts.layers;
    layers.forEach((label, layer) => at(label, stack + (this.first * (layers.length - 1 - layer)) / (layers.length - 1)));
    this.callouts.holder.classList.toggle("moved", this.orbit.moved); // the labels name it as it rests
    // Zoomed in, the object has the page: the words over it step back.
    this.page.classList.toggle("close", this.orbit.view.zoom > 1.2);
  }
}
