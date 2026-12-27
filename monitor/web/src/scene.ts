// The monitor on the bench: the picture's layers behind its glass, and behind them the board and the model.
// It stands as motion.ts has it, and is drawn from the numbers it is given (show, light).

import * as THREE from "three";
import { boards, drawn, labelled } from "./boards";
import * as shell from "./case";
import { cssColor } from "./dom";
import { boardMaterial, type LayerUniforms, layerMaterial, type Shared } from "./materials";
import { Motion } from "./motion";
import {
  type BoardName,
  boardNames,
  clamp,
  depth,
  type Fit,
  mix,
  type Part,
  type Pose,
  RAD,
  SCREEN,
  turned,
  view,
} from "./pose";
import { type Layer, layers, type World } from "./world";

const FOV = 24;
/** The layers that go on past the screen's edge, so that a turned monitor shows no end to them. */
const SPREAD: Partial<Record<Layer, number>> = {
  sky: 0.5,
  clouds: 0.45,
  farLand: 0.4,
  nearLand: 0.35,
  lake: 0.3,
  land: 0.25,
  grass: 0.08,
  falling: 0.05,
};

/** A CSS colour (oklch or a variable's value) as three.js wants it, and as a shader writes it to the page. */
function colour(name: string, raw = false): THREE.Color {
  const context = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("no 2D canvas");
  context.fillStyle = cssColor(name);
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return raw
    ? new THREE.Color(r / 255, g / 255, b / 255)
    : new THREE.Color().setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
}

/** The point a label names, on the page; one for each of `labelled`, in its order. */
export interface Mark {
  x: number;
  y: number;
  /** How far under the point its name hangs, clear of the parts behind. */
  stem: number;
  /** 1 where the deeper parts lie to its right, -1 to its left. */
  side: 1 | -1;
}

export interface Hooks {
  /** A hand has turned it far enough to open it, or back. */
  opened(open: boolean): void;
  /** Where the labels go, once a frame while anything moves. */
  marks(marks: Mark[], strength: number): void;
  /** The browser took the canvas back (a sleeping laptop, a busy graphics card): it shows nothing more. */
  lost(): void;
}

/** Shut, the monitor hides these. */
const isInside = (part: Part) => part === "chip" || (boardNames as readonly string[]).includes(part);

export class Scene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(FOV, 1, 10, 20000);
  private readonly monitor = new THREE.Group(); // turned about its pivot
  private readonly inside = new THREE.Group(); // moved so that the pivot is at the turning point
  private readonly parts = new Map<Part, THREE.Object3D>();
  private readonly layered = new Map<Part, LayerUniforms>();
  private readonly shared: Shared;
  private readonly lit: THREE.DataTexture;
  private readonly litNow: Float32Array;
  private readonly litNext: Float32Array;
  private readonly observer: ResizeObserver;
  private readonly motion: Motion;
  private readonly stop = new AbortController();
  private readonly textures: THREE.Texture[] = [];
  private readonly faces: ((side: 1 | -1) => void)[] = []; // lays each board's weights to the side in view
  private page = { width: 1, height: 1 };
  private room = { x: 0, y: 0, width: 1, height: 1 };

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly bench: HTMLElement,
    world: World,
    private readonly hooks: Hooks,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setClearAlpha(0);
    canvas.addEventListener("webglcontextlost", () => hooks.lost(), { signal: this.stop.signal });
    const inks = new THREE.DataArrayTexture(
      new Uint8Array(world.width * world.height * layers.length),
      world.width,
      world.height,
      layers.length,
    );
    inks.format = THREE.RedFormat;
    const colours = new THREE.DataTexture(new Uint8Array(4 * 256), 256, 1);
    this.lit = new THREE.DataTexture(new Uint8Array(world.units), world.units, 1, THREE.RedFormat);
    for (const t of [inks, this.lit]) t.unpackAlignment = 1;
    this.textures.push(inks, colours, this.lit);
    this.litNow = new Float32Array(world.units);
    this.litNext = new Float32Array(world.units);
    const half = new THREE.Vector2(SCREEN.width / 2, SCREEN.height / 2);
    this.shared = {
      uInks: { value: inks },
      uColours: { value: colours },
      uEye: { value: new THREE.Vector3() },
      uGate: { value: 1 },
      uHalf: { value: half },
      uWater: { value: world.water },
    };

    const plane = new THREE.PlaneGeometry(1, 1);
    const add = (part: Part, object: THREE.Object3D, order: number) => {
      object.traverse((o) => {
        if (o instanceof THREE.Mesh) o.renderOrder = order; // a Group's own order would come before all others
        o.frustumCulled = false;
      });
      this.parts.set(part, object);
      this.inside.add(object);
    };
    add("back", shell.back(colour("--color-case")), 0);
    boards.forEach((board, k) => {
      const laid = (side: 1 | -1) => {
        const d = drawn(world, board, SCREEN.width / SCREEN.height, side);
        const weights = new THREE.DataTexture(d.pixels, d.width, d.height);
        weights.needsUpdate = true;
        this.textures.push(weights);
        return weights;
      };
      const weights = { 1: laid(1), [-1]: laid(-1) };
      const look = {
        ground: colour("--color-plate", true),
        off: colour("--color-cell", true),
        on: colour("--color-light", true),
      };
      const material = boardMaterial(weights[1], this.lit, half, look);
      this.faces.push((side) => {
        material.uniforms.uWeights.value = weights[side];
      });
      add(boardNames[k], new THREE.Mesh(plane, material), 10 - k);
    });
    add(
      "chip",
      shell.chip({
        board: colour("--color-pcb"),
        part: colour("--color-component"),
        chip: colour("--color-chip"),
        pin: colour("--color-pin"),
      }),
      11,
    );
    layers.forEach((layer, k) => {
      const material = layerMaterial(this.shared, k);
      this.layered.set(layer, material.uniforms);
      add(layer, new THREE.Mesh(plane, material), 20 + k);
    });
    add("case", shell.front(colour("--color-case")), 60);

    this.monitor.add(this.inside);
    const key = new THREE.DirectionalLight(0xfff1e0, 2.6),
      rim = new THREE.DirectionalLight(0xdfe6ff, 0.7);
    key.position.set(-0.5, 1.2, 1);
    rim.position.set(1, 0.3, 0.4);
    this.scene.add(this.monitor, key, rim, new THREE.HemisphereLight(0xffffff, 0x2a2018, 0.9));

    this.observer = new ResizeObserver(() => this.measure());
    this.observer.observe(canvas);
    this.observer.observe(bench);
    this.measure();
    this.motion = new Motion(canvas, {
      opened: (open) => hooks.opened(open),
      sided: (side) => {
        for (const face of this.faces) face(side);
      },
    });
  }

  dispose(): void {
    this.stop.abort();
    this.motion.dispose();
    this.observer.disconnect();
    this.scene.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.geometry.dispose();
        o.material.dispose();
      }
    });
    for (const texture of this.textures) texture.dispose();
    this.renderer.dispose();
  }

  // ---- what it shows

  /** A frame: the layers' inks and the inks' colours, as the world has them now. */
  show(world: World): void {
    const inks = this.shared.uInks.value,
      to = inks.image.data as Uint8Array;
    const size = world.width * world.height;
    layers.forEach((layer, k) => {
      to.set(world.layer(layer), k * size);
    });
    inks.needsUpdate = true;
    const from = world.colours(),
      colours = this.shared.uColours.value,
      at = colours.image.data as Uint8Array;
    for (let ink = 0; ink < world.inks; ink++)
      at.set([from[3 * ink], from[3 * ink + 1], from[3 * ink + 2], 255], 4 * ink);
    colours.needsUpdate = true;
  }

  /** A step: how strongly each of the model's units fired. */
  light(lit: Uint8Array): void {
    lit.forEach((v, k) => {
      this.litNext[k] = v;
    });
  }

  // ---- how it stands

  arrive(open: boolean, board: BoardName | null): void {
    this.motion.arrive(open, board);
  }

  setOpen(open: boolean): void {
    this.motion.setOpen(open);
  }

  roll(by: number): void {
    this.motion.roll(by);
  }

  look(board: BoardName | null): void {
    this.motion.look(board);
  }

  nudge(yaw: number, pitch: number): void {
    this.motion.nudge(yaw, pitch);
  }

  // ---- the page

  private measure(): void {
    const page = this.canvas.getBoundingClientRect(),
      room = this.bench.getBoundingClientRect();
    if (!page.width || !room.width) return;
    this.page = { width: page.width, height: page.height };
    this.room = {
      x: room.left - page.left + room.width / 2,
      y: room.top - page.top + room.height / 2,
      width: room.width,
      height: room.height,
    };
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(page.width, page.height, false);
    this.camera.aspect = page.width / page.height;
  }

  /** Moves everything on by ms and draws it. */
  draw(ms: number): void {
    this.motion.advance(ms);
    const focal = this.page.height / 2 / Math.tan((FOV * RAD) / 2);
    const { pose, seen } = view(this.motion, this.room, focal);
    this.stand(pose, seen);
    for (const [part, object] of this.parts) this.place(part, object);
    this.glow(this.motion.eased(ms, 9));
    this.mark(pose, seen, focal);
    this.renderer.render(this.scene, this.camera);
  }

  /** Turns the monitor, and puts the eye before it. */
  private stand(pose: Pose, seen: Fit): void {
    this.monitor.rotation.set(pose.pitch, pose.yaw, 0, "XYZ");
    this.inside.position.z = -pose.pivot;
    this.camera.position.z = seen.distance;
    this.camera.near = Math.max(10, seen.distance - 3000);
    this.camera.far = seen.distance + 3000;
    const { width, height } = this.page;
    this.camera.setViewOffset(
      width,
      height,
      width / 2 - this.room.x - seen.shift[0],
      height / 2 - this.room.y - seen.shift[1],
      width,
      height,
    );
    this.monitor.updateMatrixWorld();

    this.inside.worldToLocal(this.shared.uEye.value.set(0, 0, seen.distance));
    this.shared.uGate.value = 1 + 40 * this.motion.open ** 2;
  }

  /** Puts a part at its depth, and fades it while another is looked at alone. */
  private place(part: Part, object: THREE.Object3D): void {
    const { open, near, last } = this.motion;
    const z = depth(part, open),
      before = z > depth(last, open) + 1;
    const fade = part === last ? 1 : 1 - (before ? clamp(near * 3, 0, 1) : 0.88 * near);
    object.position.z = z;
    object.visible = fade > 0.004 && !(isInside(part) && open < 0.02);
    object.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      if (o.material instanceof THREE.ShaderMaterial) o.material.uniforms.uFade.value = fade;
      else o.material.opacity = fade;
    });
    const uniforms = this.layered.get(part);
    if (!uniforms) return;
    const shut = clamp(1 - open * 5, 0, 1),
      eye = this.shared.uEye.value.z;
    // shut, a deeper layer is as much larger as it is further, so that from straight before it the picture is the monitor's own
    uniforms.uScale.value = mix((eye - z) / eye, 1, clamp(open * 3, 0, 1));
    uniforms.uSpread.value = (SPREAD[part as Layer] ?? 0) * shut;
    uniforms.uDepth.value = z;
    uniforms.uSkirt.value = part === "farLand" || part === "nearLand" ? 40 * shut : 0;
  }

  /** Brings the units' light this share of the way to what the last step left. */
  private glow(share: number): void {
    const lit = this.lit.image.data as Uint8Array;
    this.litNow.forEach((now, k) => {
      const next = now + (this.litNext[k] - now) * share;
      this.litNow[k] = next;
      lit[k] = 255 * clamp((next / 255) * 2.4, 0, 1) ** 0.8;
    });
    this.lit.needsUpdate = true;
  }

  private mark(pose: Pose, seen: Fit, focal: number): void {
    const { open, near, side } = this.motion;
    const strength = clamp((open - 0.75) * 4, 0, 1) * (1 - clamp(near * 4, 0, 1));
    const w = SCREEN.width / 2,
      h = SCREEN.height / 2;
    const seenAt = (x: number, y: number, z: number) => {
      const [tx, ty, d] = turned([x, y, z], pose);
      const scale = focal / (seen.distance - d);
      return { x: this.room.x + seen.shift[0] + tx * scale, y: this.room.y + seen.shift[1] - ty * scale };
    };
    const marks = labelled.map(({ part, at: [x, y] }) => {
      const z = depth(part, open);
      const point = seenAt(side * x * w, y * h, z);
      return { ...point, stem: Math.max(0, seenAt(side * x * w, -h, z).y - point.y), side };
    });
    this.hooks.marks(marks, strength);
  }
}
