// The model, as a stack of boards the size of the keyboard: one board per layer, the first layer on top, nearest the
// keys. A board is cut into as many pads as the layer keeps numbers for a letter (its key, then its value), and a pad
// is lit by the size of its number for the last letter typed. Every weight of the layer is one pixel on its board, a
// pad's share under each pad, in the order of the engine's tables.

import * as THREE from "three";

const ROW_MS = 85; // each layer answers this long after the one above it
const SETTLE = 13; // how fast a pad takes its new brightness, per second

interface Row {
  level: Float32Array; // what is drawn, 0 to 1 per pad
  target: Float32Array;
  /** The brightnesses this row takes at `at`, if it is waiting for any. */
  next: { at: number; levels: number[] } | null;
}

const VERTEX = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }`;

// A pad keeps a gutter around it, where the board shows; all its weights are drawn inside.
const FRAGMENT = `
  uniform sampler2D weights;
  uniform sampler2D levels;
  uniform vec2 pads;
  uniform vec3 dark;
  uniform vec3 light;
  varying vec2 vUv;
  void main() {
    vec2 pad = vUv * pads;
    vec2 within = fract(pad);
    vec2 gutter = vec2(0.05, 0.08);
    if (any(lessThan(within, gutter)) || any(greaterThan(within, 1.0 - gutter))) discard;
    vec2 inner = (floor(pad) + (within - gutter) / (1.0 - 2.0 * gutter)) / pads;
    // Most weights are near zero, the middle grey: spread them so one can be told from the next.
    float weight = clamp(0.5 + (texture2D(weights, inner).r - 0.5) * 2.4, 0.0, 1.0);
    float level = texture2D(levels, (floor(pad) + 0.5) / pads).r;
    gl_FragColor = vec4(dark * (0.3 + 1.6 * weight) + light * level * (0.3 + 0.7 * weight), 1.0);
    #include <colorspace_fragment>
  }`;

/** How a layer is laid on its sheet: pads across and deep, and weights across and deep in a pad. */
interface Layout {
  across: number;
  deep: number;
  padAcross: number;
  padDeep: number;
}

const divisors = (n: number) => Array.from({ length: n }, (_, i) => i + 1).filter((d) => n % d === 0);

/** The layout whose weights come out nearest to square on a sheet of this shape. */
function layout(pads: number, perPad: number, shape: number): Layout {
  let best: Layout | null = null;
  let off = Infinity;
  for (const across of divisors(pads)) {
    for (const padAcross of divisors(perPad)) {
      const deep = pads / across;
      const padDeep = perPad / padAcross;
      const stretch = Math.abs(Math.log(shape / ((across * padAcross) / (deep * padDeep))));
      // Between equally square weights, take the squarer pads.
      const tie = Math.abs(Math.log(padAcross / padDeep)) * 1e-3;
      if (stretch + tie < off) [best, off] = [{ across, deep, padAcross, padDeep }, stretch + tie];
    }
  }
  return best!;
}

export class Lattice {
  readonly group = new THREE.Group();
  private readonly boards: THREE.Group[] = [];
  private readonly rows: Row[];
  private readonly lit: Uint8Array;
  private readonly levels: THREE.DataTexture;

  /** `pads`: numbers kept per letter. `weights`: each layer's weights, signed bytes. `size`: a board, across and deep. */
  constructor(
    pads: number,
    weights: Int8Array[],
    size: { across: number; deep: number },
    colours: { dark: THREE.Color; light: THREE.Color; board: THREE.Color },
  ) {
    const perPad = weights[0].length / pads;
    const laid = layout(pads, perPad, size.across / size.deep);
    const wide = laid.across * laid.padAcross;
    const tall = laid.deep * laid.padDeep;
    // One picture of every weight: a layer's sheets one above another, each pad's weights under it.
    const shades = new Uint8Array(wide * tall * weights.length);
    weights.forEach((layer, index) => {
      for (let i = 0; i < layer.length; i++) {
        const pad = Math.floor(i / perPad);
        const inPad = i % perPad;
        const x = (pad % laid.across) * laid.padAcross + (inPad % laid.padAcross);
        const y = Math.floor(pad / laid.across) * laid.padDeep + Math.floor(inPad / laid.padAcross);
        shades[(index * tall + y) * wide + x] = layer[i] + 128; // -128 is black, 127 white
      }
    });
    const picture = new THREE.DataTexture(shades, wide, tall * weights.length, THREE.RedFormat);
    picture.magFilter = THREE.NearestFilter; // zoomed in, a weight is a square
    picture.minFilter = THREE.LinearMipmapLinearFilter;
    picture.generateMipmaps = true;
    picture.needsUpdate = true;

    this.lit = new Uint8Array(pads * weights.length);
    this.levels = new THREE.DataTexture(this.lit, laid.across, laid.deep * weights.length, THREE.RedFormat);
    this.levels.needsUpdate = true;
    this.rows = Array.from({ length: weights.length }, () => ({
      level: new Float32Array(pads),
      target: new Float32Array(pads),
      next: null,
    }));

    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      uniforms: {
        weights: { value: picture },
        levels: { value: this.levels },
        pads: { value: new THREE.Vector2(laid.across, laid.deep * weights.length) },
        dark: { value: colours.dark },
        light: { value: colours.light },
      },
    });
    const under = new THREE.Mesh(
      new THREE.BoxGeometry(size.across + 0.3, 0.1, size.deep + 0.3),
      new THREE.MeshStandardMaterial({ color: colours.board, roughness: 0.75 }),
    );
    under.position.y = -0.055;
    for (let layer = 0; layer < weights.length; layer++) {
      // Lying flat, showing this layer's part of the picture.
      const face = new THREE.PlaneGeometry(size.across, size.deep).rotateX(-Math.PI / 2);
      const uv = face.attributes.uv;
      for (let i = 0; i < uv.count; i++) uv.setY(i, (layer + uv.getY(i)) / weights.length);
      const board = new THREE.Group();
      board.add(under.clone(), new THREE.Mesh(face, material));
      this.boards.push(board);
      this.group.add(board);
    }
  }

  /** Stand the boards `rise` apart, the last layer lowest. Returns how high the first layer is. */
  spread(rise: number): number {
    this.boards.forEach((board, layer) => (board.position.y = (this.boards.length - 1 - layer) * rise));
    return this.boards[0].position.y;
  }

  /**
   * Show what each layer keeps (a row of numbers per layer), or nothing. The first layer changes at `at`, each later
   * one a moment after the one above.
   */
  show(held: number[][] | null, at: number): void {
    const largest = held ? Math.max(1e-9, ...held.flat().map(Math.abs)) : 1;
    this.rows.forEach((row, layer) => {
      const levels = held ? held[layer].map((value) => Math.pow(Math.abs(value) / largest, 0.75)) : Array.from(row.level, () => 0);
      // A wave already on its way down is not held back by a newer letter: it carries the newest numbers.
      row.next = { at: Math.min(row.next?.at ?? Infinity, at + layer * ROW_MS), levels };
    });
  }

  /** `still`: change at once, with no easing and no wait between layers. */
  frame(now: number, dt: number, still: boolean): void {
    let changed = false;
    this.rows.forEach((row, layer) => {
      if (row.next && (still || now >= row.next.at)) {
        row.target.set(row.next.levels);
        row.next = null;
      }
      for (let i = 0; i < row.level.length; i++) {
        const gap = row.target[i] - row.level[i];
        if (!gap) continue;
        row.level[i] = still || Math.abs(gap) < 0.004 ? row.target[i] : row.level[i] + gap * Math.min(1, dt * SETTLE);
        this.lit[layer * row.level.length + i] = Math.round(row.level[i] * 255);
        changed = true;
      }
    });
    if (changed) this.levels.needsUpdate = true;
  }
}
