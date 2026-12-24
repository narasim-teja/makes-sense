// The lines between a key and the model: a key press going to the first layer to be read,
// or one of the keyboard's own presses coming from the last layer. A line is drawn only
// while its signal travels and for a moment after; a key that was not pressed has none.

import * as THREE from "three";
import type { By } from "./session";

/** How long a signal takes between a key and the model, as drawn. */
export const TRAVEL_MS = 140;
const LINGER_MS = 560; // the line it leaves fades over this
const UP = new THREE.Vector3(0, 1, 0);

interface Thread {
  line: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  head: THREE.Mesh<THREE.BoxGeometry, THREE.MeshBasicMaterial>;
  by: By;
  sent: number;
}

/** Where a signal starts and where it arrives. */
export interface Path {
  from: THREE.Vector3;
  to: THREE.Vector3;
}

export class Threads {
  readonly group = new THREE.Group();
  private readonly threads = new Map<number, Thread>();
  private readonly lineShape = new THREE.BoxGeometry(0.05, 1, 0.05);
  private readonly headShape = new THREE.BoxGeometry(0.11, 0.42, 0.11);

  /** `path`: where the signal for key `index` runs now, for a press `by` fingers or the keyboard. */
  constructor(
    private readonly path: (index: number, by: By) => Path,
    private readonly colours: Record<By, THREE.Color>,
  ) {}

  /** A signal leaves: from your key to the model, or from the model to a key the keyboard presses. */
  send(index: number, by: By, now: number): void {
    let thread = this.threads.get(index);
    if (!thread) {
      const make = (shape: THREE.BoxGeometry) => {
        const mesh = new THREE.Mesh(shape, new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false }));
        mesh.renderOrder = 100; // last, so a line seen through the boards is drawn over them
        this.group.add(mesh);
        return mesh;
      };
      thread = { line: make(this.lineShape), head: make(this.headShape), by, sent: now };
      this.threads.set(index, thread);
    }
    thread.by = by;
    thread.sent = now;
    for (const { material } of [thread.line, thread.head]) {
      material.color.copy(this.colours[by]);
      // The keyboard's answer comes up through every layer: it is shown through the boards.
      material.depthTest = by === "you";
    }
  }

  frame(now: number): void {
    for (const [index, thread] of this.threads) {
      const age = now - thread.sent;
      const alive = age < LINGER_MS;
      thread.line.visible = alive;
      thread.head.visible = alive && age < TRAVEL_MS;
      if (!alive) continue;
      const { from, to } = this.path(index, thread.by);
      const whole = to.clone().sub(from);
      // The line is drawn as far as the signal has got.
      const reached = from.clone().addScaledVector(whole, Math.min(1, age / TRAVEL_MS));
      thread.line.position.copy(from).add(reached).multiplyScalar(0.5);
      thread.line.scale.y = Math.max(0.001, from.distanceTo(reached));
      thread.line.quaternion.setFromUnitVectors(UP, whole.normalize());
      thread.line.material.opacity = 0.85 * (1 - age / LINGER_MS) ** 2;
      thread.head.position.copy(reached);
      thread.head.quaternion.copy(thread.line.quaternion);
    }
  }
}
