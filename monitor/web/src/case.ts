// The monitor around the picture: its case, the back it opens from, and the board with the chip. Plain
// stand-ins at the screen's true proportions, not a survey of the real parts.

import * as THREE from "three";
import { BEZEL, SCREEN } from "./pose";

const W = SCREEN.width / 2,
  H = SCREEN.height / 2;

function rounded(
  shape: THREE.Shape | THREE.Path,
  left: number,
  bottom: number,
  right: number,
  top: number,
  r: number,
): void {
  shape.moveTo(left + r, bottom);
  shape.lineTo(right - r, bottom).quadraticCurveTo(right, bottom, right, bottom + r);
  shape.lineTo(right, top - r).quadraticCurveTo(right, top, right - r, top);
  shape.lineTo(left + r, top).quadraticCurveTo(left, top, left, top - r);
  shape.lineTo(left, bottom + r).quadraticCurveTo(left, bottom, left + r, bottom);
}

const outer = () => {
  const shape = new THREE.Shape();
  rounded(shape, -W - BEZEL.side, -H - BEZEL.chin, W + BEZEL.side, H + BEZEL.side, 4);
  return shape;
};

const solid = (colour: THREE.Color) =>
  new THREE.MeshStandardMaterial({ color: colour, roughness: 0.62, metalness: 0.05, transparent: true });

/** Its front, with the opening the screen fills. */
export function front(colour: THREE.Color): THREE.Mesh {
  const shape = outer();
  const hole = new THREE.Path();
  rounded(hole, -W, -H, W, H, 0.01);
  shape.holes.push(hole);
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: 9,
    bevelEnabled: true,
    bevelSize: 0.7,
    bevelThickness: 0.7,
    bevelSegments: 2,
  });
  geometry.translate(0, 0, -9);
  return new THREE.Mesh(geometry, solid(colour));
}

export function back(colour: THREE.Color): THREE.Mesh {
  const geometry = new THREE.ExtrudeGeometry(outer(), {
    depth: 6,
    bevelEnabled: true,
    bevelSize: 0.7,
    bevelThickness: 0.7,
    bevelSegments: 2,
  });
  geometry.translate(0, 0, -6);
  return new THREE.Mesh(geometry, solid(colour));
}

/** The board: a chip in the middle, and enough around it to read as one. */
export function chip(colours: {
  board: THREE.Color;
  part: THREE.Color;
  chip: THREE.Color;
  pin: THREE.Color;
}): THREE.Group {
  const group = new THREE.Group();
  const box = (x: number, y: number, w: number, h: number, d: number, colour: THREE.Color) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), solid(colour));
    mesh.position.set(x, y, d / 2);
    group.add(mesh);
  };
  const plate = new THREE.Mesh(new THREE.BoxGeometry(2 * W, 2 * H, 3), solid(colours.board));
  plate.position.z = -1.5;
  group.add(plate);
  const size = 62,
    pins = 16;
  for (let k = 0; k < pins; k++) {
    const along = ((k + 0.5) / pins - 0.5) * (size - 8);
    for (const side of [-1, 1]) {
      box(along, side * (size / 2 + 3), 1.6, 6, 2, colours.pin);
      box(side * (size / 2 + 3), along, 6, 1.6, 2, colours.pin);
    }
  }
  box(0, 0, size, size, 7, colours.chip);
  for (const [x, y, w, h, d] of [
    [-165, 78, 74, 40, 16],
    [-172, -10, 40, 58, 12],
    [-150, -92, 96, 22, 9],
    [-78, 84, 22, 22, 18],
    [-46, 96, 12, 26, 14],
    [96, 62, 26, 34, 6],
    [132, 62, 26, 34, 6],
    [104, -70, 60, 26, 10],
    [186, 66, 38, 78, 14],
    [190, -58, 30, 60, 11],
    [34, -98, 70, 14, 12],
  ])
    box(x, y, w, h, d, colours.part);
  return group;
}
