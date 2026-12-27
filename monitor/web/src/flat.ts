// The picture on a flat screen, for a browser with no WebGL: nothing to turn, nothing to open.

import type { Screen } from "./stage";
import type { World } from "./world";

export class FlatPicture implements Screen {
  private readonly image: ImageData;
  private readonly context: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement, world: World) {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("this browser has no canvas to draw on");
    canvas.width = world.width;
    canvas.height = world.height;
    this.context = context;
    this.image = context.createImageData(world.width, world.height);
  }

  show(world: World): void {
    const colours = world.colours(),
      whole = world.whole(),
      to = this.image.data;
    whole.forEach((ink, i) => {
      to.set([colours[3 * ink], colours[3 * ink + 1], colours[3 * ink + 2], 255], 4 * i);
    });
    this.context.putImageData(this.image, 0, 0);
  }

  light(): void {}
  arrive(): void {}
  setOpen(): void {}
  roll(): void {}
  look(): void {}
  draw(): void {}
  dispose(): void {}
}
