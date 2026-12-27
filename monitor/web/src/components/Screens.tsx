import { type KeyboardEvent, useEffect, useRef } from "react";
import { FlatPicture } from "../flat";
import type { Scene } from "../scene";
import type { Screen, Stage } from "../stage";
import type { Land } from "../world";

interface Props {
  stage: Stage;
  land: Land;
}

/** The bench: where the monitor stands on the page. A phone gives it the page's whole width. */
export const room = "col-start-1 row-start-2 min-h-[62vw] sm:min-h-0 max-sm:-mx-3";

/** Hands the stage a screen for as long as the page shows it. */
function useScreen(stage: Stage, make: () => Promise<Screen> | null, failed: () => void): void {
  const how = useRef({ make, failed });
  useEffect(() => {
    let detach: (() => void) | null = null,
      gone = false;
    how.current
      .make()
      ?.then((screen) => {
        if (gone) screen.dispose();
        else detach = stage.attach(screen);
      })
      .catch((reason: unknown) => {
        console.error(reason);
        if (!gone) how.current.failed();
      });
    return () => {
      gone = true;
      detach?.();
    };
  }, [stage]);
}

const EACH = 6; // degrees a key turns it
const turns: Record<string, [number, number]> = {
  ArrowLeft: [-EACH, 0],
  ArrowRight: [EACH, 0],
  ArrowUp: [0, -EACH / 2],
  ArrowDown: [0, EACH / 2],
};

/** The monitor as an object that can be turned and opened. Its canvas is the whole page, so that it may leave its bench. */
export function Solid({ stage, land }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const bench = useRef<HTMLDivElement>(null);
  const scene = useRef<Scene | null>(null);
  useScreen(
    stage,
    () => {
      const at = canvas.current,
        stand = bench.current;
      if (!at || !stand) return null;
      // three.js comes once the words are up
      return import("../scene").then(({ Scene }) => {
        scene.current = new Scene(at, stand, stage.world, {
          opened: (open) => stage.open(open, true),
          marks: (marks, strength) => stage.onMarks(marks, strength),
          lost: () => stage.flatten(),
        });
        return scene.current;
      });
    },
    () => stage.flatten(),
  );
  const onKeyDown = (event: KeyboardEvent) => {
    const turn = turns[event.key];
    if (!turn) return;
    event.preventDefault();
    scene.current?.nudge(...turn);
  };
  return (
    <>
      <div
        // biome-ignore lint/a11y/noNoninteractiveTabindex: an application is operated: the arrow keys turn it
        tabIndex={0}
        onKeyDown={onKeyDown}
        role="application"
        aria-label={`The ${land} world, living in the monitor. The arrow keys turn the monitor.`}
        className="absolute inset-0 focus-visible:-outline-offset-4"
      >
        <canvas ref={canvas} className="size-full cursor-grab touch-pan-y touch-pinch-zoom active:cursor-grabbing" />
      </div>
      <div ref={bench} className={`pointer-events-none ${room}`} />
    </>
  );
}

/** The same world on a flat screen, for a browser that draws no 3D. */
export function Flat({ stage, land }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useScreen(
    stage,
    () => (canvas.current ? Promise.resolve(new FlatPicture(canvas.current, stage.world)) : null),
    () => stage.fail(),
  );
  return (
    <div className={`relative grid place-items-center [container-type:size] ${room}`}>
      <canvas
        ref={canvas}
        className="box-content aspect-video w-[min(100cqw-20px,(100cqh-34px)*16/9)] rounded-md border-x-[10px] border-t-[10px] border-b-[24px] border-case [image-rendering:pixelated]"
        role="img"
        aria-label={`The ${land} world, living on the monitor's screen`}
      />
    </div>
  );
}
