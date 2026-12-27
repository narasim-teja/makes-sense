import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { boards, labelled } from "./boards";
import { Bar } from "./components/Bar";
import { BoardNote } from "./components/BoardNote";
import { Labels } from "./components/Labels";
import { Lands } from "./components/Lands";
import { Notice } from "./components/Notice";
import { Presses } from "./components/Presses";
import { Flat, Solid } from "./components/Screens";
import sizes from "./generated/sizes.json";
import { type BoardName, boardNames } from "./pose";
import { beginning, type Stage } from "./stage";

/** The world, once its program and model are here; or that they are not coming. */
function useStage(coming: Promise<Stage>): Stage | "lost" | null {
  const [stage, setStage] = useState<Stage | "lost" | null>(null);
  useEffect(() => {
    coming.then(setStage, (reason: unknown) => {
      console.error(reason);
      setStage("lost");
    });
  }, [coming]);
  return stage;
}

/** Leaving a board, the keyboard's place goes back to that board's name. */
function useWayBack(board: BoardName | null): void {
  const last = useRef(board);
  useEffect(() => {
    const from = last.current;
    last.current = board;
    if (!from || board) return;
    const names = document.querySelectorAll<HTMLElement>(`[data-board="${from}"]`);
    [...names].find((name) => name.offsetParent)?.focus({ preventScroll: true });
  }, [board]);
}

const nothing = () => () => {};

export function App({ coming }: { coming: Promise<Stage> }) {
  const found = useStage(coming);
  const stage = found === "lost" ? null : found;
  const state = useSyncExternalStore(stage?.subscribe ?? nothing, stage?.snapshot ?? (() => beginning));
  useWayBack(state.board);

  useEffect(() => {
    if (!stage) return;
    const back = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      if (stage.state.board) stage.look(null);
      else stage.open(false);
    };
    addEventListener("keydown", back);
    return () => removeEventListener("keydown", back);
  }, [stage]);

  const Screen = state.solid ? Solid : Flat;
  const screen = found === "lost" ? "failed" : state.screen;
  return (
    <main className="page relative overflow-hidden hero:max-sm:min-h-0">
      {stage && <Screen stage={stage} land={state.land} />}
      {screen !== "here" && <Notice screen={screen} />}
      <Bar />
      {stage && state.solid && <Labels stage={stage} labels={labelled} shown={state.open && !state.board} />}
      <section className="pointer-events-none relative row-start-3 grid animate-arrive items-end gap-x-10 gap-y-5 pt-3 motion-reduce:animate-none lg:grid-cols-[minmax(0,1fr)_auto] min-[87.5rem]:grid-cols-[minmax(0,24.5rem)_minmax(0,1fr)_auto]">
        <h1 className="text-[clamp(1.75rem,2.65vw,2.5rem)]/[1.05] font-[660] tracking-[-0.022em] text-balance [font-stretch:106%] lg:max-[87.4375rem]:row-start-1">
          There is a small living world in this monitor.
        </h1>
        {stage && state.board ? (
          <BoardNote key={state.board} stage={stage} board={state.board} />
        ) : (
          <div className="max-w-[34rem] text-[0.9375rem]/[1.5] text-pretty text-soft min-[87.5rem]:max-w-[27rem]">
            {state.open ? (
              <>
                <p>
                  Pulled apart: the picture in the layers it is drawn in, then the chip, then the model that runs it
                  all, a pixel for every weight. Pick one of its four boards.
                </p>
                <p className="pointer-events-auto flex gap-5 sm:hidden">
                  {boardNames.map((name, k) => (
                    <button
                      key={name}
                      type="button"
                      data-board={name}
                      className="min-h-11 font-[580] text-ink underline decoration-rule underline-offset-[5px]"
                      onClick={() => stage?.look(name)}
                    >
                      {boards[k].name}
                    </button>
                  ))}
                </p>
              </>
            ) : (
              <>
                <p>
                  A {Math.round(sizes.parameters / 1000)}K-parameter world model running on the monitor’s own chip at
                  345 MHz, with just 22 KB of RAM for the model and its world. It has learned how weather, plants and
                  animals evolve. Here, the same model runs in your browser.
                </p>
                {state.solid ? (
                  stage && (
                    <p className="text-ink">
                      <span className="hero:motion-safe:lg:hidden">
                        Drag to look around inside. Keep going and it opens.
                      </span>
                      <span className="hidden hero:motion-safe:lg:inline">
                        Scroll to open it, or drag to look inside.
                      </span>
                    </p>
                  )
                ) : (
                  <p role="status" className="text-ink">
                    The monitor could not be drawn in 3D, so this is its screen alone. To open it, reload the page or
                    use a browser with WebGL.
                  </p>
                )}
              </>
            )}
          </div>
        )}
        <div className="pointer-events-auto grid gap-3 lg:justify-items-end lg:max-[87.4375rem]:col-start-2 lg:max-[87.4375rem]:row-span-2 lg:max-[87.4375rem]:row-start-1">
          <Presses stage={stage} press={state.press} left={state.left} />
          <Lands stage={stage} state={state} />
        </div>
      </section>
    </main>
  );
}
