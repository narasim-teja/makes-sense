import { useEffect, useRef } from "react";
import type { Label } from "../boards";
import { type BoardName, boardNames, type Part } from "../pose";
import type { Stage } from "../stage";

const isBoard = (part: Part): part is BoardName => (boardNames as readonly string[]).includes(part);
const pages = { all: "", wide: "max-sm:hidden", phone: "sm:hidden" };

/** The names of the monitor's parts, kept beside them by the scene; the model's boards can be picked by theirs. */
export function Labels({ stage, labels, shown }: { stage: Stage; labels: Label[]; shown: boolean }) {
  const all = useRef<(HTMLElement | null)[]>([]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    stage.onMarks = (marks, strength) => {
      if (box.current) box.current.style.opacity = String(strength);
      marks.forEach(({ x, y, stem, side }, k) => {
        const at = all.current[k];
        if (!at) return;
        at.style.translate = `${x}px ${y}px`;
        at.dataset.side = String(side);
        at.style.setProperty("--stem", `${stem + 8}px`);
      });
    };
    return () => {
      stage.onMarks = () => {};
    };
  }, [stage]);
  return (
    <div
      ref={box}
      inert={!shown}
      className="pointer-events-none absolute inset-0 text-[0.8125rem] font-[560]"
      style={{ opacity: 0 }}
    >
      {labels.map(({ part, name, below, on }, k) => (
        <div
          key={name}
          ref={(element) => {
            all.current[k] = element;
          }}
          className={`group absolute top-0 left-0 ${pages[on]}`}
        >
          {below ? (
            <>
              <span className="absolute top-0.5 h-[var(--stem)] w-px bg-soft/60" />
              <span className="absolute top-[calc(var(--stem)+4px)] -translate-x-1/2 whitespace-nowrap text-soft">
                {name}
              </span>
            </>
          ) : isBoard(part) && on !== "phone" ? (
            <button
              type="button"
              data-board={part}
              onClick={() => stage.look(part)}
              className="pointer-events-auto absolute bottom-0.5 min-h-9 whitespace-nowrap text-ink underline decoration-rule underline-offset-[5px] transition-colors hover:decoration-ink"
            >
              {name}
            </button>
          ) : (
            <span className="absolute bottom-2.5 whitespace-nowrap text-soft max-sm:group-data-[side=1]:right-1.5 max-sm:group-data-[side=-1]:left-1.5 max-sm:-bottom-3">
              {name}
            </span>
          )}
        </div>
      ))}
    </div>
  );
}
