import { useEffect, useRef } from "react";
import { boards } from "../boards";
import { type BoardName, boardNames } from "../pose";
import type { Stage } from "../stage";

const button = "min-h-11 font-[580] text-ink underline-offset-4 hover:underline";

/** The board being looked at: what it decides, and how to read it. */
export function BoardNote({ stage, board }: { stage: Stage; board: BoardName }) {
  const at = boardNames.indexOf(board);
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => heading.current?.focus({ preventScroll: true }), []);
  return (
    <div className="pointer-events-auto max-w-[34rem] text-[0.9375rem]/[1.5] text-pretty text-soft min-[87.5rem]:max-w-[27rem]">
      <h2
        ref={heading}
        tabIndex={-1}
        className="mb-1 text-2xl/[1.1] font-[660] tracking-[-0.015em] text-ink outline-none"
      >
        {boards[at].name}
      </h2>
      <p>
        {boards[at].says} Each pixel is a weight, each row what one unit reads. A row lights with how strongly its unit
        just fired.
      </p>
      <p className="flex gap-5">
        <button type="button" className={button} onClick={() => stage.look(null)}>
          Back to the whole
        </button>
        <button type="button" className={button} onClick={() => stage.look(boardNames[(at + 1) % boardNames.length])}>
          Next board
        </button>
      </p>
    </div>
  );
}
