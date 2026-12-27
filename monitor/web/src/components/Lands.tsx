import { FAST, type Stage, type State } from "../stage";
import { type Land, lands } from "../world";

const names: Record<Land, string> = {
  mountain: "Mountains",
  desert: "Desert",
  island: "Island",
  snowfield: "Snowfield",
};
const quiet =
  "min-h-11 text-sm font-[540] underline-offset-[6px] transition-colors duration-150 hover:text-ink disabled:cursor-default disabled:text-soft disabled:no-underline disabled:opacity-60";

/** Where to be, whether time runs and how fast, and whether the monitor is open. */
export function Lands({ stage, state }: { stage: Stage | null; state: State }) {
  const { land, fast, paused, open, solid } = state;
  return (
    <fieldset disabled={!stage} className="flex flex-wrap items-center gap-x-5">
      <fieldset className="flex flex-wrap gap-x-4">
        <legend className="sr-only">Land</legend>
        {lands.map((l) => (
          <button
            key={l}
            type="button"
            aria-pressed={l === land}
            onClick={() => stage?.visit(l)}
            className={`${quiet} ${l === land ? "text-ink underline decoration-2" : "text-soft"}`}
          >
            {names[l]}
          </button>
        ))}
      </fieldset>
      <fieldset className="flex gap-x-4">
        <legend className="sr-only">Time</legend>
        <button type="button" onClick={() => stage?.pause(!paused)} className={`${quiet} min-w-11 text-left text-soft`}>
          {paused ? "Play" : "Pause"}
        </button>
        <button
          type="button"
          aria-pressed={fast}
          onClick={() => stage?.hurry(!fast)}
          title={`${FAST} times the monitor's pace`}
          className={`${quiet} ${fast ? "text-ink underline decoration-2" : "text-soft"}`}
        >
          Hurry time
        </button>
      </fieldset>
      {solid && (
        <button
          type="button"
          aria-expanded={open}
          onClick={() => stage?.open(!open)}
          className="min-h-11 rounded-md border border-rule px-4 text-sm font-[580] transition-colors duration-150 hover:border-soft disabled:cursor-default disabled:border-rule disabled:text-soft disabled:opacity-60"
        >
          {open ? "Close the monitor" : "Open the monitor"}
        </button>
      )}
    </fieldset>
  );
}
