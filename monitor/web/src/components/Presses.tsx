import type { Stage } from "../stage";
import type { Press } from "../world";

const buttons: { press: Press; name: string; does: string }[] = [
  { press: "rain", name: "Rain", does: "Bring rain" },
  { press: "sun", name: "Sun", does: "Bring sun" },
  { press: "seeds", name: "Seeds", does: "Scatter seeds" },
  { press: "call", name: "Call", does: "Call the animals" },
];

/** The monitor's own four buttons. One that is being pressed says how long it still is: its colour drains away. */
export function Presses({ stage, press, left }: { stage: Stage | null; press: Press; left: number }) {
  return (
    <fieldset className="flex gap-2.5 max-[24rem]:gap-2" disabled={!stage}>
      <legend className="sr-only">The monitor's buttons</legend>
      {buttons.map((b) => {
        const on = press === b.press;
        const gone = on && stage ? 100 * (1 - left / stage.world.pressSteps) : 100;
        return (
          <button
            key={b.press}
            type="button"
            title={b.does}
            aria-label={b.does}
            aria-pressed={on}
            onClick={() => stage?.press(b.press)}
            className="relative min-h-11 min-w-[4.5rem] overflow-hidden rounded-md bg-key px-4 max-[24rem]:min-w-0 max-[24rem]:flex-1 max-[24rem]:px-2 font-[580] transition-colors duration-150 hover:bg-key-lit active:translate-y-px disabled:cursor-default disabled:text-soft disabled:opacity-60 disabled:hover:bg-key"
          >
            {b.name}
            {/* the same name again on the colour, so that it reads on either side of its edge */}
            <span
              aria-hidden="true"
              className="absolute inset-0 grid place-items-center bg-signal text-signal-ink transition-[clip-path] duration-300 ease-linear motion-reduce:transition-none"
              style={{ clipPath: `inset(0 ${gone}% 0 0)` }}
            >
              {b.name}
            </span>
          </button>
        );
      })}
    </fieldset>
  );
}
