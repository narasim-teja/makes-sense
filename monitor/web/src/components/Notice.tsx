import type { State } from "../stage";
import { room } from "./Screens";

/** What stands on the bench while no world does: that it is coming, or that it is not. */
export function Notice({ screen }: Pick<State, "screen">) {
  return (
    <div className={`relative grid place-items-center ${room} ${screen === "coming" ? "pointer-events-none" : ""}`}>
      {screen === "failed" ? (
        <p role="alert" className="text-lg">
          The world did not load.{" "}
          <button
            type="button"
            className="min-h-11 font-[580] underline underline-offset-4"
            onClick={() => location.reload()}
          >
            Try again
          </button>
        </p>
      ) : (
        // a quick load is over before the line would show
        <p role="status" className="animate-arrive text-soft [animation-delay:300ms] motion-reduce:animate-none">
          Loading the world
        </p>
      )}
    </div>
  );
}
