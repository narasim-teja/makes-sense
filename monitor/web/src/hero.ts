// The page as the first screen of the writeup, in a frame there (?hero). The page around it has the bar, the heading and
// the wheel. The two talk in messages: this one says how tall a phone needs the frame to be and when there is a monitor
// to open, and is told how far the writeup's scrolling opens it.

import type { Stage } from "./stage";

const root = document.documentElement;

export async function hero(coming: Promise<Stage>): Promise<void> {
  if (!new URLSearchParams(location.search).has("hero")) return;
  root.classList.add("hero");
  // the wheel scrolls the page around this one: nothing in here hears of it
  addEventListener("wheel", (event) => event.stopPropagation(), { capture: true });
  if (window.parent === window) return;

  const say = (what: string, more = {}) =>
    window.parent.postMessage({ type: `makes-sense:${what}`, ...more }, location.origin);
  const wide = matchMedia("(min-width: 40rem)"); // Tailwind's sm: from here on it fits any frame
  const tell = () => {
    // the height of what it holds, not of its window
    say("height", { height: wide.matches ? null : document.body.getBoundingClientRect().height });
  };
  new ResizeObserver(tell).observe(document.body);
  wide.addEventListener("change", tell);

  const stage = await coming.catch(() => null); // the page itself says that it did not load
  if (!stage) return;
  addEventListener("message", ({ data, origin, source }) => {
    if (origin === location.origin && source === window.parent && data?.type === "makes-sense:roll")
      stage.roll(data.by);
  });
  let told = false;
  const ready = () => {
    if (told || stage.state.screen !== "here") return;
    told = true;
    say("ready");
  };
  stage.subscribe(ready);
  ready();
}
