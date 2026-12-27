// Fetches the monitor's program and its model, sets the stage with them, and ties the stage to the page's address.

import { read, written } from "./link";
import { Stage } from "./stage";
import { World } from "./world";

function drawsSolid(): boolean {
  const probe = document.createElement("canvas").getContext("webgl2");
  probe?.getExtension("WEBGL_lose_context")?.loseContext();
  return probe !== null;
}

async function bytes(name: string): Promise<Uint8Array> {
  const response = await fetch(`${import.meta.env.BASE_URL}${name}`);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

/** Keeps the stage and the page's address saying the same place, whichever of the two changes. */
function address(stage: Stage): void {
  const write = () => {
    const hash = written(stage.state);
    if (hash !== location.hash) history.replaceState(null, "", hash || location.pathname + location.search);
  };
  write();
  stage.subscribe(write);
  addEventListener("hashchange", () => stage.go(read(location.hash)));
}

export async function load(): Promise<Stage> {
  const [wasm, model] = await Promise.all([bytes("world.wasm"), bytes("model.bin")]);
  const stage = new Stage(new World(wasm, model), read(location.hash), {
    solid: drawsSolid(),
    paused: matchMedia("(prefers-reduced-motion: reduce)").matches,
  });
  address(stage);
  return stage;
}
