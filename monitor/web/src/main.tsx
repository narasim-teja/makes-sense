import "@fontsource-variable/archivo/wdth.css";
import "./style.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import markPng from "../../../brand/mark.png";
// The project's mark, kept at the top of the repository for every page.
import mark from "../../../brand/mark.svg";
import { App } from "./App";
import { $ } from "./dom";
import { hero } from "./hero";
import { load } from "./load";

for (const [rel, href] of [
  ["icon", mark],
  ["apple-touch-icon", markPng],
])
  document.head.append(Object.assign(document.createElement("link"), { rel, href }));

const coming = load();
hero(coming);
createRoot($("root")).render(
  <StrictMode>
    <App coming={coming} />
  </StrictMode>,
);
