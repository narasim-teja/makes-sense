// Small things every part of the page needs from the document.

/** The element with this id; the page's own markup has it. */
export const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export function element(tag: string, className: string, text = ""): HTMLElement {
  const made = document.createElement(tag);
  made.className = className;
  made.textContent = text;
  return made;
}

/** Whether this browser can draw the 3D scene: three.js needs WebGL 2. */
export function hasWebGL(): boolean {
  return document.createElement("canvas").getContext("webgl2") !== null;
}

/** The value a CSS variable holds, for drawing outside CSS. */
export function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
