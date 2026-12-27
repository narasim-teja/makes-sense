// Small things every part of the page needs from the document.

/** The element with this id; the page's own markup has it. */
export const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** The value a CSS variable holds, for drawing outside CSS. */
export function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}
