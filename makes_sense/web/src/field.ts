// The text field a phone types into: it brings up the OS keyboard, and every edit it would make becomes a key for
// the page instead. Its own value stays empty, so the desk is the only text. Keys with a name (Backspace, Enter,
// Tab, Esc) come as keydown events and are the page's keydown handler's; this takes what the OS keyboard inserts.
import type { PageKey } from "./session";

const PRINTABLE = /^[ -~]$/;

/** Turn the field's input into `press` calls, a character at a time. */
export function attachField(field: HTMLInputElement, press: (key: PageKey) => void): void {
  let composing = false;
  const typeAll = (text: string) => {
    for (const char of text.replace(/[‘’]/g, "'").replace(/[“”]/g, '"')) {
      if (PRINTABLE.test(char)) press({ kind: "char", char });
    }
  };
  field.addEventListener("beforeinput", (event) => {
    if (event.inputType.startsWith("delete") && event.cancelable) {
      event.preventDefault(); // Backspace came as a keydown; the field has nothing to delete
    } else if (!composing && event.cancelable && event.data) {
      event.preventDefault();
      typeAll(event.data);
    }
  });
  // A keyboard that composes (most phone keyboards, while suggesting) inserts as it goes: take the word at its end.
  field.addEventListener("compositionstart", () => (composing = true));
  field.addEventListener("compositionend", () => {
    composing = false;
    typeAll(field.value);
    field.value = "";
  });
  field.addEventListener("input", () => {
    if (composing || !field.value) return;
    typeAll(field.value);
    field.value = "";
  });
}
