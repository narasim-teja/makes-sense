import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// A relative base, so the built page works from any folder (GitHub Pages serves it from one).
// The project's mark lives at the top of the repository, for every page: let the dev server read it.
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  server: { fs: { allow: ["../.."] } },
});
