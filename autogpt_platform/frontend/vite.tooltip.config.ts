import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

// Next's client build turns each export of a "use server" module (only async
// functions are allowed there) into a call to the server, so what the module
// imports never reaches the browser. The fixtures get the same boundary.
function serverActionsStayOnTheServer(): Plugin {
  return {
    name: "server-actions-stay-on-the-server",
    enforce: "pre",
    transform(code, id) {
      if (id.includes("/node_modules/")) return null;
      if (!/^\s*["']use server["']/.test(code)) return null;
      const names = [
        ...code.matchAll(/export\s+async\s+function\s+(\w+)/g),
      ].map((match) => match[1]);
      return names
        .map(
          (name) =>
            `export async function ${name}() { throw new Error("${name} runs on the server"); }`,
        )
        .join("\n");
    },
  };
}

export default defineConfig({
  plugins: [serverActionsStayOnTheServer(), react()],
  define: { "process.env": {} },
  resolve: { alias: { "@": path.resolve(__dirname, "src") } },
});
