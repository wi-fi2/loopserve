import { defineConfig, type Plugin } from "vite";
import { readFileSync } from "node:fs";

// Fills {{fmt.key}}, {{src.key}}, {{sha}}, {{short}} and {{hero_svg}} in index.html from the JSON that
// scripts/build-data.mjs wrote from results/, so the static page carries the committed numbers.
function fillFromData(): Plugin {
  return {
    name: "fill-from-data",
    transformIndexHtml(html) {
      const data = JSON.parse(readFileSync("public/data/summary.json", "utf8"));
      const hero = readFileSync(".gen/hero.svg", "utf8");
      const out = html.replace(/\{\{\s*([\w.]+)\s*\}\}/g, (_, key: string) => {
        if (key === "hero_svg") return hero;
        if (key === "sha") return data.sha;
        if (key === "short") return data.short;
        const [ns, name] = key.split(".");
        const v = ns === "fmt" ? data.fmt[name] : ns === "src" ? data.sources[name]?.url : undefined;
        if (v === undefined) throw new Error(`index.html: no data for {{${key}}}`);
        return String(v);
      });
      return out;
    },
  };
}

export default defineConfig({
  base: "/loopserve/",
  plugins: [fillFromData()],
  build: { target: "es2022", assetsInlineLimit: 0 },
});
