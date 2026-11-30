#!/usr/bin/env node
/**
 * Contrast check for the v2 "Blush glass" tokens (DESIGN.md). Zero dependencies.
 *
 * Reads src/dashboard/tokens.css, resolves the light (:root) and dark (:root[data-theme="dark"])
 * themes and rebuilds the glass the browser composites, layer by layer, over the worst-case
 * backdrop (--backdrop: the page colour that gives the least contrast):
 *
 *   surface = backdrop + --g-frame + --g-surface        (frame body: vitals, labels)
 *   card    = surface  + --g-card                        (cards)
 *   row     = card     + --g-card2                       (alert rows inside cards)
 *   pill    = surface  + --g-pill                        (inactive top pills)
 *   popover = surface  + --g-popover                     (status panel, menus)
 *
 * and asserts WCAG 2.x ratios:
 *
 *   text       --ink, --muted on surface, card, row and popover                  >= 4.5
 *   status     every --*-ink (warn, fault, ok, unusual, idle) on card and row     >= 4.5
 *   pills      --pill-ink on pill; --pill-active-ink on --pill-active            >= 4.5
 *   chips      --chip-ink on --chip; --accent-ink on --accent                    >= 4.5
 *   dots       every --*-dot (status dot on a tag) on --chip                      >= 3.0
 *   distinct   minimum OKLab distance between the four status fills and accent   >= 0.10
 *
 * Exit code 1 with a list of failures, 0 otherwise. Run by `npm test` (package.json).
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const TOKENS = resolve(here, "../src/dashboard/tokens.css");
const STATUS = ["warn", "fault", "ok", "unusual", "idle"];
const AA = 4.5;
const NON_TEXT = 3.0;
const MIN_DISTANCE = 0.1;

function block(css, selector) {
  const start = css.indexOf(`${selector} {`);
  if (start < 0) throw new Error(`tokens.css: no "${selector} {" block`);
  const end = css.indexOf("}", start);
  const vars = {};
  for (const m of css.slice(start, end).matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) vars[m[1]] = m[2].trim();
  return vars;
}

/** #RRGGBB, rgb(r g b / a) or rgba(r, g, b, a) -> { rgb: [0..1]*3, a } */
function color(value, name) {
  const hex = /^#([0-9a-f]{6})$/i.exec(value);
  if (hex) return { rgb: [0, 2, 4].map((i) => parseInt(hex[1].slice(i, i + 2), 16) / 255), a: 1 };
  const m = /^rgba?\(\s*([\d.]+)[\s,]+([\d.]+)[\s,]+([\d.]+)\s*(?:[,/]\s*([\d.]+))?\s*\)$/.exec(value);
  if (m) return { rgb: [m[1], m[2], m[3]].map((v) => Number(v) / 255), a: m[4] === undefined ? 1 : Number(m[4]) };
  throw new Error(`tokens.css: ${name} = "${value}" is not a colour this script can read`);
}

const lin = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
const luminance = ([r, g, b]) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
function ratio(a, b) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}
const over = (top, bottom) => top.rgb.map((t, i) => t * top.a + bottom[i] * (1 - top.a));
function oklab(rgb) {
  const [r, g, b] = rgb.map(lin);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}
const distance = (a, b) => Math.hypot(...oklab(a).map((v, i) => v - oklab(b)[i]));
const hex = (rgb) => `#${rgb.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("").toUpperCase()}`;

function check(theme, vars) {
  const c = (name) => {
    if (!(name in vars)) throw new Error(`tokens.css (${theme}): ${name} is not defined`);
    return color(vars[name], name);
  };
  const solid = (name) => c(name).rgb;
  const backdrop = solid("--backdrop");
  const surface = over(c("--g-surface"), over(c("--g-frame"), backdrop));
  const card = over(c("--g-card"), surface);
  const row = over(c("--g-card2"), card);
  const pill = over(c("--g-pill"), surface);
  const popover = over(c("--g-popover"), surface);
  const layers = { surface, card, row, popover };
  const results = [];
  const expect = (label, fg, bg, min) => results.push({ theme, label, ratio: ratio(fg, bg), min });

  for (const t of ["--ink", "--muted"]) for (const [n, bg] of Object.entries(layers)) expect(`${t} on ${n} (${hex(bg)})`, solid(t), bg, AA);
  for (const s of STATUS) for (const n of ["card", "row"]) expect(`--${s}-ink on ${n}`, solid(`--${s}-ink`), layers[n], AA);
  expect(`--pill-ink on pill (${hex(pill)})`, solid("--pill-ink"), pill, AA);
  expect("--pill-active-ink on --pill-active", solid("--pill-active-ink"), solid("--pill-active"), AA);
  expect("--chip-ink on --chip", solid("--chip-ink"), solid("--chip"), AA);
  expect("--accent-ink on --accent", solid("--accent-ink"), solid("--accent"), AA);
  for (const s of STATUS) {
    expect(`--${s}-dot on --chip`, solid(`--${s}-dot`), solid("--chip"), NON_TEXT);
  }
  const fills = ["--warn", "--fault", "--ok", "--unusual", "--accent"];
  let closest = { d: Infinity, a: "", b: "" };
  for (let i = 0; i < fills.length; i++)
    for (let j = i + 1; j < fills.length; j++) {
      const d = distance(solid(fills[i]), solid(fills[j]));
      if (d < closest.d) closest = { d, a: fills[i], b: fills[j] };
    }
  return { results, closest };
}

const css = readFileSync(TOKENS, "utf8");
const light = block(css, ":root");
const themes = { light, dark: { ...light, ...block(css, ':root[data-theme="dark"]') } };

let failures = 0;
let total = 0;
for (const [theme, vars] of Object.entries(themes)) {
  const { results, closest } = check(theme, vars);
  total += results.length + 1;
  const bad = results.filter((r) => r.ratio < r.min);
  const worst = results.reduce((w, r) => (r.ratio / r.min < w.ratio / w.min ? r : w));
  for (const r of bad) console.error(`FAIL ${theme}: ${r.label} = ${r.ratio.toFixed(2)} (needs ${r.min})`);
  const distinctOk = closest.d >= MIN_DISTANCE;
  if (!distinctOk) console.error(`FAIL ${theme}: ${closest.a} / ${closest.b} are only ${closest.d.toFixed(3)} apart (OKLab; needs ${MIN_DISTANCE})`);
  failures += bad.length + (distinctOk ? 0 : 1);
  console.log(
    `${theme}: ${String(results.length - bad.length)}/${String(results.length)} ratios pass; tightest ${worst.label} = ${worst.ratio.toFixed(2)}; ` +
      `closest status pair ${closest.a} / ${closest.b} = ${closest.d.toFixed(3)}`,
  );
}
if (failures > 0) {
  console.error(`contrast check: ${String(failures)} of ${String(total)} checks failed (DESIGN.md)`);
  process.exit(1);
}
console.log(`contrast check: all ${String(total)} checks pass (DESIGN.md)`);
