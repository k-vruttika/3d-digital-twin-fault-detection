/**
 * The generated research reports (experiments/results/*.md) and their plots (*.png), read straight
 * from the repository at build time (Vite glob import). Nothing is copied or typed by hand: the page
 * shows exactly what the scripts wrote. Reports load on demand; plots are URLs (emitted as assets).
 */
const MARKDOWN = import.meta.glob<string>("../../../../experiments/results/*.md", { query: "?raw", import: "default" });
const IMAGES = import.meta.glob<string>("../../../../experiments/results/*.png", { query: "?url", import: "default", eager: true });

export interface ReportEntry {
  /** file name without .md, e.g. "E1_clean" (also the URL segment) */
  name: string;
  load: () => Promise<string>;
}

const fileName = (path: string): string => path.split("/").pop() ?? path;

/** Display order: the main studies first, then the rest alphabetically. */
const ORDER = ["E1_clean", "robustness", "e5_explain", "real_data", "drift", "live_inference"];

export const REPORTS: ReportEntry[] = Object.entries(MARKDOWN)
  .map(([path, load]) => ({ name: fileName(path).replace(/\.md$/, ""), load }))
  .sort((a, b) => {
    const ia = ORDER.indexOf(a.name);
    const ib = ORDER.indexOf(b.name);
    return (ia < 0 ? ORDER.length : ia) - (ib < 0 ? ORDER.length : ib) || a.name.localeCompare(b.name);
  });

const IMAGE_BY_NAME = new Map(Object.entries(IMAGES).map(([path, url]) => [fileName(path), url]));

/** A plot referenced by a report ("E1_clean_lead_times.png") as its URL, or null. */
export function imageUrl(src: string): string | null {
  return IMAGE_BY_NAME.get(fileName(src)) ?? null;
}

/** The report's own title: its first heading, else the file name. */
export function reportTitle(md: string, fallback: string): string {
  const m = /^#{1,6}\s+(.+)$/m.exec(md);
  return m?.[1]?.trim() ?? fallback;
}
