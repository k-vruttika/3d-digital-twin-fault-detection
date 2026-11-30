/**
 * A small Markdown renderer for the generated reports in experiments/results/ (no dependency):
 * headings, paragraphs, lists, tables, fenced code, quotes, images, and inline code, bold, italic,
 * links. It builds React elements (no HTML injection). Images are resolved by file name.
 */
import type { ReactNode } from "react";

export type ImageResolver = (src: string) => string | null;

const INLINE = /(`[^`]+`|!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*\s][^*]*\*|_[^_\s][^_]*_)/g;

export function inline(text: string, img: ImageResolver, key = "i"): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  let n = 0;
  for (const m of text.matchAll(INLINE)) {
    const tok = m[0];
    const at = m.index;
    if (at > last) out.push(text.slice(last, at));
    const k = `${key}-${String(n++)}`;
    if (tok.startsWith("`")) out.push(<code key={k}>{tok.slice(1, -1)}</code>);
    else if (tok.startsWith("![")) {
      const mm = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(tok);
      const src = mm === null ? null : img(mm[2] ?? "");
      out.push(src === null ? (mm?.[1] ?? "") : <img key={k} src={src} alt={mm?.[1] ?? ""} loading="lazy" />);
    } else if (tok.startsWith("[")) {
      const mm = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(tok);
      const href = mm?.[2] ?? "";
      out.push(
        /^https?:\/\//.test(href) ? (
          <a key={k} href={href} target="_blank" rel="noreferrer">
            {mm?.[1]}
          </a>
        ) : (
          <span key={k}>{mm?.[1]}</span>
        ),
      );
    } else if (tok.startsWith("**")) out.push(<strong key={k}>{inline(tok.slice(2, -2), img, k)}</strong>);
    else out.push(<em key={k}>{inline(tok.slice(1, -1), img, k)}</em>);
    last = at + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

const cells = (row: string): string[] =>
  row
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((c) => c.trim());

export function renderMarkdown(md: string, img: ImageResolver): ReactNode[] {
  const lines = md.replace(/\r\n/g, "\n").split("\n");
  const out: ReactNode[] = [];
  let i = 0;
  let k = 0;
  const key = (): string => `b${String(k++)}`;
  while (i < lines.length) {
    const line = lines[i] ?? "";
    if (line.trim() === "") {
      i++;
      continue;
    }
    const h = /^(#{1,6})\s+(.*)$/.exec(line);
    if (h !== null) {
      const level = Math.min(6, (h[1] ?? "#").length + 1);
      const Tag = `h${String(level)}` as "h2";
      out.push(<Tag key={key()}>{inline(h[2] ?? "", img)}</Tag>);
      i++;
      continue;
    }
    if (line.startsWith("```")) {
      const body: string[] = [];
      i++;
      while (i < lines.length && !(lines[i] ?? "").startsWith("```")) body.push(lines[i++] ?? "");
      i++;
      out.push(
        <pre key={key()}>
          <code>{body.join("\n")}</code>
        </pre>,
      );
      continue;
    }
    if (line.trimStart().startsWith("|") && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1] ?? "")) {
      const head = cells(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && (lines[i] ?? "").trimStart().startsWith("|")) rows.push(cells(lines[i++] ?? ""));
      out.push(
        <div className="md-table" key={key()}>
          <table>
            <thead>
              <tr>
                {head.map((c, j) => (
                  <th key={j}>{inline(c, img)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, ri) => (
                <tr key={ri}>
                  {r.map((c, j) => (
                    <td key={j}>{inline(c, img)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      const ordered = /^\s*\d+\./.test(line);
      const items: string[] = [];
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i] ?? "")) {
        let item = (lines[i] ?? "").replace(/^\s*([-*]|\d+\.)\s+/, "");
        i++;
        while (i < lines.length && /^\s{2,}\S/.test(lines[i] ?? "") && !/^\s*([-*]|\d+\.)\s+/.test(lines[i] ?? "")) item += ` ${(lines[i++] ?? "").trim()}`;
        items.push(item);
      }
      const List = ordered ? "ol" : "ul";
      out.push(
        <List key={key()}>
          {items.map((it, j) => (
            <li key={j}>{inline(it, img)}</li>
          ))}
        </List>,
      );
      continue;
    }
    if (line.startsWith(">")) {
      const body: string[] = [];
      while (i < lines.length && (lines[i] ?? "").startsWith(">")) body.push((lines[i++] ?? "").replace(/^>\s?/, ""));
      out.push(<blockquote key={key()}>{inline(body.join(" "), img)}</blockquote>);
      continue;
    }
    const para: string[] = [];
    while (
      i < lines.length &&
      (lines[i] ?? "").trim() !== "" &&
      !/^(#{1,6}\s|```|>|\s*([-*]|\d+\.)\s+)/.test(lines[i] ?? "") &&
      !((lines[i] ?? "").trimStart().startsWith("|") && /^\s*\|?\s*:?-{3,}/.test(lines[i + 1] ?? ""))
    )
      para.push(lines[i++] ?? "");
    out.push(<p key={key()}>{inline(para.join(" "), img)}</p>);
  }
  return out;
}
