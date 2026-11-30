/**
 * The full-screen background scene behind the glass: the isometric factory with dotted flow lines
 * (design-ref/acc_blush_*.html). Both themes are in the page and cross-fade on a theme switch; the
 * dotted lines drift slowly (CSS, off under prefers-reduced-motion). Purely decorative.
 */
import darkSvg from "./bg-dark.svg?raw";
import lightSvg from "./bg-light.svg?raw";

export function Background() {
  return (
    <div className="app-bg" aria-hidden="true">
      {/* static, trusted assets from the repository */}
      <div className="app-bg-layer app-bg-light" dangerouslySetInnerHTML={{ __html: lightSvg }} />
      <div className="app-bg-layer app-bg-dark" dangerouslySetInnerHTML={{ __html: darkSvg }} />
    </div>
  );
}
