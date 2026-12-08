/**
 * The full-screen background behind the glass: a soft gradient with a few large blurred glows
 * (blush pink and soft blue, tokens.css --page-* / --glow-*). It is all CSS (shell.css .app-bg),
 * so a theme switch cross-fades it; the glows drift slowly (still in lite graphics mode, graphics.ts).
 * Purely decorative.
 */
export function Background() {
  return <div className="app-bg" aria-hidden="true" />;
}
