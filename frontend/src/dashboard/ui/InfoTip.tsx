/**
 * A small ⓘ button that shows a short help text on hover or keyboard focus (and on tap, since a tap
 * focuses the button). For helper text only (what a card shows, how to use it): the honesty notes
 * (about these predictions, "cannot rule out", unusual behaviour, reliability, drift, simulation
 * only) stay visible in the page and never go in here.
 */
import { Info } from "lucide-react";
import { useId, type ReactNode } from "react";

export function InfoTip({ children, label = "About this card", testId }: { children: ReactNode; label?: string; testId?: string }) {
  const id = useId();
  return (
    <span className="infotip">
      <button type="button" className="infotip-button" aria-label={label} aria-describedby={id} data-testid={testId}>
        <Info size={14} aria-hidden="true" />
      </button>
      <span role="tooltip" id={id} className="infotip-text">
        {children}
      </span>
    </span>
  );
}
