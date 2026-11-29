/**
 * The second row of pills on a page. Each pill is a link (sub-pages are real URLs) or a button
 * (e.g. the focus machine on Overview); the active highlight slides like the top pills.
 */
import { ListFilter } from "lucide-react";
import { LayoutGroup, motion } from "motion/react";
import { Link } from "react-router-dom";

import { SLIDE } from "../ui/motion.ts";

export interface SubPill {
  key: string;
  label: string;
  active: boolean;
  /** A route (link), an action (button), or both (a link that also acts). */
  to?: string;
  onSelect?: () => void;
  /** Greyed (e.g. a machine without live data); still selectable. */
  dim?: boolean;
  testId?: string;
}

export function SubPills({ id, label, items }: { id: string; label: string; items: SubPill[] }) {
  return (
    <LayoutGroup id={`sub-${id}`}>
      <div className="subpills" role="navigation" aria-label={label} data-testid={`subpills-${id}`}>
        <span className="sp sp-round" aria-hidden="true">
          <ListFilter size={16} />
        </span>
        {items.map((p) => {
          const cls = `sp${p.active ? " active" : ""}${p.dim === true ? " dim" : ""}`;
          const inner = (
            <>
              {p.active && <motion.span layoutId={`sub-${id}-active`} className="sp-highlight" transition={SLIDE} />}
              <span className="sp-label">{p.label}</span>
            </>
          );
          return p.to !== undefined ? (
            <Link key={p.key} to={p.to} className={cls} aria-current={p.active ? "page" : undefined} onClick={p.onSelect} data-testid={p.testId}>
              {inner}
            </Link>
          ) : (
            <button key={p.key} type="button" className={cls} aria-pressed={p.active} onClick={p.onSelect} data-testid={p.testId}>
              {inner}
            </button>
          );
        })}
      </div>
    </LayoutGroup>
  );
}
