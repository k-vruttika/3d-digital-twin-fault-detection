/** A frosted-glass card: title, mono subtitle, an optional round action in the corner. */
import { motion } from "motion/react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";

import { CARD } from "./motion.ts";

interface Props {
  title?: ReactNode;
  subtitle?: ReactNode;
  /** Round icon action in the top-right corner: a link to a page. */
  action?: { to: string; label: string; icon: ReactNode };
  className?: string;
  children?: ReactNode;
  testId?: string;
  /** aria-label of the region (defaults to the title when it is text). */
  label?: string;
}

export function GlassCard({ title, subtitle, action, className, children, testId, label }: Props) {
  return (
    <motion.section
      variants={CARD}
      className={className === undefined ? "card" : `card ${className}`}
      data-testid={testId}
      aria-label={label ?? (typeof title === "string" ? title : undefined)}
    >
      {(title !== undefined || action !== undefined) && (
        <header className="card-head">
          <div>
            {title !== undefined && <h3>{title}</h3>}
            {subtitle !== undefined && <p className="mono card-sub">{subtitle}</p>}
          </div>
          {action !== undefined && (
            <Link className="icon-button" to={action.to} aria-label={action.label} title={action.label}>
              {action.icon}
            </Link>
          )}
        </header>
      )}
      {children}
    </motion.section>
  );
}
