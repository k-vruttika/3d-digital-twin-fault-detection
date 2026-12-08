/**
 * A frosted-glass card: a title, an optional ⓘ help text (`info`), an optional short visible line
 * under the title (`subtitle`: keep it for what must stay visible, such as "simulation only" or the
 * reliability), small tools next to the title, and an optional round action in the corner.
 */
import { motion } from "motion/react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";

import { InfoTip } from "./InfoTip.tsx";
import { CARD } from "./motion.ts";

interface Props {
  title?: ReactNode;
  /** Short visible line under the title; helper text belongs in `info`. */
  subtitle?: ReactNode;
  /** Helper text behind an ⓘ next to the title (hover or focus). */
  info?: ReactNode;
  /** Small controls on the right of the header (chip buttons). */
  tools?: ReactNode;
  /** Round icon action in the top-right corner: a link to a page. */
  action?: { to: string; label: string; icon: ReactNode };
  className?: string;
  children?: ReactNode;
  testId?: string;
  /** aria-label of the region (defaults to the title when it is text). */
  label?: string;
}

export function GlassCard({ title, subtitle, info, tools, action, className, children, testId, label }: Props) {
  return (
    <motion.section
      variants={CARD}
      className={className === undefined ? "card" : `card ${className}`}
      data-testid={testId}
      aria-label={label ?? (typeof title === "string" ? title : undefined)}
    >
      {(title !== undefined || action !== undefined || tools !== undefined) && (
        <header className="card-head">
          <div>
            {title !== undefined && (
              <div className="card-title">
                <h3>{title}</h3>
                {info !== undefined && <InfoTip>{info}</InfoTip>}
              </div>
            )}
            {subtitle !== undefined && <p className="mono card-sub">{subtitle}</p>}
          </div>
          {(tools !== undefined || action !== undefined) && (
            <div className="card-head-end">
              {tools}
              {action !== undefined && (
                <Link className="icon-button" to={action.to} aria-label={action.label} title={action.label}>
                  {action.icon}
                </Link>
              )}
            </div>
          )}
        </header>
      )}
      {children}
    </motion.section>
  );
}
