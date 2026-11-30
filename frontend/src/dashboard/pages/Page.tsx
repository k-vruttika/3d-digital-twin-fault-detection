/**
 * A page inside the glass frame: fades in and slides up a little when the route changes, then its
 * cards follow with a short stagger. Pages are keyed by route, so each visit animates in; nothing
 * waits for an exit animation, so data is never held back.
 */
import { motion } from "motion/react";
import type { ReactNode } from "react";

import { PAGE } from "../ui/motion.ts";

export function Page({ children, testId, className }: { children: ReactNode; testId?: string; className?: string }) {
  return (
    <motion.div className={className === undefined ? "page" : `page ${className}`} variants={PAGE} initial="initial" animate="enter" data-testid={testId}>
      {children}
    </motion.div>
  );
}
