/**
 * Motion settings (DESIGN.md): one ease-out curve, 150–350 ms. MotionConfig reducedMotion="user"
 * (Dashboard.tsx) turns transform animations off when prefers-reduced-motion is set. Nothing here
 * delays data: pages and cards only animate in (no exit animation holds a new page back).
 */
import { stagger, type Transition, type Variants } from "motion/react";

export const EASE_OUT: [number, number, number, number] = [0.22, 1, 0.36, 1];

/** The sliding highlight of the active pill / toggle (shared layoutId). */
export const SLIDE: Transition = { type: "spring", stiffness: 520, damping: 42, mass: 0.9 };

/** A page's cards come in one after another (the route itself cross-fades in App.tsx). */
export const PAGE: Variants = {
  initial: {},
  enter: { transition: { delayChildren: stagger(0.045) } },
};

/** A card inside a page: short staggered fade-up. */
export const CARD: Variants = {
  initial: { opacity: 0, y: 12 },
  enter: { opacity: 1, y: 0, transition: { duration: 0.3, ease: EASE_OUT } },
};

/** An item arriving in a list (new alerts slide in). */
export const ITEM_IN = {
  initial: { opacity: 0, x: -12 },
  animate: { opacity: 1, x: 0, transition: { duration: 0.25, ease: EASE_OUT } },
  exit: { opacity: 0, transition: { duration: 0.15 } },
} as const;
