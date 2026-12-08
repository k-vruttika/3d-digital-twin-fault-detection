/** Light / Dark segmented toggle with a sliding highlight (the choice is kept in localStorage). */
import { Moon, Sun } from "lucide-react";
import { LayoutGroup, motion } from "motion/react";

import { setTheme, useTheme, type Theme } from "../theme.ts";
import { SLIDE } from "../ui/motion.ts";

const OPTIONS: { value: Theme; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
];

export function ThemeToggle() {
  const theme = useTheme();
  return (
    <LayoutGroup id="theme-toggle">
      <div className="toggle" role="radiogroup" aria-label="Theme" data-testid="theme-toggle">
        {OPTIONS.map(({ value, label, icon: Icon }) => {
          const on = theme === value;
          return (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={on}
              className={on ? "toggle-option on" : "toggle-option"}
              onClick={() => {
                setTheme(value);
              }}
              data-testid={`theme-${value}`}
            >
              {on && <motion.span layoutId="theme-active" className="toggle-highlight" transition={SLIDE} />}
              <Icon size={14} aria-hidden="true" />
              <span className="toggle-text">{label}</span>
            </button>
          );
        })}
      </div>
    </LayoutGroup>
  );
}
