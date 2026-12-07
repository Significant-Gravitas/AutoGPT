"use client";

import { domAnimation, LazyMotion, m } from "framer-motion";
import type { CSSProperties, ReactNode } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { ComputerArt } from "./ComputerArt";
import type { ComputerMood } from "./useComputerFace";

interface Props {
  mood: ComputerMood;
  badge: ReactNode;
  /** The owner's colour, which its z's take. */
  accentHex: string;
}

// Three z's rising off the computer's top-left corner, each a size up and a
// beat later.
const SNORES = [
  { className: "top-1 left-1", variant: "small", delay: 0 },
  { className: "-top-3 left-5", variant: "large", delay: 0.6 },
  { className: "-top-8 left-9", variant: "lead", delay: 1.2 },
] as const;

/** The computer on the card: dozing under a drift of glowing z's while
 *  asleep. */
export function ComputerThumb({ mood, badge, accentHex }: Props) {
  return (
    <span
      aria-hidden
      className="flex aspect-video w-full items-center justify-center"
    >
      <span
        style={
          {
            "--z-accent": `color-mix(in srgb, ${accentHex} 70%, rgb(var(--color-foreground-strong)))`,
          } as CSSProperties
        }
        className="relative"
      >
        <ComputerArt mood={mood} badge={badge} />
        {mood === "asleep" && (
          <LazyMotion features={domAnimation} strict>
            {SNORES.map((snore) => (
              <m.span
                key={snore.className}
                className={cn("absolute text-(--z-accent)", snore.className)}
                animate={{
                  opacity: [0, 1, 1, 0],
                  y: [6, 0, -4, -10],
                  scale: [0.8, 1, 1.05, 1.1],
                }}
                transition={{
                  duration: 2.4,
                  delay: snore.delay,
                  repeat: Infinity,
                  ease: "linear",
                }}
              >
                <Text
                  as="span"
                  variant={snore.variant}
                  weight="bold"
                  tone="inherit"
                  className="animate-pulse drop-shadow-sm"
                >
                  z
                </Text>
              </m.span>
            ))}
          </LazyMotion>
        )}
      </span>
    </span>
  );
}
