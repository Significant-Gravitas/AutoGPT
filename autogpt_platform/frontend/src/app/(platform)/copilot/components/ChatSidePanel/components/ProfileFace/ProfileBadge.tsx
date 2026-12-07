"use client";

import { motion } from "framer-motion";
import type { CSSProperties, ReactNode } from "react";
import { OverflowText } from "@/components/atoms/OverflowText/OverflowText";
import { expertPastel } from "@/components/molecules/ExpertAvatar/colors";
import { STRAP_LENGTH, STRAP_SPREAD, useProfileBadge } from "./useProfileBadge";

interface Props {
  name: string;
  title: string;
  avatar: ReactNode;
  /** The expert's colour; washes the top of the card. */
  accentHex: string;
}

/** The chat's expert as an ID badge on a lanyard: grab the card and it
 *  swings from its strap. */
export function ProfileBadge({ name, title, avatar, accentHex }: Props) {
  const { x, y, clipY, rotate, canDrag, release } = useProfileBadge();

  return (
    <div className="relative flex h-[23.5rem] touch-none justify-center select-none">
      {/* Zero-width at the panel's centre, so the strap is drawn in
          coordinates measured from the pin. */}
      <svg
        aria-hidden
        className="pointer-events-none absolute top-0 left-1/2 h-px w-px overflow-visible text-surface-inverse"
      >
        <motion.line
          x1={-STRAP_SPREAD}
          y1={0}
          x2={x}
          y2={clipY}
          stroke="currentColor"
          strokeWidth={5}
          strokeLinecap="round"
        />
        <motion.line
          x1={STRAP_SPREAD}
          y1={0}
          x2={x}
          y2={clipY}
          stroke="currentColor"
          strokeWidth={5}
          strokeLinecap="round"
        />
      </svg>

      <motion.div
        drag={canDrag}
        dragSnapToOrigin
        dragElastic={0.35}
        dragTransition={release}
        style={
          {
            x,
            y,
            rotate,
            "--strap-length": `${STRAP_LENGTH}px`,
            "--badge-wash": expertPastel(accentHex),
          } as CSSProperties
        }
        className="absolute top-(--strap-length) flex origin-top cursor-grab flex-col items-center active:cursor-grabbing"
      >
        {/* The clip, then the clear sleeve with its slot and punch holes. */}
        <span
          aria-hidden
          className="-mb-2 h-6 w-2 rounded-sm border border-border-strong bg-fill-soft"
        />
        <div className="w-48 rounded-xl border border-border-strong/60 bg-surface/60 p-2 shadow-lg backdrop-blur">
          <div
            aria-hidden
            className="mb-2 flex h-4 items-center justify-between px-3"
          >
            <span className="size-2 rounded-full border border-border-strong" />
            <span className="h-1.5 w-8 rounded-pill border border-border-strong" />
            <span className="size-2 rounded-full border border-border-strong" />
          </div>
          <div className="overflow-hidden rounded-lg border border-border-base bg-surface">
            <div className="flex h-20 items-end justify-center bg-(--badge-wash)">
              <div className="translate-y-1/2 overflow-hidden rounded-full bg-surface ring-4 ring-surface">
                {avatar}
              </div>
            </div>
            <div className="flex flex-col items-center px-3 pt-14 pb-3 text-center">
              <h2 className="w-full min-w-0">
                <OverflowText
                  value={name}
                  variant="large"
                  weight="semibold"
                  tone="primary"
                  overflow="fade"
                />
              </h2>
              <div className="w-full min-w-0">
                <OverflowText
                  value={title}
                  variant="small"
                  tone="muted"
                  overflow="fade"
                />
              </div>
            </div>
          </div>
        </div>
      </motion.div>
    </div>
  );
}
