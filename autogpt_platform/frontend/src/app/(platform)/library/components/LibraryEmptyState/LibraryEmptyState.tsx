"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { motion, useReducedMotion } from "framer-motion";
import { PlusSignIcon, Store01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { duration, ease } from "@/components/styles/motion";

export function LibraryEmptyState() {
  const shouldReduceMotion = useReducedMotion();
  const { offReason } = useOrgWork();

  function fadeUp(delay: number) {
    if (shouldReduceMotion) {
      return {
        initial: { opacity: 0 },
        animate: { opacity: 1 },
        transition: { duration: duration.base, delay: 0 },
      };
    }
    return {
      initial: { opacity: 0, y: 8 },
      animate: { opacity: 1, y: 0 },
      transition: { duration: duration.slow, ease: ease.glide, delay },
    };
  }

  return (
    <div
      data-slot="library-empty-state"
      className="flex flex-col items-center justify-center gap-5 py-4 text-center md:gap-8 md:px-6 md:py-16"
    >
      <motion.div {...fadeUp(0)}>
        <StackedCardsIllustration />
      </motion.div>

      <div className="flex max-w-md flex-col items-center gap-2">
        <motion.div {...fadeUp(0.28)}>
          <Text variant="h3" tone="primary">
            Your library is empty
          </Text>
        </motion.div>
        <motion.div {...fadeUp(0.36)}>
          <Text variant="body" tone="muted">
            Build your own workflow from scratch, or grab one from the
            marketplace to get started.
          </Text>
        </motion.div>
      </div>

      <div className="flex flex-col items-center gap-3 sm:flex-row">
        <motion.div {...fadeUp(0.44)}>
          {offReason ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                size="large"
                disabled
                leftIcon={<Icon icon={PlusSignIcon} className="h-4 w-4" />}
              >
                Build a workflow
              </Button>
            </ReadOnlyReasonTooltip>
          ) : (
            <Button
              as="NextLink"
              href="/build"
              variant="primary"
              size="large"
              leftIcon={<Icon icon={PlusSignIcon} className="h-4 w-4" />}
            >
              Build a workflow
            </Button>
          )}
        </motion.div>
        <motion.div {...fadeUp(0.5)}>
          <Button
            as="NextLink"
            href="/marketplace"
            variant="secondary"
            size="large"
            leftIcon={<Icon icon={Store01Icon} className="h-4 w-4" />}
          >
            Browse marketplace
          </Button>
        </motion.div>
      </div>
    </div>
  );
}

const CARDS = [
  { x: 80, y: 8, width: 320, opacity: 0.55 },
  { x: 48, y: 48, width: 384, opacity: 0.8 },
  { x: 8, y: 92, width: 464, opacity: 1 },
];

function StackedCardsIllustration() {
  const shouldReduceMotion = useReducedMotion();

  return (
    <svg
      width="480"
      height="170"
      viewBox="0 0 480 170"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="h-auto max-w-full select-none max-md:w-60"
    >
      {CARDS.map((card, i) => (
        <motion.g
          key={i}
          initial={
            shouldReduceMotion
              ? { opacity: 0 }
              : { opacity: 0, y: 12, scale: 0.97 }
          }
          animate={
            shouldReduceMotion
              ? { opacity: card.opacity }
              : { opacity: card.opacity, y: 0, scale: 1 }
          }
          transition={{
            duration: shouldReduceMotion ? duration.base : duration.slower,
            ease: ease.glide,
            delay: shouldReduceMotion ? 0 : i * 0.08,
          }}
          // oxlint-disable-next-line design-system/no-inline-styles -- framer-motion reads an SVG transform origin from style
          style={{ transformOrigin: "240px 96px", transformBox: "fill-box" }}
        >
          <Card x={card.x} y={card.y} width={card.width} />
        </motion.g>
      ))}
    </svg>
  );
}

type CardProps = {
  x: number;
  y: number;
  width: number;
};

function Card({ x, y, width }: CardProps) {
  const height = 56;
  const radius = 14;
  const padding = 16;
  const dotRadius = 8;

  return (
    <g>
      <rect
        x={x}
        y={y}
        width={width}
        height={height}
        rx={radius}
        ry={radius}
        className="fill-surface stroke-border-base"
        strokeWidth={1}
      />
      <circle
        cx={x + padding + dotRadius}
        cy={y + height / 2}
        r={dotRadius}
        className="fill-border-base"
      />
      <rect
        x={x + padding + dotRadius * 2 + 12}
        y={y + height / 2 - 6}
        width={width * 0.35}
        height={12}
        rx={6}
        ry={6}
        className="fill-border-base"
      />
      <rect
        x={x + width - padding - 80}
        y={y + height / 2 - 6}
        width={12}
        height={12}
        rx={3}
        ry={3}
        className="fill-border-base"
      />
      <rect
        x={x + width - padding - 60}
        y={y + height / 2 - 6}
        width={12}
        height={12}
        rx={3}
        ry={3}
        className="fill-border-base"
      />
      <rect
        x={x + width - padding - 40}
        y={y + height / 2 - 6}
        width={32}
        height={12}
        rx={6}
        ry={6}
        className="fill-border-base"
      />
    </g>
  );
}
