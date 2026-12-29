"use client";
import { motion, useReducedMotion } from "framer-motion";

import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";

import { TIMEZONES, findTimezoneLabel } from "../../helpers";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { duration, ease } from "@/components/styles/motion";

interface Props {
  value: string;
  onChange: (timezone: string) => void;
  index?: number;
}

export function TimezoneCard({ value, onChange, index = 0 }: Props) {
  const reduceMotion = useReducedMotion();

  const options = TIMEZONES.some((t) => t.value === value)
    ? TIMEZONES
    : [{ value, label: findTimezoneLabel(value) }, ...TIMEZONES];

  return (
    <motion.section
      initial={reduceMotion ? false : { opacity: 0, y: 12 }}
      animate={reduceMotion ? undefined : { opacity: 1, y: 0 }}
      transition={
        reduceMotion
          ? undefined
          : {
              duration: duration.slow,
              ease: ease.emphasized,
              delay: 0.04 + index * 0.05,
            }
      }
      className="flex w-full flex-col"
    >
      <div className="flex h-fit flex-col justify-center gap-3 rounded-large border border-border-base bg-surface px-4 py-3 shadow-message-table">
        <div className="flex items-center justify-between gap-4">
          <div className="flex shrink-0 items-center gap-2">
            <Text variant="body" weight="medium" as="span">
              Time zone
            </Text>
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  type="button"
                  aria-label="Time zone info"
                  className="flex items-center text-foreground-subtle transition-colors hover:text-foreground-secondary focus-visible:text-foreground-secondary focus-visible:outline-none"
                >
                  <Icon icon={InformationCircleIcon} size={16} />
                </button>
              </TooltipTrigger>
              <TooltipContent>
                Used for run schedules, summaries, and timestamps.
              </TooltipContent>
            </Tooltip>
          </div>

          <Select
            id="timezone"
            label="Timezone"
            hideLabel
            value={value}
            onValueChange={onChange}
            options={options}
            placeholder="Select your timezone"
            size="small"
            wrapperClassName="!mb-0 w-fit min-w-0"
          />
        </div>
      </div>
    </motion.section>
  );
}
