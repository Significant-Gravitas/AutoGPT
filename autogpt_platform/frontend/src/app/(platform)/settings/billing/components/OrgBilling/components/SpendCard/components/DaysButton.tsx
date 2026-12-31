import { ArrowDown01Icon, Calendar03Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";

import { useIsMobile } from "@/hooks/use-mobile";

import type { DaysChoice } from "../../../../../spend-days";
import type { useSpendDays } from "../../../../../useSpendDays";
import { ChooseDaysDialog } from "./ChooseDaysDialog";

interface Props {
  orgName: string;
  spendDays: ReturnType<typeof useSpendDays>;
}

export function DaysButton({ orgName, spendDays }: Props) {
  const { choice, days, now, madeAt, setChoice, chooseDays } = spendDays;
  const [isChoosing, setIsChoosing] = useState(false);
  const isMobile = useIsMobile();
  const last = days.to ?? now;
  const first = days.from ?? (madeAt && madeAt < last ? madeAt : last);

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={Calendar03Icon}
            rightIcon={<Icon icon={ArrowDown01Icon} size={16} />}
          >
            {days.label}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align={isMobile ? "start" : "end"}
          className="w-60"
        >
          <DropdownMenuRadioGroup
            value={choice}
            onValueChange={(value) => setChoice(value as DaysChoice)}
          >
            <DropdownMenuRadioItem value="this-month">
              This month
            </DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="last-month">
              Last month
            </DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="last-30-days">
              Last 30 days
            </DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="since-start">
              Since {orgName} started
            </DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>
          <DropdownMenuSeparator />
          <DropdownMenuItem onSelect={() => setIsChoosing(true)}>
            <Icon icon={Calendar03Icon} size={16} className="mr-2" />
            Choose dates
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <ChooseDaysDialog
        isOpen={isChoosing}
        start={{ from: first, to: last }}
        onChoose={chooseDays}
        onClose={() => setIsChoosing(false)}
      />
    </>
  );
}
