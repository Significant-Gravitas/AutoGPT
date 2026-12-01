"use client";

import { Select } from "@/components/atoms/Select/Select";
import { useState } from "react";
import {
  type EndingArm,
  endingArmOf,
  ENDING_NAMES,
  readEndingPick,
  saveEndingPick,
  TEXT_ARMS,
} from "../helpers";

const DEFAULT = "default";

interface Props {
  onPick?: (arm: EndingArm | null) => void;
}

// Testers pick how the typed interview ends; remembered per browser.
export function EndingPicker({ onPick }: Props) {
  const [pick, setPick] = useState(() => readEndingPick());

  function handleChange(value: string) {
    const arm = endingArmOf(value);
    setPick(arm);
    saveEndingPick(arm);
    onPick?.(arm);
  }

  return (
    <div className="w-full max-w-56">
      <Select
        id="onboarding-ending-pick-text"
        label="Ending (testers)"
        size="small"
        labelVariant="small"
        value={pick ?? DEFAULT}
        onValueChange={handleChange}
        options={[
          { value: DEFAULT, label: "By screen size" },
          ...TEXT_ARMS.map((arm) => ({
            value: arm,
            label: ENDING_NAMES[arm],
          })),
        ]}
      />
    </div>
  );
}
