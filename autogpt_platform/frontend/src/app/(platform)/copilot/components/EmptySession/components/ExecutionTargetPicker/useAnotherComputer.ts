"use client";

import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { useState } from "react";
import { computerMenu } from "./helpers";

interface Args {
  isSetupOpen: boolean;
  hasCheckedMachines: boolean;
  machines: ExecutorMachine[];
}

const NAMES = new Intl.ListFormat("en", { type: "conjunction" });

// The computers that connected while the setup steps were open, so the steps
// can say so and offer the new one. A failed check in between leaves them be:
// what is pending is compared with the last list that came back.
export function useAnotherComputer({
  isSetupOpen,
  hasCheckedMachines,
  machines,
}: Args) {
  // Null until a list has come back: the first one is what was there already.
  const [knownMachineIDs, setKnownMachineIDs] = useState<string[] | null>(null);
  const [newcomerIDs, setNewcomerIDs] = useState<string[]>([]);
  const currentIDs = machines.map((machine) => machine.machine_id);

  if (hasCheckedMachines && knownMachineIDs === null) {
    setKnownMachineIDs(currentIDs);
  } else if (
    knownMachineIDs !== null &&
    (currentIDs.length !== knownMachineIDs.length ||
      currentIDs.some((id) => !knownMachineIDs.includes(id)))
  ) {
    setKnownMachineIDs(currentIDs);
    const joined = currentIDs.filter((id) => !knownMachineIDs.includes(id));
    setNewcomerIDs((earlier) => [
      ...earlier.filter(
        (id) => currentIDs.includes(id) && !joined.includes(id),
      ),
      ...(isSetupOpen ? joined : []),
    ]);
  }
  if (!isSetupOpen && newcomerIDs.length > 0) {
    setNewcomerIDs([]);
  }

  const newcomers = computerMenu(machines).options.filter((option) =>
    newcomerIDs.includes(option.value),
  );

  return {
    newcomers,
    connectedNotice: connectedNotice(newcomers.map((option) => option.label)),
  };
}

function connectedNotice(labels: string[]) {
  if (labels.length === 0) return "";
  if (labels.length === 1) return `${labels[0]} connected.`;
  return `${NAMES.format(labels)} connected. Choose one under Run on.`;
}
