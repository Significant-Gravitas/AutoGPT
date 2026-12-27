import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import {
  AppleIcon,
  ComputerIcon,
  ComputerTerminal01Icon,
  WindowsNewIcon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

const SHORT_ID_LENGTH = 8;

const PLATFORMS: Record<
  string,
  { label: string; icon: IconSvgElement } | undefined
> = {
  darwin: { label: "macOS", icon: AppleIcon },
  linux: { label: "Linux", icon: ComputerTerminal01Icon },
  windows: { label: "Windows", icon: WindowsNewIcon },
  wsl2: { label: "Windows (WSL2)", icon: WindowsNewIcon },
};

// Computers that would show the same name also show the start of their ID,
// which the computer prints when it starts.
export function computerMenu(machines: ExecutorMachine[]) {
  const names = machines.map(computerName);
  const options = machines.map((machine, index) => {
    const platform = platformOf(machine);
    const shown = names[index];
    const sharing = machines.filter((_, other) => names[other] === shown);
    const idSuffix =
      sharing.length === 1
        ? ""
        : ` · ID ${machine.machine_id.slice(0, tellingIDLength(sharing.map((item) => item.machine_id)))}`;
    const ownName = displayName(machine);
    const name = `${ownName}${idSuffix}`;
    return {
      value: machine.machine_id,
      machine,
      name,
      // The two parts of `name`: where it is cut short for room, the part
      // that tells two computers apart is the one to keep whole.
      ownName,
      idNote: idSuffix.trim(),
      platform: platform.label,
      icon: platform.icon,
      label: `${shown}${idSuffix}`,
    };
  });
  return { options, hasSharedNames: new Set(names).size !== names.length };
}

export function platformOf(machine: Pick<ExecutorMachine, "platform">) {
  const known = PLATFORMS[machine.platform.toLowerCase()];
  return known ?? { label: machine.platform, icon: ComputerIcon };
}

// The last part of a path, which is what the row has room for. A root ("/",
// "C:\") has no last part, so it shows whole.
export function folderName(path: string) {
  const parts = path.split(/[\\/]+/).filter(Boolean);
  const last = parts.at(-1);
  if (!last || (parts.length === 1 && /^[A-Za-z]:$/.test(last))) return path;
  return last;
}

// As the page shows it: a run of spaces looks like one, and a letter is the
// same letter however it is encoded, so names that differ only in those look
// the same.
function displayName(machine: ExecutorMachine) {
  return machine.display_name.normalize("NFC").trim().replace(/\s+/g, " ");
}

function computerName(machine: ExecutorMachine) {
  return `${displayName(machine)} · ${platformOf(machine).label}`;
}

// How much of their IDs tells these computers apart: eight characters when
// that is enough, more when the IDs start alike.
function tellingIDLength(machineIDs: string[]) {
  const longest = Math.max(...machineIDs.map((id) => id.length));
  for (let length = SHORT_ID_LENGTH; length < longest; length += 1) {
    const starts = new Set(machineIDs.map((id) => id.slice(0, length)));
    if (starts.size === machineIDs.length) return length;
  }
  return longest;
}
