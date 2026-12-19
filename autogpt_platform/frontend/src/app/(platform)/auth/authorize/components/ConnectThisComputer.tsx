import { AutoGPTLogo } from "@/components/atoms/AutoGPTLogo/AutoGPTLogo";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import {
  CommandLineIcon,
  ComputerIcon,
  Folder01Icon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";
import { ComputerName } from "./ComputerName";

// Said in full before the person connects, the screen first, since it is
// the most that can be asked of a computer.
const WHAT_OTTO_CAN_DO = [
  {
    icon: ComputerIcon,
    text: "See your screen and control the mouse and keyboard",
  },
  {
    icon: Folder01Icon,
    text: "Read and change files in the folders you choose",
  },
  { icon: CommandLineIcon, text: "Run commands" },
];

interface Props {
  account: string | null;
  computerName: string | null;
  isWorking: boolean;
  error: string | null;
  onConnect: () => void;
  onCancel: () => void;
}

// The consent page for AutoGPT's own app on a person's computer: it asks
// about the computer, where a third party's app is named and listed.
export function ConnectThisComputer({
  account,
  computerName,
  isWorking,
  error,
  onConnect,
  onCancel,
}: Props) {
  const [isConnecting, setIsConnecting] = useState(false);

  function handleConnect() {
    setIsConnecting(true);
    onConnect();
  }

  function handleCancel() {
    setIsConnecting(false);
    onCancel();
  }

  return (
    <AuthCard title="Connect This Computer">
      <div className="flex w-full flex-col gap-6">
        <div className="flex flex-col items-center gap-3 text-center">
          <AutoGPTLogo aria-label="AutoGPT" className="h-12 w-auto" />
          <Text variant="h4" as="h3">
            AutoGPT wants to use this computer
          </Text>
          {computerName && <ComputerName name={computerName} />}
          <Text variant="body" tone="secondary">
            The AutoGPT app on this computer is asking to connect it to your
            account{account ? `, ${account}` : ""}.
          </Text>
        </div>

        <div>
          <Text variant="body" weight="medium" className="mb-3">
            While Otto is working for you, AutoGPT can:
          </Text>
          <ul className="flex flex-col gap-3">
            {WHAT_OTTO_CAN_DO.map(({ icon, text }) => (
              <li key={text} className="flex items-start gap-3">
                <Icon
                  icon={icon}
                  tone="subtle"
                  className="mt-0.5 shrink-0"
                  aria-hidden="true"
                />
                <Text variant="body">{text}</Text>
              </li>
            ))}
          </ul>
          <Text variant="small" tone="secondary" className="mt-3">
            You can turn computer use and commands off from AutoGPT&apos;s icon
            on this computer.
          </Text>
        </div>

        {error && (
          <ErrorCard
            context="authorization"
            responseError={{ message: error }}
          />
        )}

        <div className="flex flex-col gap-3">
          <Button
            variant="primary"
            onClick={handleConnect}
            disabled={isWorking}
            textSize="body-md"
            className="w-full"
          >
            {isWorking && isConnecting
              ? "Connecting…"
              : "Connect this computer"}
          </Button>
          <Button
            variant="secondary"
            onClick={handleCancel}
            disabled={isWorking}
            textSize="body-md"
            className="w-full"
          >
            Cancel
          </Button>
        </div>

        <Text variant="small" tone="secondary" className="text-center">
          Only continue if you just chose Sign in from AutoGPT on this computer.
          To disconnect it later, sign out there.
        </Text>
      </div>
    </AuthCard>
  );
}
