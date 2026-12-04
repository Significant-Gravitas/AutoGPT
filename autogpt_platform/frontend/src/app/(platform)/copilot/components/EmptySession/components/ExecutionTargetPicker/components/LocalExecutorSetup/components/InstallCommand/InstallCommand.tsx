import { Text } from "@/components/atoms/Text/Text";
import { CommandBlock } from "../CommandBlock/CommandBlock";

interface Props {
  command: string;
}

export function InstallCommand({ command }: Props) {
  return (
    <>
      <Text variant="body-sm" weight="medium" tone="emphasis">
        Paste this into a terminal:
      </Text>
      <CommandBlock command={command} className="mt-2" />
      <Text variant="body-sm" tone="body" className="mt-3">
        It installs AutoGPT, opens your browser to sign in, and sets it to start
        when you log in.
      </Text>
    </>
  );
}
