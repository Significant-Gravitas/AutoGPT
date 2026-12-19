import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";
import { InstallCommand } from "../InstallCommand/InstallCommand";

interface Props {
  command: string;
}

export function MacSetup({ command }: Props) {
  return (
    <>
      <Text variant="body-sm" tone="body">
        The Mac app is coming. Until then, AutoGPT can be installed on a Mac
        from a terminal.
      </Text>
      <Collapsible
        trigger={
          <Text as="span" variant="body-sm" weight="medium" tone="emphasis">
            Install from a terminal
          </Text>
        }
        className="mt-3"
      >
        <InstallCommand command={command} />
      </Collapsible>
    </>
  );
}
