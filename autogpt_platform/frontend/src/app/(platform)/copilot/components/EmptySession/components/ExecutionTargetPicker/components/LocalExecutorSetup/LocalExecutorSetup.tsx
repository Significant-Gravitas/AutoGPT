"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { ComputerIcon, RefreshIcon } from "@hugeicons/core-free-icons";
import { ComputerSetup } from "./components/ComputerSetup/ComputerSetup";
import { COMPUTER_SYSTEMS, type ComputerSystem } from "./helpers";
import { useLocalExecutorSetup } from "./useLocalExecutorSetup";

const OTHER_WAYS_URL =
  "https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#install-alpha";

const SYSTEM_NAMES: Record<ComputerSystem, string> = {
  windows: "Windows",
  macos: "macOS",
  linux: "Linux",
};

interface Props {
  isRefreshing: boolean;
  onRefresh: () => void;
}

export function LocalExecutorSetup({ isRefreshing, onRefresh }: Props) {
  const { deployment, system, chooseSystem, windowsAppDownload } =
    useLocalExecutorSetup();

  return (
    <section
      aria-labelledby="local-executor-setup-title"
      className="rounded-2xl border border-border-base bg-surface-muted p-4"
    >
      <div className="flex items-start gap-3">
        <div className="flex size-10 shrink-0 items-center justify-center rounded-full bg-accent-surface text-accent-strong">
          <Icon icon={ComputerIcon} size={20} aria-hidden="true" />
        </div>
        <div className="min-w-0 flex-1">
          <Text
            id="local-executor-setup-title"
            variant="body"
            weight="medium"
            as="h3"
            tone="primary"
          >
            Connect a Computer
          </Text>
          <Text variant="small" tone="secondary" className="mt-1">
            Install AutoGPT on the Mac, Windows PC, or Linux computer you want
            it to use. It connects securely to AutoGPT, so you can choose its
            folders here even when this chat is open on another device.
          </Text>
        </div>
      </div>

      <TabsLine
        variant="pill"
        value={system}
        onValueChange={chooseSystem}
        className="mt-4"
      >
        <TabsLineList aria-label="Kind of computer" className="w-full max-w-80">
          {COMPUTER_SYSTEMS.map((tab) => (
            <TabsLineTrigger key={tab} value={tab}>
              {SYSTEM_NAMES[tab]}
            </TabsLineTrigger>
          ))}
        </TabsLineList>
        {COMPUTER_SYSTEMS.map((tab) => (
          <TabsLineContent key={tab} value={tab} className="mt-4">
            <ComputerSetup
              system={tab}
              deployment={deployment}
              windowsAppDownload={windowsAppDownload}
            />
          </TabsLineContent>
        ))}
      </TabsLine>

      {/* The other ways refuse plain HTTP to another computer too. */}
      {deployment?.installCommands && (
        <Link
          href={OTHER_WAYS_URL}
          isExternal
          variant="secondary"
          tone="accent"
          className="mt-4 inline-block"
        >
          Other ways to install
        </Link>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border-base pt-4">
        <div className="flex items-center gap-2 text-caption text-foreground-secondary">
          <LoadingSpinner
            size="small"
            className="shrink-0"
            aria-hidden="true"
          />
          Waiting for a signed-in computer…
        </div>
        <Button
          type="button"
          variant="secondary"
          size="small"
          loading={isRefreshing}
          leftIcon={<Icon icon={RefreshIcon} size={16} aria-hidden="true" />}
          onClick={onRefresh}
        >
          Check Again
        </Button>
      </div>
    </section>
  );
}
