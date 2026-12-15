"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Link } from "@/components/atoms/Link/Link";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { RefreshIcon, ComputerIcon } from "@hugeicons/core-free-icons";
import { useLocalExecutorSetup } from "./useLocalExecutorSetup";

const MANUAL_INSTALL_URL =
  "https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#with-pipx";
const HTTPS_NEEDED =
  "This AutoGPT deployment is reached over plain HTTP, which the Local PC executor refuses unless AutoGPT runs on that same computer. Serve it over HTTPS to connect a computer.";

interface Props {
  isRefreshing: boolean;
  onRefresh: () => void;
}

export function LocalExecutorSetup({ isRefreshing, onRefresh }: Props) {
  const { deployment } = useLocalExecutorSetup();
  const installCommands = deployment?.installCommands;
  const setupSteps = [
    {
      title: "Install the Local PC executor",
      note: installCommands === null ? HTTPS_NEEDED : null,
      commands:
        installCommands === null
          ? []
          : [
              { system: "macOS or Linux", command: installCommands?.unix },
              {
                system: "Windows (PowerShell)",
                command: installCommands?.powerShell,
              },
            ],
    },
    {
      title: "Sign in to this AutoGPT deployment",
      note: null,
      commands: [{ system: null, command: deployment?.authCommand }],
    },
  ];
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
            Run these commands on the Mac, Windows PC, or Linux computer you
            want AutoGPT to use. It connects securely to AutoGPT, so you can
            choose its folders here even when this chat is open on another
            device.
          </Text>
        </div>
      </div>

      <ol className="mt-4 flex flex-col gap-3">
        {setupSteps.map((step, index) => (
          <li key={step.title} className="flex items-start gap-3">
            <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-surface text-caption font-semibold text-foreground-body ring-1 ring-border-base">
              {index + 1}
            </span>
            <div className="min-w-0 flex-1">
              <Text variant="small" weight="medium" tone="emphasis">
                {step.title}
              </Text>
              {step.note && (
                <Text variant="small" tone="secondary" className="mt-1">
                  {step.note}
                </Text>
              )}
              {step.commands.map(({ system, command }) => (
                <div key={system ?? step.title}>
                  {system && (
                    <Text variant="small" tone="secondary" className="mt-2">
                      {system}
                    </Text>
                  )}
                  <pre className="mt-1 max-w-full overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-left font-mono text-caption text-foreground-inverse">
                    <code translate="no">
                      {command ?? "Loading deployment settings…"}
                    </code>
                  </pre>
                </div>
              ))}
            </div>
          </li>
        ))}
      </ol>

      {installCommands !== null && (
        <Link
          href={MANUAL_INSTALL_URL}
          isExternal
          variant="secondary"
          tone="accent"
          className="mt-3 inline-block"
        >
          Install with pipx instead
        </Link>
      )}

      <div className="mt-4 border-t border-border-base pt-4">
        <Text variant="small" weight="medium" tone="emphasis">
          Keep the computer connected
        </Text>
        <Text variant="small" tone="secondary" className="mt-1">
          Run this in your terminal (PowerShell on Windows):
        </Text>
        <pre className="mt-2 max-w-full overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-left font-mono text-caption text-foreground-inverse">
          <code translate="no">
            {deployment?.startCommand ?? "Loading deployment settings…"}
          </code>
        </pre>
        <Text variant="small" tone="secondary" className="mt-2">
          Leave it running while you use Local PC. Shell commands and computer
          control remain off unless you explicitly enable them on that computer.
          Both addresses must be reachable from the computer you connect;
          localhost works only when AutoGPT runs on that same computer. Use
          HTTPS for a deployment on another computer.
        </Text>
        <details className="mt-3 text-body text-foreground-body">
          <summary className="cursor-pointer font-medium">
            Start automatically at sign-in
          </summary>
          <Text variant="small" tone="secondary" className="mt-2">
            Save the settings below in your executor&apos;s config.toml, then
            install the per-user service. Keep the file at this location:
          </Text>
          <ul className="my-2 list-inside list-disc text-caption break-all">
            <li>
              macOS: ~/Library/Application
              Support/autogpt-local-executor/config.toml
            </li>
            <li>
              Linux: ~/.config/autogpt-local-executor/config.toml (replace
              ~/.config with $XDG_CONFIG_HOME if set)
            </li>
            <li>Windows: %APPDATA%\autogpt-local-executor\config.toml</li>
          </ul>
          <pre className="max-w-full overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-caption text-foreground-inverse">
            <code translate="no">
              {deployment?.config ?? "Loading deployment settings…"}
            </code>
          </pre>
          <pre className="mt-2 max-w-full overflow-x-auto rounded-lg bg-surface-inverse-hover px-3 py-2 text-caption text-foreground-inverse">
            <code translate="no">autogpt-shim install</code>
          </pre>
          <Text variant="small" tone="secondary" className="mt-2">
            Run the OS-specific enable command it prints.
          </Text>
        </details>
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border-base pt-4">
        <div className="flex items-center gap-2 text-caption text-foreground-secondary">
          <LoadingSpinner
            size="small"
            className="shrink-0"
            aria-hidden="true"
          />
          Waiting for a signed-in executor…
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
