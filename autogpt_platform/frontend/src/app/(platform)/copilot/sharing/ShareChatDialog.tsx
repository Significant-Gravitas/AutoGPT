"use client";
import { Button } from "@/components/atoms/Button/Button";
import { Switch } from "@/components/atoms/Switch/Switch";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useShareChatDialog } from "./useShareChatDialog";
import {
  Copy01Icon,
  Share03Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

type Props = {
  sessionId: string;
  organizationId?: string | null;
  teamId?: string | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
};

export function ShareChatDialog({
  sessionId,
  organizationId = null,
  teamId = null,
  open,
  onOpenChange,
}: Props) {
  const state = useShareChatDialog({
    sessionId,
    organizationId,
    teamId,
    open,
  });

  return (
    <Dialog
      title="Share this chat"
      controlled={{ isOpen: open, set: onOpenChange }}
    >
      <Dialog.Content>
        <div className="space-y-4">
          <div className="space-y-2 rounded-md border border-warning-border bg-warning-surface p-3">
            <Text tone="warning" variant="small">
              Anyone with the link will see this conversation. Don&apos;t share
              if it contains secrets you pasted, personal details, or
              credentials you wouldn&apos;t want public.
            </Text>
            <Text tone="warning" variant="small">
              Sharing is <strong>live</strong>: new messages, workflow runs, and
              files added after you enable sharing become visible too. Stop
              sharing to revoke access.
            </Text>
          </div>

          {!state.isLoadingState && (
            // Consent disclosure — exact numbers from the server's
            // share-state snapshot.  Shown both before enable (so the
            // owner knows what they're about to expose) and after
            // enable (so they can audit what the public viewer sees
            // right now).
            <div className="rounded-md border border-border-base bg-surface-muted p-3">
              <Text variant="small" weight="medium" tone="primary">
                {state.isShared ? "Currently sharing" : "About to share"}
              </Text>
              <ul className="mt-1 list-disc pl-5 text-caption text-foreground-body">
                <li>
                  {state.messageCount}{" "}
                  {state.messageCount === 1 ? "message" : "messages"}
                </li>
                {state.autoShareExecutions && (
                  <li>
                    {state.linkedRunCount} workflow{" "}
                    {state.linkedRunCount === 1 ? "run" : "runs"}
                  </li>
                )}
                <li>
                  {state.fileCount} workspace{" "}
                  {state.fileCount === 1 ? "file" : "files"}
                </li>
              </ul>
            </div>
          )}

          {/* Global execution-sharing toggle.  When ON, every agent
              run in this chat — past and future — is included in the
              share automatically.  Locked while shared so the toggle
              state always matches what the viewer sees. */}
          <div className="flex items-center justify-between gap-3 rounded border border-border-base px-3 py-2.5">
            <div className="min-w-0">
              <Text variant="body" weight="medium">
                Share workflow runs in this chat
              </Text>
              <Text variant="small" tone="muted">
                Includes every run from this conversation, including ones that
                happen after you share.
              </Text>
            </div>
            <Switch
              checked={state.autoShareExecutions}
              onCheckedChange={state.setAutoShareExecutions}
              disabled={state.isShared || state.isLoadingState}
              aria-label="Share workflow runs from this chat"
            />
          </div>

          {state.isShared && state.shareUrl && (
            <div className="space-y-2">
              <Text variant="small" weight="medium">
                Share link
              </Text>
              <div className="flex items-center gap-2">
                <input
                  readOnly
                  value={state.shareUrl}
                  className="flex-1 rounded border border-border-base bg-surface-muted px-2 py-1.5 font-mono text-caption"
                />
                <Button
                  size="small"
                  variant="secondary"
                  onClick={state.copyShareUrl}
                  leftIcon={
                    state.copied ? (
                      <Icon icon={Tick02Icon} size={14} />
                    ) : (
                      <Icon icon={Copy01Icon} size={14} />
                    )
                  }
                >
                  {state.copied ? "Copied" : "Copy"}
                </Button>
              </div>
            </div>
          )}
        </div>
        {state.isShared && state.hasReadFailed && (
          <Text variant="small" tone="muted" role="status" className="mt-4">
            We couldn&apos;t check this chat&apos;s sharing. Try again to stop
            it.
          </Text>
        )}
        <Dialog.Footer>
          {state.isShared && state.hasReadFailed ? (
            <Button
              variant="secondary"
              onClick={state.readAgain}
              loading={state.isReading}
            >
              Try again
            </Button>
          ) : state.isShared ? (
            // Two-step destructive confirmation.  First click flips
            // confirmingStop so the button copy reads "Confirm stop";
            // second click fires the DELETE.  A "Cancel" affordance
            // appears alongside the confirm so a misclick is recoverable.
            <>
              {state.confirmingStop && (
                <Button variant="secondary" onClick={state.cancelStop}>
                  Cancel
                </Button>
              )}
              <Button
                variant="destructive"
                onClick={state.requestStop}
                loading={state.isDisabling}
                disabled={!state.canStop}
              >
                {state.confirmingStop ? "Confirm stop sharing" : "Stop sharing"}
              </Button>
            </>
          ) : (
            <Button
              variant="primary"
              onClick={state.enable}
              loading={state.isEnabling}
              disabled={state.isLoadingState}
              leftIcon={<Icon icon={Share03Icon} size={14} />}
            >
              Enable sharing
            </Button>
          )}
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
