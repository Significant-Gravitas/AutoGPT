import {
  ArrowUpRight01Icon,
  Copy01Icon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { SALES_ADDRESS } from "@/services/org-team/plan-status";

import { planAskHref, planAskMessage } from "../helpers";
import { PinnedFoot } from "./PinnedFoot";

const STEPS = [
  "You tell AutoGPT your company and how many people.",
  "AutoGPT sets up your team plan.",
  "You name your organization here and invite your team.",
];

interface Props {
  /** The name they had typed for an organization that couldn't start. */
  company: string;
  /** Their organization was refused because no plan waits for them. */
  isRefused: boolean;
  onNotNow: () => void;
}

/** Nothing is stored or sent from here: the person's own mail app sends it. */
export function AskForPlan({ company: typed, isRefused, onNotNow }: Props) {
  const { user } = useAuth();
  const { toast } = useToast();
  const [company, setCompany] = useState(typed);
  const [people, setPeople] = useState("5");
  const [copied, setCopied] = useState<string | null>(null);
  const ask = { company, people, email: user?.email ?? "" };
  const message = planAskMessage(ask);
  const isCopied = copied === message;

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(message);
      setCopied(message);
    } catch {
      toast({
        title: "Couldn't copy the message",
        description: `Write to ${SALES_ADDRESS} yourself.`,
        variant: "destructive",
      });
    }
  }

  return (
    <>
      <div className="flex flex-col gap-4">
        {isRefused ? (
          <Text variant="body" className="break-words">
            No team plan is waiting for {ask.email} right now. If you bought
            one, it may be under another address: reply to the person you bought
            it from.
          </Text>
        ) : null}
        <Text variant="body" tone="secondary">
          An organization starts with a team plan. AutoGPT sets it up with you:
          plan, seats and credits in one step. Nothing is bought here.
        </Text>
        <ol className="flex flex-col gap-2.5">
          {STEPS.map((step, index) => (
            <li key={step} className="flex items-start gap-3">
              <span
                aria-hidden
                className="mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-full bg-surface-hover text-caption font-medium text-foreground-secondary"
              >
                {index + 1}
              </span>
              <Text variant="body" tone="body" className="min-w-0 flex-1">
                {step}
              </Text>
            </li>
          ))}
        </ol>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Input
            id="plan-ask-company"
            label="Company name"
            placeholder="Acme Inc."
            autoComplete="organization"
            textSize="body-lg"
            wrapperClassName="!mb-0"
            value={company}
            onChange={(event) => setCompany(event.target.value)}
          />
          <Input
            id="plan-ask-people"
            label="How many people?"
            type="number"
            min={1}
            textSize="body-lg"
            wrapperClassName="!mb-0"
            value={people}
            onChange={(event) => setPeople(event.target.value)}
          />
        </div>
        <div className="flex flex-col items-start gap-2.5 md:flex-row md:items-center md:justify-between md:gap-4">
          <Text variant="small" tone="muted" role="status" className="min-w-0">
            {isCopied
              ? `Copied. Send it to ${SALES_ADDRESS}.`
              : `Opens an email to ${SALES_ADDRESS} with this filled in. Nothing is created yet.`}
          </Text>
          <Button
            variant="secondary"
            size="small"
            leadingIcon={isCopied ? Tick02Icon : Copy01Icon}
            className="shrink-0"
            onClick={handleCopy}
          >
            Copy the message
          </Button>
        </div>
      </div>
      <PinnedFoot>
        <Dialog.Footer>
          <Button variant="secondary" onClick={onNotNow}>
            Not now
          </Button>
          <Button
            as="NextLink"
            href={planAskHref(ask)}
            rightIcon={<Icon icon={ArrowUpRight01Icon} size={18} />}
          >
            Email AutoGPT
          </Button>
        </Dialog.Footer>
      </PinnedFoot>
    </>
  );
}
