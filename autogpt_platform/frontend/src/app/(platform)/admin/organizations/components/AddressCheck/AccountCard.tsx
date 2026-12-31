import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { Text } from "@/components/atoms/Text/Text";
import { formatDay } from "../../dates";

interface Fact {
  label: string;
  value: string;
}

interface Props {
  email: string;
  facts: Fact[];
}

export function AccountCard({ email, facts }: Props) {
  return (
    <div className="rounded-xl border border-border-base">
      <div className="flex items-center gap-3 px-4 py-3">
        <Avatar className="size-10 shrink-0">
          <AvatarFallback>{email}</AvatarFallback>
        </Avatar>
        <div className="flex min-w-0 flex-col">
          <Text variant="body" weight="medium" className="break-all">
            {email}
          </Text>
          <Text variant="small" tone="muted">
            Has an account
          </Text>
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3 border-t border-separator px-4 py-3">
        {facts.map(({ label, value }) => (
          <div key={label} className="flex min-w-0 flex-col gap-0.5">
            <Text variant="small" as="dt" tone="muted">
              {label}
            </Text>
            <Text
              variant="body"
              as="dd"
              weight="medium"
              className="break-words"
            >
              {value}
            </Text>
          </div>
        ))}
      </dl>
    </div>
  );
}

const SIGN_IN_METHODS: Record<string, string> = {
  credential: "a password",
  google: "Google",
  microsoft: "Microsoft",
  apple: "Apple",
};

/** What the server says of the account when it asks back about it. */
export function getServerFacts(account: ExistingAccount): Fact[] {
  const methods = account.sign_in_methods
    .map((method) => SIGN_IN_METHODS[method] ?? method)
    .sort((one, other) => Number(one[0] === "a") - Number(other[0] === "a"))
    .join(" and ");
  return [
    { label: "Made", value: formatDay(account.created_at) },
    {
      label: "Signs in with",
      value: methods ? methods[0].toUpperCase() + methods.slice(1) : "None",
    },
    {
      label: "Last sign-in",
      value: account.last_signed_in_at
        ? formatDay(account.last_signed_in_at)
        : "None on record",
    },
  ];
}
