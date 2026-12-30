import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Text } from "@/components/atoms/Text/Text";
import { formatDay } from "../../dates";
import { type CheckedAccount, getOwned } from "./checkAddress";

interface Fact {
  label: string;
  value: string;
}

interface Props {
  email: string;
  image?: string | null;
  isBanned?: boolean;
  facts: Fact[];
}

export function AccountCard({ email, image, isBanned, facts }: Props) {
  return (
    <div className="rounded-xl border border-border-base">
      <div className="flex items-center gap-3 px-4 py-3">
        <Avatar className="size-10 shrink-0">
          {image ? <AvatarImage src={image} alt="" /> : null}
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
      {isBanned ? (
        <div className="border-t border-separator px-4 py-3">
          <Text variant="body" tone="secondary">
            This account is banned, so nothing is given while it is.
          </Text>
        </div>
      ) : null}
    </div>
  );
}

export function getCheckedFacts(
  account: CheckedAccount,
  serverAccount?: ExistingAccount | null,
): Fact[] {
  const isSame = serverAccount?.id === account.user.id;
  return [
    ...(serverAccount && isSame
      ? getServerFacts(serverAccount)
      : [{ label: "Made", value: formatDay(account.user.createdAt) }]),
    { label: "Organizations", value: describeOrganizations(account) },
  ];
}

function describeOrganizations(account: CheckedAccount) {
  const owned = getOwned(account);
  if (owned.length > 0) {
    return `Owns ${owned.map((org) => org.name).join(", ")}`;
  }
  const { length } = account.organizations;
  return length > 0 ? `In ${length}, owns none` : "None";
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
