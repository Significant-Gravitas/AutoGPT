import type { OrgAccessGrantInfo } from "@/app/api/__generated__/models/orgAccessGrantInfo";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { formatDay } from "../../../dates";
import { CustomerMark } from "../../CustomerMark";
import { StateWord } from "../../StateWord";
import { matchesSearch, TABS } from "../helpers";
import type { NoPlanAccount, useNoPlanAccounts } from "../useNoPlanAccounts";
import { COLUMNS } from "./columns";
import { FailedRow, ListHeader, LoadingRows, MoreRow } from "./ListParts";

interface Props {
  noPlan: ReturnType<typeof useNoPlanAccounts>;
  search: string;
  limit: number;
  onMore: () => void;
  onSetUp: (email: string) => void;
  onTurnOn: () => void;
  onTurnOff: (grant: OrgAccessGrantInfo) => void;
}

export function NoPlanRows({
  noPlan,
  search,
  limit,
  onMore,
  onSetUp,
  onTurnOn,
  onTurnOff,
}: Props) {
  const isSearching = search.trim() !== "";
  const found = noPlan.accounts.filter(
    ({ grant }) =>
      !isSearching || matchesSearch(search, grant.name, grant.email),
  );

  return (
    <>
      {found.length > 0 ? (
        <ListHeader columns={["Account", "State", "Why", "On since"]} />
      ) : null}
      <ul className="divide-y divide-separator">
        {noPlan.isError ? (
          <FailedRow onRetry={noPlan.retry}>
            {"Couldn't load the accounts."}
          </FailedRow>
        ) : null}
        {found.slice(0, limit).map((account) => (
          <NoPlanRow
            key={account.grant.user_id}
            account={account}
            onSetUp={() => onSetUp(account.grant.email)}
            onTurnOff={() => onTurnOff(account.grant)}
          />
        ))}
        {noPlan.isLoading ? <LoadingRows /> : null}
        <MoreRow hidden={found.length - limit} onMore={onMore} />
        {found.length === 0 && !noPlan.isLoading && !noPlan.isError ? (
          <li className="px-4 py-4">
            <Text variant="body" tone="secondary">
              {isSearching
                ? "No company matches that."
                : TABS.find(({ id }) => id === "no-plan")?.nothing}
            </Text>
          </li>
        ) : null}
        <li className="px-4 py-3">
          <Text variant="small" tone="muted">
            {found.length > 0
              ? "Organizations are on for these accounts, and none has a plan. A buyer gets both from Set up a customer. "
              : null}
            <Button variant="link" size="inline" onClick={onTurnOn}>
              Turn on without a plan…
            </Button>
          </Text>
        </li>
      </ul>
    </>
  );
}

interface NoPlanRowProps {
  account: NoPlanAccount;
  onSetUp: () => void;
  onTurnOff: () => void;
}

function NoPlanRow({ account, onSetUp, onTurnOff }: NoPlanRowProps) {
  const { grant, owned } = account;
  const name = grant.name?.trim() || null;
  const since = formatDay(grant.granted_at);
  const state = (
    <StateWord kind="needs" isWhole>
      {owned.length > 0
        ? `Owns ${owned.join(", ")}, no plan`
        : "No organization yet"}
    </StateWord>
  );
  const fix = (
    <Button variant="link" size="inline" onClick={onSetUp}>
      Set up their plan
    </Button>
  );

  return (
    <li
      data-testid="no-plan-row"
      className={cn(
        "flex items-center gap-3 px-4 py-3 md:grid md:gap-4",
        COLUMNS,
      )}
    >
      <div className="flex min-w-0 flex-1 items-center gap-3">
        <CustomerMark />
        <div className="flex min-w-0 flex-col items-start">
          <Text
            variant="body"
            weight="medium"
            className="max-w-full break-words"
          >
            {name ?? grant.email}
          </Text>
          {name ? (
            <Text
              variant="small"
              tone="muted"
              className="hidden max-w-full break-all md:block"
            >
              {grant.email}
            </Text>
          ) : null}
          <span className="flex max-w-full flex-col items-start gap-0.5 md:hidden">
            {state}
            {grant.note ? (
              <Text
                variant="small"
                as="span"
                tone="muted"
                className="max-w-full break-words"
              >
                {grant.note}
              </Text>
            ) : null}
            {fix}
          </span>
        </div>
      </div>
      <span className="hidden min-w-0 flex-col items-start md:flex">
        {state}
        <span className="ml-3.5">{fix}</span>
      </span>
      <Text variant="body" className="break-words max-md:hidden">
        {grant.note}
      </Text>
      <Text variant="body" tone="secondary" className="hidden md:block">
        {since}
      </Text>
      <span className="flex shrink-0 justify-end">
        <Button variant="secondary" size="small" onClick={onTurnOff}>
          Turn off
        </Button>
      </span>
    </li>
  );
}
