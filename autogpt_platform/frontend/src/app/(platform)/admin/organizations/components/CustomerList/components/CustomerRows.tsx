import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { SetupFix } from "../../CustomerSetups/states";
import type { Customer } from "../customers";
import { holdsSetups, type TabID, TABS } from "../helpers";
import type { useListRows } from "../useListRows";
import { FailedRow, ListHeader, LoadingRows, MoreRow } from "./ListParts";
import { OrganizationRow } from "./OrganizationRow";
import { SetupRow } from "./SetupRow";

const RENEW_FOOT =
  "Renew adds one year to the last day. You see now beside after before it is saved.";

const FOOTS: Partial<Record<TabID, string>> = {
  waiting: "A setup waits until they sign up, or you cancel it.",
  "ending-soon": RENEW_FOOT,
  ended: RENEW_FOOT,
};

interface Props {
  tab: TabID;
  list: ReturnType<typeof useListRows>;
  areSetupsLoading: boolean;
  didSetupsFail: boolean;
  onRetrySetups: () => void;
  isSearching: boolean;
  onMore: () => void;
  newSetupID?: string;
  onOpen: (setup: PendingCustomerSetup) => void;
  onFix: (setup: PendingCustomerSetup, fix: SetupFix) => void;
  onSetUp: () => void;
  onOpenCustomer: (customer: Customer) => void;
  onRenew: (customer: Customer) => void;
}

export function CustomerRows({
  tab,
  list,
  areSetupsLoading,
  didSetupsFail,
  onRetrySetups,
  isSearching,
  onMore,
  newSetupID,
  onOpen,
  onFix,
  onSetUp,
  onOpenCustomer,
  onRenew,
}: Props) {
  const { rows, customers } = list;
  const isMissingSetups = holdsSetups(tab) && didSetupsFail;
  const isLoading =
    (holdsSetups(tab) && areSetupsLoading) ||
    customers.isLoading ||
    customers.isLoadingMore;
  const isEmpty =
    rows.length === 0 &&
    !isLoading &&
    !isMissingSetups &&
    !customers.isError &&
    !customers.lookUpRefusal;

  return (
    <>
      {rows.length > 0 ? (
        <ListHeader columns={["Customer", "State", "Plan", "Last day"]} />
      ) : null}
      <ul className="divide-y divide-separator">
        {isMissingSetups ? (
          <FailedRow onRetry={onRetrySetups}>
            {"Couldn't load the setups that are waiting."}
          </FailedRow>
        ) : null}
        {customers.isError ? (
          <FailedRow onRetry={customers.retry}>
            {"Couldn't load the customers."}
          </FailedRow>
        ) : null}
        {customers.lookUpRefusal ? (
          <li className="px-4 py-4">
            <Text variant="body" tone="secondary" className="break-words">
              {customers.lookUpRefusal}
            </Text>
          </li>
        ) : null}
        {customers.didCountsFail && !customers.isError ? (
          <FailedRow onRetry={customers.retry}>
            {"Couldn't load how many customers there are."}
          </FailedRow>
        ) : null}
        {customers.isIncomplete ? (
          <FailedRow onRetry={customers.retry}>
            The list changed while it loaded, so a customer may be missing.
          </FailedRow>
        ) : null}
        {rows.map((row) =>
          row.kind === "setup" ? (
            <SetupRow
              key={row.setup.id}
              setup={row.setup}
              isNew={row.setup.id === newSetupID}
              onOpen={() => onOpen(row.setup)}
              onFix={(fix) => onFix(row.setup, fix)}
            />
          ) : (
            <OrganizationRow
              key={row.customer.id}
              customer={row.customer}
              onOpen={() => onOpenCustomer(row.customer)}
              onRenew={() => onRenew(row.customer)}
            />
          ),
        )}
        {isLoading ? <LoadingRows /> : null}
        {isLoading ? null : <MoreRow hidden={list.hidden} onMore={onMore} />}
        {isEmpty ? (
          <li className="px-4 py-4">
            <Text variant="body" tone="secondary" className="break-words">
              {isSearching
                ? customers.nobody
                  ? `No account signs in with ${customers.nobody}.`
                  : "No company matches that."
                : TABS.find(({ id }) => id === tab)?.nothing}
              {tab === "all" && !isSearching ? (
                <>
                  {" "}
                  <Button variant="link" size="inline" onClick={onSetUp}>
                    Set up the first one.
                  </Button>
                </>
              ) : null}
            </Text>
          </li>
        ) : null}
        {FOOTS[tab] && rows.length > 0 ? (
          <li className="px-4 py-3">
            <Text variant="small" tone="muted">
              {FOOTS[tab]}
            </Text>
          </li>
        ) : null}
      </ul>
    </>
  );
}
