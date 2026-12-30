"use client";

import type { OrgAccessGrantInfo } from "@/app/api/__generated__/models/orgAccessGrantInfo";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { useState } from "react";
import type { SetupFix } from "../CustomerSetups/states";
import { NoPlanRows } from "./components/NoPlanRows";
import { CustomerRows } from "./components/CustomerRows";
import type { Customer } from "./customers";
import { isTabID, ROWS_AT_A_TIME, type TabID, TABS } from "./helpers";
import { useListRows } from "./useListRows";
import { useNoPlanAccounts } from "./useNoPlanAccounts";

interface Props {
  /** Undefined until they load. */
  setups: PendingCustomerSetup[] | undefined;
  isError: boolean;
  onRetry: () => void;
  tab: TabID;
  onTabChange: (tab: TabID) => void;
  search: string;
  onSearchChange: (search: string) => void;
  onOpen: (setup: PendingCustomerSetup) => void;
  onFix: (setup: PendingCustomerSetup, fix: SetupFix) => void;
  onSetUp: (email?: string) => void;
  onTurnOn: () => void;
  onTurnOff: (grant: OrgAccessGrantInfo) => void;
  onOpenCustomer: (customer: Customer) => void;
  onRenew: (customer: Customer) => void;
  /** The one just saved: first and marked while its receipt is open. */
  newSetupID?: string;
}

export function CustomerList({
  setups,
  isError,
  onRetry,
  tab,
  onTabChange,
  search,
  onSearchChange,
  onOpen,
  onFix,
  onSetUp,
  onTurnOn,
  onTurnOff,
  onOpenCustomer,
  onRenew,
  newSetupID,
}: Props) {
  const [limit, setLimit] = useState(ROWS_AT_A_TIME);
  // Its accounts load when the tab is first opened, and its count stays then.
  const [wasNoPlanOpen, setWasNoPlanOpen] = useState(false);
  const noPlan = useNoPlanAccounts({ setups, isEnabled: wasNoPlanOpen });
  const list = useListRows({ setups, tab, search, limit, newSetupID });
  const counts = { ...list.counts, "no-plan": noPlan.count };

  function showMore() {
    setLimit(limit + ROWS_AT_A_TIME);
    list.loadUpTo(limit + ROWS_AT_A_TIME);
  }

  function changeTab(value: string) {
    if (!isTabID(value)) return;
    onTabChange(value);
    setLimit(ROWS_AT_A_TIME);
    if (value === "no-plan") setWasNoPlanOpen(true);
  }

  const isCounted = counts.all !== undefined && counts[tab] !== undefined;
  return (
    <TabsLine value={tab} onValueChange={changeTab} variant="compact">
      <div
        // Keeps customers' addresses out of what clicks and replays record.
        className="ph-no-capture flex flex-col gap-4"
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between md:gap-6">
          <div className="-m-1 min-w-0 overflow-x-auto p-1 max-md:scroll-pr-8 max-md:[mask-image:linear-gradient(to_right,black_calc(100%_-_2rem),transparent)] max-md:pr-8">
            {/* The underline is measured as the tabs appear, so they appear anew
                once the open one's count is there. */}
            <TabsLineList key={isCounted ? "counted" : "loading"}>
              {TABS.map(({ id, label }) => (
                <TabsLineTrigger key={id} value={id}>
                  {[label, counts[id]]
                    .filter((part) => part !== undefined)
                    .join(" ")}
                </TabsLineTrigger>
              ))}
            </TabsLineList>
          </div>
          <SearchInput
            value={search}
            onChange={(value) => {
              onSearchChange(value);
              setLimit(ROWS_AT_A_TIME);
            }}
            placeholder="Find a company"
            autoComplete="off"
            spellCheck={false}
            size="small"
            className="md:w-64"
          />
        </div>
        <TabsLineContent value={tab} className="mt-0">
          <div className="overflow-hidden rounded-2xl border border-border-base bg-surface">
            {tab === "no-plan" ? (
              <NoPlanRows
                search={search}
                limit={limit}
                onMore={showMore}
                noPlan={noPlan}
                onSetUp={onSetUp}
                onTurnOn={onTurnOn}
                onTurnOff={onTurnOff}
              />
            ) : (
              <CustomerRows
                tab={tab}
                list={list}
                areSetupsLoading={!setups && !isError}
                didSetupsFail={isError}
                onRetrySetups={onRetry}
                isSearching={search.trim() !== ""}
                onMore={showMore}
                newSetupID={newSetupID}
                onOpen={onOpen}
                onFix={onFix}
                onSetUp={() => onSetUp()}
                onOpenCustomer={onOpenCustomer}
                onRenew={onRenew}
              />
            )}
          </div>
        </TabsLineContent>
      </div>
    </TabsLine>
  );
}
