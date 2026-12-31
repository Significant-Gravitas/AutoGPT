"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { cn } from "@/lib/utils";
import { useState } from "react";
import type { SetupFix } from "../CustomerSetups/states";
import { COLUMNS } from "./components/columns";
import { CustomerRow } from "./components/CustomerRow";
import {
  isTabID,
  matchesSearch,
  putFirst,
  ROWS_AT_A_TIME,
  sortIntoTabs,
  type TabID,
  TABS,
} from "./helpers";

interface Props {
  /** Undefined until they load. */
  setups: PendingCustomerSetup[] | undefined;
  isError: boolean;
  onRetry: () => void;
  tab: TabID;
  onTabChange: (tab: TabID) => void;
  onOpen: (setup: PendingCustomerSetup) => void;
  onFix: (setup: PendingCustomerSetup, fix: SetupFix) => void;
  onSetUp: () => void;
  /** The one just saved: first and marked while its receipt is open. */
  newSetupID?: string;
}

export function CustomerList({
  setups,
  isError,
  onRetry,
  tab,
  onTabChange,
  onOpen,
  onFix,
  onSetUp,
  newSetupID,
}: Props) {
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(ROWS_AT_A_TIME);
  const tabs = setups ? sortIntoTabs(setups) : null;
  const rows = putFirst(tabs?.[tab] ?? [], newSetupID);
  const isSearching = search.trim() !== "";
  const found = isSearching
    ? rows.filter((setup) => matchesSearch(setup, search))
    : rows;
  const hidden = Math.max(0, found.length - limit);

  function changeTab(value: string) {
    if (!isTabID(value)) return;
    onTabChange(value);
    setLimit(ROWS_AT_A_TIME);
  }

  return (
    <TabsLine value={tab} onValueChange={changeTab} variant="compact">
      <div
        // Keeps customers' addresses out of what clicks and replays record.
        className="ph-no-capture flex flex-col gap-4"
      >
        <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between md:gap-6">
          <div className="-m-1 min-w-0 overflow-x-auto p-1">
            {/* The underline is measured as the tabs appear, so they appear anew
                once their counts are there. */}
            <TabsLineList key={tabs ? "counted" : "loading"}>
              {TABS.map(({ id, label }) => (
                <TabsLineTrigger key={id} value={id}>
                  {tabs ? `${label} ${tabs[id].length}` : label}
                </TabsLineTrigger>
              ))}
            </TabsLineList>
          </div>
          <SearchInput
            value={search}
            onChange={(value) => {
              setSearch(value);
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
            {found.length > 0 ? <ListHeader /> : null}
            <ul className="divide-y divide-separator">
              {isError ? (
                <li className="flex items-center justify-between gap-3 px-4 py-3">
                  <Text variant="body" tone="secondary">
                    {"Couldn't load the setups that are waiting."}
                  </Text>
                  <Button
                    variant="secondary"
                    size="small"
                    onClick={onRetry}
                    className="shrink-0"
                  >
                    Retry
                  </Button>
                </li>
              ) : null}
              {!setups && !isError ? <LoadingRows /> : null}
              {found.slice(0, limit).map((setup) => (
                <CustomerRow
                  key={setup.id}
                  setup={setup}
                  isNew={setup.id === newSetupID}
                  onOpen={() => onOpen(setup)}
                  onFix={(fix) => onFix(setup, fix)}
                />
              ))}
              {hidden > 0 ? (
                <li className="px-4 py-3">
                  <Button
                    variant="link"
                    size="inline"
                    onClick={() => setLimit(limit + ROWS_AT_A_TIME)}
                  >
                    {`Show ${Math.min(hidden, ROWS_AT_A_TIME)} more`}
                  </Button>
                </li>
              ) : null}
              {setups && found.length === 0 ? (
                <li className="px-4 py-4">
                  <NoRows
                    tab={tab}
                    isSearching={isSearching}
                    onSetUp={onSetUp}
                  />
                </li>
              ) : null}
              {tab === "waiting" && found.length > 0 ? (
                <li className="px-4 py-3">
                  <Text variant="small" tone="muted">
                    A setup waits until they sign up, or you cancel it.
                  </Text>
                </li>
              ) : null}
            </ul>
          </div>
        </TabsLineContent>
      </div>
    </TabsLine>
  );
}

function ListHeader() {
  return (
    <div
      className={cn(
        "hidden gap-4 border-b border-separator px-4 py-2.5 md:grid",
        COLUMNS,
      )}
    >
      {["Customer", "State", "Plan", "Last day"].map((column) => (
        <Text key={column} variant="small" as="span" tone="muted">
          {column}
        </Text>
      ))}
    </div>
  );
}

interface NoRowsProps {
  tab: TabID;
  isSearching: boolean;
  onSetUp: () => void;
}

function NoRows({ tab, isSearching, onSetUp }: NoRowsProps) {
  const nothing = TABS.find(({ id }) => id === tab)?.nothing;
  return (
    <Text variant="body" tone="secondary">
      {isSearching ? "No company matches that." : nothing}
      {tab === "all" && !isSearching ? (
        <>
          {" "}
          <Button variant="link" size="inline" onClick={onSetUp}>
            Set up the first one.
          </Button>
        </>
      ) : null}
    </Text>
  );
}

function LoadingRows() {
  return [0, 1, 2].map((row) => (
    <li
      key={row}
      aria-hidden="true"
      className="flex items-center gap-3 px-4 py-3"
    >
      <Skeleton className="size-10 shrink-0 rounded-md" />
      <span className="flex flex-1 flex-col gap-2">
        <Skeleton className="h-4 w-40" />
        <Skeleton className="h-3 w-64 max-w-full" />
      </span>
    </li>
  ));
}
