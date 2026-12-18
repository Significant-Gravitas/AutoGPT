import { useGetV2GetLibraryAgent } from "@/app/api/__generated__/endpoints/library/library";
import type { GraphExecutionMeta } from "@/app/api/__generated__/models/graphExecutionMeta";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import type { PageField } from "@/app/api/__generated__/models/pageField";
import type { PageRunForm } from "@/app/api/__generated__/models/pageRunForm";
import { okData } from "@/app/api/helpers";
import { withCalendarDates } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/RunAgentInputs/helpers";
import { RunAgentInputs } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/RunAgentInputs/RunAgentInputs";
import { useAgentRunModal } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/RunAgentModal/useAgentRunModal";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { CredentialsGroupedView } from "@/components/contextual/CredentialsInput/components/CredentialsGroupedView/CredentialsGroupedView";
import type { BlockIOSubSchema } from "@/lib/autogpt-server-api/types";
import { trackPageRunStarted } from "@/services/pages/pages-analytics";
import { useState } from "react";
import { defaultValues, groupFields } from "../helpers";
import type { PageLive } from "../Page";

interface Props {
  section: PageRunForm;
  live?: PageLive;
}

export function RunFormSection({ section, live }: Props) {
  const query = useGetV2GetLibraryAgent(section.library_agent_id, {
    query: { enabled: Boolean(live), select: okData },
  });
  if (!live) return <PreviewForm section={section} />;
  if (query.isLoading) return <Skeleton className="h-32 w-full rounded-xl" />;
  if (query.isError) {
    return (
      <ErrorCard
        context="this workflow"
        responseError={
          query.error instanceof Error
            ? { message: query.error.message }
            : undefined
        }
        onRetry={() => void query.refetch()}
      />
    );
  }
  if (!query.data) return <PreviewForm section={section} />;
  if (query.data.trigger_setup_info) {
    return (
      <Text variant="body" tone="secondary">
        This workflow starts from a trigger. Set it up from the library to run
        it.
      </Text>
    );
  }
  // Keyed by workflow: a slot that now holds another one starts from its values.
  return (
    <LiveForm
      key={section.library_agent_id}
      section={section}
      agent={query.data}
      live={live}
    />
  );
}

function LiveForm({
  section,
  agent,
  live,
}: Props & { agent: LibraryAgent; live: PageLive }) {
  // Stable on purpose: the hook resets the form whenever this reference changes.
  const [initialInputValues] = useState(() => defaultValues(section.fields));
  const run = useAgentRunModal(agent, {
    onRun: (started: GraphExecutionMeta) => {
      trackPageRunStarted("form");
      live.onRunStarted(agent.id, started.id);
    },
    initialInputValues,
  });
  const [edited, setEdited] = useState<string[]>([]);
  const defaults = defaultValues(section.fields);
  const [shownDefaults, setShownDefaults] = useState(() =>
    JSON.stringify(defaults),
  );
  // A bound field's source finished a new run: refresh the fields not typed in.
  if (JSON.stringify(defaults) !== shownDefaults) {
    setShownDefaults(JSON.stringify(defaults));
    run.setInputValues((prev) => ({
      ...prev,
      ...withCalendarDates(agent.input_schema, untouched(defaults, edited)),
    }));
  }
  const credentialFields = Object.entries(
    run.agentCredentialsInputFields ?? {},
  );

  function setInput(key: string, value: unknown) {
    setEdited((prev) => (prev.includes(key) ? prev : [...prev, key]));
    run.setInputValues((prev) => ({ ...prev, [key]: value }));
  }

  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault();
        run.handleRun();
      }}
    >
      <Fields
        fields={section.fields}
        values={run.inputValues}
        onChange={setInput}
      />
      {credentialFields.length && run.isResolvingCredentials ? (
        // Shown early, the picker would claim a field before the steps' keys arrive.
        <Skeleton className="h-14 w-full" />
      ) : credentialFields.length ? (
        <CredentialsGroupedView
          credentialFields={credentialFields}
          requiredCredentials={
            new Set(
              (agent.credentials_input_schema?.required as string[]) ?? [],
            )
          }
          inputCredentials={run.inputCredentials}
          inputValues={run.inputValues}
          onCredentialChange={run.handleCredentialChange}
          onAutoSelect={run.handleCredentialAutoSelect}
          nodeCredentials={run.nodeCredentials}
          nodeCredentialsUnknown={run.nodeCredentialsUnknown}
          clearedFields={run.clearedFields}
        />
      ) : null}
      <div>
        <Button type="submit" size="small" loading={run.isExecuting}>
          {section.button_label}
        </Button>
      </div>
    </form>
  );
}

function PreviewForm({ section }: { section: PageRunForm }) {
  const values = defaultValues(section.fields);
  return (
    <div className="flex flex-col gap-4">
      <Fields fields={section.fields} values={values} readOnly />
      <div>
        <Button size="small" disabled>
          {section.button_label}
        </Button>
      </div>
    </div>
  );
}

interface FieldsProps {
  fields: PageField[];
  values: Record<string, unknown>;
  onChange?: (key: string, value: unknown) => void;
  readOnly?: boolean;
}

function Fields({ fields, values, onChange, readOnly }: FieldsProps) {
  return (
    <>
      {groupFields(fields).map((group, index) => (
        <fieldset key={index} className="flex min-w-0 flex-col gap-3">
          {group.name ? (
            <legend className="mb-1">
              <Text as="span" variant="body" weight="medium">
                {group.name}
              </Text>
            </legend>
          ) : null}
          {group.fields.map((field) => (
            <RunAgentInputs
              key={field.input}
              schema={fieldSchema(field)}
              value={values[field.input]}
              placeholder={field.help ?? undefined}
              onChange={(value) => onChange?.(field.input, value)}
              readOnly={readOnly}
              data-testid={`page-input-${field.input}`}
            />
          ))}
        </fieldset>
      ))}
    </>
  );
}

function untouched(values: Record<string, unknown>, edited: string[]) {
  return Object.fromEntries(
    Object.entries(values).filter(([key]) => !edited.includes(key)),
  );
}

function fieldSchema(field: PageField): BlockIOSubSchema {
  return {
    ...field.input_schema,
    title: field.label,
    description: field.help ?? field.input_schema.description,
  } as BlockIOSubSchema;
}
