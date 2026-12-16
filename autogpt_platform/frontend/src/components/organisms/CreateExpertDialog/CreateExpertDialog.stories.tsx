import type { Meta, StoryObj } from "@storybook/nextjs";
import { delay, http, HttpResponse } from "msw";
import { fn, userEvent, within } from "storybook/test";
import { DEFAULT_EXPERT_AVATAR_URL } from "@/components/molecules/ExpertAvatar/helpers";
import { CreateExpertDialog } from "./CreateExpertDialog";

const meta = {
  title: "Organisms/CreateExpertDialog",
  component: CreateExpertDialog,
  args: { open: true, onClose: fn() },
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "Creates an expert without leaving the page: avatar, name, role and a short description, with job title, writing voice, weekly budget, workflows and skills one click away under advanced options.",
      },
    },
    msw: {
      handlers: [
        http.post("*/api/experts/avatars/generations", () =>
          HttpResponse.json(
            { id: "preview", status: "pending" },
            { status: 202 },
          ),
        ),
        http.get("*/api/experts/avatars/generations/preview", async () => {
          await delay(2000);
          return HttpResponse.json({
            id: "preview",
            status: "complete",
            avatar_url: DEFAULT_EXPERT_AVATAR_URL,
          });
        }),
        http.get("*/api/store/agents", () =>
          HttpResponse.json({ agents: [], pagination: {} }),
        ),
        http.get("*/api/library/agents", () =>
          HttpResponse.json({ agents: [], pagination: {} }),
        ),
        http.get("*/api/store/skills", () =>
          HttpResponse.json({ skills: [], pagination: {} }),
        ),
        http.get("*/api/skills", () => HttpResponse.json([])),
        http.post("*/api/experts/raise", async () => {
          await delay("infinite");
          return HttpResponse.json({});
        }),
      ],
    },
  },
} satisfies Meta<typeof CreateExpertDialog>;

export default meta;
type Story = StoryObj<typeof meta>;

export const Basic: Story = {};

/** A `?role=` link opens the form on that role. */
export const OpenedOnARole: Story = {
  args: { initialRole: "researcher" },
};

export const Advanced: Story = {
  play: async () => {
    const dialog = within(document.body);
    await userEvent.type(await dialog.findByLabelText("Name"), "Maria");
    await userEvent.click(
      dialog.getByRole("button", { name: "Add more advanced options" }),
    );
  },
};

export const Creating: Story = {
  play: async () => {
    const dialog = within(document.body);
    await userEvent.type(await dialog.findByLabelText("Name"), "Maria");
    await userEvent.click(
      dialog.getByRole("button", { name: "Create expert" }),
    );
  },
};
