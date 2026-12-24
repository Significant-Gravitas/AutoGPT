// Registers the GitHub Linked badge's metadata record with Discord. Run once
// during setup, and again only if src/badge.ts changes:
//
//   DISCORD_APPLICATION_ID=... DISCORD_BOT_TOKEN=... pnpm register-metadata
import { BADGE_METADATA } from "../src/badge.ts";

const applicationId = process.env.DISCORD_APPLICATION_ID;
const botToken = process.env.DISCORD_BOT_TOKEN;
if (!applicationId || !botToken) {
  console.error("Set DISCORD_APPLICATION_ID and DISCORD_BOT_TOKEN.");
  process.exit(1);
}

const response = await fetch(`https://discord.com/api/v10/applications/${applicationId}/role-connections/metadata`, {
  method: "PUT",
  headers: {
    Authorization: `Bot ${botToken}`,
    "Content-Type": "application/json",
    "User-Agent": "DiscordBot (https://github.com/Significant-Gravitas/AutoGPT, 1.0)",
  },
  body: JSON.stringify(BADGE_METADATA),
});
console.log(response.status, await response.text());
if (!response.ok) process.exit(1);
