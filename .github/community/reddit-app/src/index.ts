import type { IncomingMessage } from "node:http";
import { createServer, getServerPort } from "@devvit/web/server";
import { errorText, log, type Deps } from "./env";
import { devvitReddit } from "./reddit";
import { handle } from "./router";

const deps: Deps = {
  fetch: (input, init) => fetch(input, init),
  now: () => Date.now(),
  reddit: devvitReddit,
};

async function readBody(request: IncomingMessage): Promise<unknown> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  const text = Buffer.concat(chunks).toString("utf8");
  return text ? JSON.parse(text) : {};
}

const server = createServer(async (request, response) => {
  const reply = (status: number, body: object): void => {
    response.writeHead(status, { "Content-Type": "application/json" });
    response.end(JSON.stringify(body));
  };
  try {
    const path = new URL(request.url ?? "/", "http://localhost").pathname;
    const result = request.method === "POST" ? await handle(deps, path, await readBody(request)) : null;
    if (result === null) reply(404, { error: "not found" });
    else reply(200, result);
  } catch (error) {
    log("request_failed", { error: errorText(error) });
    reply(500, { error: "failed" });
  }
});
server.on("error", (error) => log("server_error", { error: errorText(error) }));
server.listen(getServerPort());
