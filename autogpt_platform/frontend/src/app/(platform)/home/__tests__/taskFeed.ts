import { http, HttpResponse, type JsonBodyType } from "msw";
import { getGetHomeFeedMockHandler200 } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import { server } from "@/mocks/mock-server";

/** Serves the feeds in turn, the last one from then on. */
export function serveFeeds(...feeds: HomeFeed[]) {
  const requests: Request[] = [];
  server.use(
    getGetHomeFeedMockHandler200(({ request }) => {
      requests.push(request);
      return feeds[Math.min(requests.length - 1, feeds.length - 1)];
    }),
  );
  return requests;
}

/** Captures what Home posts to a URL, answering with `status` and `body`. */
export function capturePosts(
  path: RegExp,
  status = 200,
  body: JsonBodyType = {},
) {
  const bodies: unknown[] = [];
  const urls: string[] = [];
  server.use(
    http.post(path, async ({ request }) => {
      urls.push(request.url);
      const text = await request.text();
      bodies.push(text ? JSON.parse(text) : null);
      return HttpResponse.json(body, { status });
    }),
  );
  return { bodies, urls };
}
