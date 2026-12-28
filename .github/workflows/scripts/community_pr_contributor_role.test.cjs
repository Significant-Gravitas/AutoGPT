// Runs community_pr_contributor_role.cjs against fake GitHub data and a stand-in for the
// roles service. test_community_pr_comments.py runs this file with the workflow step's env
// in WORKFLOW_STEP_ENV.
const { test, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

assert.ok(process.env.WORKFLOW_STEP_ENV, 'run this file through test_community_pr_comments.py');
const spec = { env: JSON.parse(process.env.WORKFLOW_STEP_ENV) };
const script = require(process.env.COMMUNITY_SCRIPT_PATH || path.join(__dirname, 'community_pr_contributor_role.cjs'));
const HOUR = 60 * 60 * 1000;
const repo = { owner: 'Significant-Gravitas', repo: 'AutoGPT' };

function setEnv({ dryRunInput = '', token = 'state-token', switchValue = 'on' } = {}) {
  for (const [key, value] of Object.entries(spec.env)) process.env[key] = String(value);
  process.env.DRY_RUN_INPUT = dryRunInput;
  process.env.LINK_STATE_TOKEN = token;
  process.env.SWITCH = switchValue;
}

// What each scenario changes, put back after it.
const realFetch = globalThis.fetch;
const envKeys = [...new Set([...Object.keys(spec.env), 'DRY_RUN_INPUT', 'LINK_STATE_TOKEN', 'SWITCH'])];
const realEnv = Object.fromEntries(envKeys.map((key) => [key, process.env[key]]));
function restoreGlobals() {
  globalThis.fetch = realFetch;
  for (const key of envKeys) {
    if (realEnv[key] === undefined) delete process.env[key];
    else process.env[key] = realEnv[key];
  }
}

let nextNumber = 5000;
let nextId = 1;
const ids = new Map();
const idFor = (login) => { if (!ids.has(login)) ids.set(login, nextId++); return ids.get(login); };

// A world of authors. Each author has a number of older merged PRs and the PRs the
// scenario merges inside the window.
function world({ writers = [], failCommentOn = null, listLagsFor = [], labelExists = false } = {}) {
  const prs = [];        // what pulls.list returns: closed PRs
  const history = new Map(); // login -> issues.listForRepo items (closed)
  const labelled = new Set();
  const writes = [];
  const lookups = [];
  const opts = { failCommentOn };
  const author = (login, { olderMerged = 0, association = 'CONTRIBUTOR', type = 'User' } = {}) => {
    const items = history.get(login) ?? [];
    for (let i = 0; i < olderMerged; i++) {
      items.push({ number: nextNumber++, pull_request: { merged_at: new Date(Date.now() - 400 * 24 * HOUR).toISOString() } });
    }
    history.set(login, items);
    return { login, association, type };
  };
  const merge = (who, hoursAgo, { merged = true } = {}) => {
    const at = new Date(Date.now() - hoursAgo * HOUR).toISOString();
    const pr = {
      number: nextNumber++,
      updated_at: at,
      merged_at: merged ? at : null,
      user: { login: who.login, id: idFor(who.login), type: who.type },
      author_association: who.association,
      labels: [],
    };
    prs.push(pr);
    if (merged && !listLagsFor.includes(who.login)) {
      history.get(who.login).push({ number: pr.number, pull_request: { merged_at: at } });
    }
    return pr;
  };
  const github = {
    rest: {
      pulls: {
        list: async ({ per_page, page, state, sort, direction }) => {
          assert.equal(state, 'closed'); assert.equal(sort, 'updated'); assert.equal(direction, 'desc');
          const sorted = [...prs].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at));
          return { data: sorted.slice((page - 1) * per_page, page * per_page) };
        },
      },
      issues: {
        listForRepo: async ({ creator, labels, state, per_page, page = 1 }) => {
          lookups.push(creator);
          if (labels) return { data: labelled.has(creator) ? [{ number: 1 }] : [] };
          assert.equal(state, 'closed');
          return { data: (history.get(creator) ?? []).slice((page - 1) * per_page, page * per_page) };
        },
        createLabel: async ({ name }) => {
          if (labelExists) {
            writes.push(['createLabel exists', name]);
            throw Object.assign(new Error('label already exists'), { status: 422 });
          }
          writes.push(['createLabel', name]);
        },
        addLabels: async ({ issue_number }) => {
          writes.push(['addLabels', issue_number]);
          const target = prs.find((p) => p.number === issue_number);
          target.labels.push({ name: 'discord-contributor' });
          labelled.add(target.user.login);
        },
        createComment: async ({ issue_number, body }) => {
          if (issue_number === opts.failCommentOn) {
            writes.push(['createComment failed', issue_number]);
            throw Object.assign(new Error('comment refused'), { status: 500 });
          }
          writes.push(['createComment', issue_number, body]);
        },
      },
      repos: {
        getCollaboratorPermissionLevel: async ({ username }) => ({ data: { permission: writers.includes(username) ? 'write' : 'read' } }),
      },
    },
  };
  return { github, writes, lookups, labelled, author, merge, prs, history, opts };
}

// No scenario reaches the network: until one installs a stand-in, a request fails it.
let strayRequest = null;
let serviceRequests = [];
beforeEach(() => {
  strayRequest = null;
  serviceRequests = [];
  globalThis.fetch = async (url) => {
    strayRequest = String(url);
    throw new Error(`no stand-in for a request to ${url}`);
  };
});
afterEach(() => {
  restoreGlobals();
  assert.equal(strayRequest, null, 'a request went out with no stand-in installed');
});

// The roles service stand-in: answers by GitHub id, or misbehaves.
function service(mode) {
  const requests = [];
  serviceRequests = requests;
  globalThis.fetch = async (url, init) => {
    requests.push({ url, init });
    if (mode === 'down') throw Object.assign(new Error('connect refused'), { name: 'TypeError' });
    if (mode === 'slow') {
      // A real slow server holds a socket open; stand in for it with a timer that keeps Node running.
      return new Promise((_, reject) => {
        const socket = setTimeout(() => {}, 10_000);
        init.signal.addEventListener('abort', () => { clearTimeout(socket); reject(init.signal.reason); });
      });
    }
    if (mode === 401) return new Response('Unauthorized', { status: 401 });
    if (mode === 'nonsense') return new Response('{"linked":"yes"}', { status: 200 });
    if (mode === 'extra field') return new Response(JSON.stringify({ linked: true, since: 'later' }), { status: 200 });
    return new Response(JSON.stringify({ linked: mode === true }), { status: 200 });
  };
  return requests;
}

async function runOnce(w, { ref = 'refs/heads/master', eventName = 'schedule', ...envOptions } = {}) {
  setEnv(envOptions);
  const logs = [];
  const warnings = [];
  try {
    await script({ github: w.github, context: { repo, ref, eventName }, core: { info: (m) => logs.push(m), warning: (m) => warnings.push(m) } });
  } finally {
    // Every scenario: the service is asked only at LINK_STATE_URL, by POST, with the token as
    // its bearer, a time limit and nothing but the GitHub id, and the token is in no log line,
    // warning or comment.
    for (const { url, init } of serviceRequests) {
      assert.equal(url, spec.env.LINK_STATE_URL);
      assert.equal(init.method, 'POST');
      assert.equal(init.headers.Authorization, 'Bearer state-token');
      assert.ok(init.signal instanceof AbortSignal, 'each request has a time limit');
      assert.deepEqual(Object.keys(JSON.parse(init.body)), ['github_id']);
    }
    for (const text of [...logs, ...warnings, ...comments(w).map(([, , body]) => body)]) {
      assert.ok(!text.includes('state-token'), 'the token is never in a log line, warning or comment');
    }
  }
  return { logs, warnings };
}

const comments = (w) => w.writes.filter(([kind]) => kind === 'createComment');

test('1. a fifth merged PR from an outside author gets the label, then one comment', async () => {
  const w = world(); service(true);
  w.merge(w.author('ana', { olderMerged: 4 }), 1);
  await runOnce(w);
  assert.deepEqual(w.writes.map(([k]) => k), ['createLabel', 'addLabels', 'createComment']);
  assert.match(comments(w)[0][2], /^Congratulations, @ana! That's 5 merged PRs in AutoGPT/);
});
test('2. the sixth gets nothing', async () => {
  const w = world(); service(true);
  const ana = w.author('ana', { olderMerged: 4 });
  w.merge(ana, 2);
  await runOnce(w);
  w.writes.length = 0;
  w.merge(ana, 1);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('3. a fourth gets nothing', async () => {
  const w = world(); service(true);
  w.merge(w.author('bo', { olderMerged: 3 }), 1);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('4. team members, bots and a private-membership writer get nothing', async () => {
  const w = world({ writers: ['quiet'] }); service(true);
  w.merge(w.author('staff', { olderMerged: 9, association: 'MEMBER' }), 1);
  w.merge(w.author('helper', { olderMerged: 9, association: 'COLLABORATOR' }), 1);
  w.merge(w.author('renovate[bot]', { olderMerged: 9, type: 'Bot', association: 'NONE' }), 1);
  w.merge(w.author('quiet', { olderMerged: 9 }), 1);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('5. an author with an older PR labelled by hand gets nothing', async () => {
  const w = world(); service(true);
  w.merge(w.author('cy', { olderMerged: 6 }), 1);
  w.labelled.add('cy');
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('6. a fourth and fifth merge between runs give one comment, on the newer', async () => {
  const w = world(); service(true);
  const di = w.author('di', { olderMerged: 3 });
  w.merge(di, 2);
  const newer = w.merge(di, 1);
  await runOnce(w);
  assert.equal(comments(w).length, 1);
  assert.equal(comments(w)[0][1], newer.number);
});
test('7. a failed comment leaves the label on, fails the run, and the next run does not comment', async () => {
  const w = world(); service(true);
  const pr = w.merge(w.author('ed', { olderMerged: 4 }), 1);
  w.opts.failCommentOn = pr.number;
  await assert.rejects(runOnce(w), /comment refused/);
  assert.ok(w.labelled.has('ed'));
  w.writes.length = 0;
  w.opts.failCommentOn = null;
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('8. linked: the congratulations text; not linked: how to link', async () => {
  const w = world();
  w.merge(w.author('fay', { olderMerged: 4 }), 1);
  service(true);
  await runOnce(w);
  assert.match(comments(w)[0][2], /already linked, so there's nothing to do/);
  const w2 = world();
  w2.merge(w2.author('gus', { olderMerged: 4 }), 1);
  service(false);
  await runOnce(w2);
  assert.match(comments(w2)[0][2], /To get it, sign in with Discord and GitHub at https:\/\/roles\.agpt\.co\/link\./);
  assert.match(comments(w2)[0][2], /Details and unlinking: https:\/\/roles\.agpt\.co\/privacy$/);
});
test('9. down, slow, 401 or nonsense from the service: the text for both cases, and the run succeeds', async () => {
  for (const mode of ['down', 'slow', 401, 'nonsense']) {
    const w = world();
    w.merge(w.author(`h${mode}`, { olderMerged: 4 }), 1);
    service(mode);
    const { warnings } = await runOnce(w);
    assert.match(comments(w)[0][2], /Already linked your GitHub and Discord accounts\?/, String(mode));
    assert.equal(warnings.length, 1, String(mode));
    assert.ok(!warnings[0].includes('state-token'), 'the token is never in a warning');
  }
});
test('10. no secret: the text for both cases, and no request to the service', async () => {
  const w = world();
  w.merge(w.author('ida', { olderMerged: 4 }), 1);
  const requests = service(true);
  await runOnce(w, { token: '' });
  assert.equal(requests.length, 0);
  assert.match(comments(w)[0][2], /Already linked your GitHub and Discord accounts\?/);
});
test('11. each text has exactly one @, the author\'s', async () => {
  for (const mode of [true, false, 401]) {
    const w = world();
    w.merge(w.author('jo', { olderMerged: 4 }), 1);
    service(mode);
    await runOnce(w);
    assert.equal(comments(w)[0][2].match(/@/g).length, 1, String(mode));
    assert.ok(comments(w)[0][2].includes('@jo!'));
  }
});
test('12. the switch off or anything but "on": nothing is written and the service is not asked', async () => {
  for (const switchValue of ['', 'off', 'ON', 'yes']) {
    const w = world();
    w.merge(w.author('kim', { olderMerged: 4 }), 1);
    const requests = service(true);
    await runOnce(w, { switchValue });
    assert.equal(w.writes.length, 0, switchValue);
    assert.equal(requests.length, 0, switchValue);
  }
});
test('13. a fifth merge 73 hours old gets nothing; 71 hours old gets the comment', async () => {
  const w = world(); service(true);
  w.merge(w.author('lu', { olderMerged: 4 }), 73);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
  const w2 = world(); service(true);
  w2.merge(w2.author('mo', { olderMerged: 4 }), 71);
  await runOnce(w2);
  assert.equal(comments(w2).length, 1);
});
test('14. a dry run writes nothing, asks no one, and names who and their count', async () => {
  const w = world();
  w.merge(w.author('ned', { olderMerged: 30 }), 1);
  const requests = service(true);
  const { logs } = await runOnce(w, { eventName: 'workflow_dispatch', dryRunInput: 'true' });
  assert.equal(w.writes.length, 0);
  assert.equal(requests.length, 0);
  assert.ok(logs.includes(`Dry run: would tell ned on #${w.prs[0].number}, with 31 merged PRs`));
});
test('15. a run on any branch but master writes nothing, even with dry_run off', async () => {
  const w = world(); service(true);
  w.merge(w.author('ola', { olderMerged: 4 }), 1);
  await runOnce(w, { ref: 'refs/heads/dev', eventName: 'workflow_dispatch', dryRunInput: 'false' });
  await runOnce(w, { ref: 'refs/heads/dev' });
  assert.equal(w.writes.length, 0);
});
test('16. six qualifying authors: 5 told this run and 1 the next, oldest merge first', async () => {
  const w = world(); service(true);
  const prs = Array.from({ length: 6 }, (_, i) => w.merge(w.author(`p${i}`, { olderMerged: 4 }), 10 - i));
  await runOnce(w);
  assert.deepEqual(comments(w).map(([, n]) => n), prs.slice(0, 5).map((p) => p.number));
  w.writes.length = 0;
  await runOnce(w);
  assert.deepEqual(comments(w).map(([, n]) => n), [prs[5].number]);
});
test('17. the count is exact for a long-time contributor, and counts a merge the list hasn\'t caught up with', async () => {
  const w = world({ listLagsFor: ['quinn'] }); service(true);
  w.merge(w.author('quinn', { olderMerged: 30 }), 1);
  await runOnce(w);
  assert.match(comments(w)[0][2], /That's 31 merged PRs/);
  const w2 = world(); service(true);
  w2.merge(w2.author('rae', { olderMerged: 30 }), 1);
  await runOnce(w2);
  assert.match(comments(w2)[0][2], /That's 31 merged PRs/);
});
test('18. a hand-started run on master with dry_run off and the switch on writes', async () => {
  const w = world(); service(true);
  w.merge(w.author('sam', { olderMerged: 4 }), 1);
  await runOnce(w, { eventName: 'workflow_dispatch', dryRunInput: 'false' });
  assert.equal(comments(w).length, 1);
});
test('19. closed without merging gets nothing', async () => {
  const w = world(); service(true);
  w.merge(w.author('tia', { olderMerged: 6 }), 1, { merged: false });
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});

test('20. a merge with more than 150 newer closed PRs ahead of it is still found', async () => {
  const w = world(); service(true);
  const target = w.merge(w.author('uma', { olderMerged: 4 }), 50);
  const staff = w.author('busy', { olderMerged: 0, association: 'MEMBER' });
  for (let i = 0; i < 200; i++) w.merge(staff, 49 - i * 0.2);
  const { warnings } = await runOnce(w);
  assert.deepEqual(comments(w).map(([, n]) => n), [target.number]);
  assert.equal(warnings.length, 0);
});
test('21. a runaway list stops at the page limit and warns', async () => {
  const w = world(); service(true);
  const staff = w.author('flood', { olderMerged: 0, association: 'MEMBER' });
  for (let i = 0; i < 1001; i++) w.merge(staff, 60 - i * 0.05);
  const { warnings } = await runOnce(w);
  assert.equal(w.writes.length, 0);
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /without reaching the end of the window/);
});

test('22. an author already past 5 and never told is told once, then never again', async () => {
  const w = world(); service(true);
  const vic = w.author('vic', { olderMerged: 11 });
  w.merge(vic, 2);
  await runOnce(w);
  assert.match(comments(w)[0][2], /That's 12 merged PRs/);
  w.writes.length = 0;
  w.merge(vic, 1);
  await runOnce(w);
  assert.equal(w.writes.length, 0);
});
test('23. an extra field in the answer still counts', async () => {
  const w = world();
  w.merge(w.author('wes', { olderMerged: 4 }), 1);
  service('extra field');
  const { warnings } = await runOnce(w);
  assert.match(comments(w)[0][2], /already linked, so there's nothing to do/);
  assert.equal(warnings.length, 0);
});

test('24. a dry run lists every qualifying author, past the per-run limit', async () => {
  const w = world();
  for (let i = 0; i < 7; i++) w.merge(w.author(`x${i}`, { olderMerged: 4 }), 10 - i);
  const requests = service(true);
  const { logs } = await runOnce(w, { eventName: 'workflow_dispatch', dryRunInput: 'true' });
  assert.equal(logs.filter((m) => m.startsWith('Dry run: would tell')).length, 7);
  assert.equal(w.writes.length, 0);
  assert.equal(requests.length, 0);
});
test('25. the label already exists: the PR is still labelled, then gets one comment', async () => {
  const w = world({ labelExists: true }); service(true);
  w.merge(w.author('kim', { olderMerged: 4 }), 1);
  await runOnce(w);
  assert.deepEqual(w.writes.map(([k]) => k), ['createLabel exists', 'addLabels', 'createComment']);
});
