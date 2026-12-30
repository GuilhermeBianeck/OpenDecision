import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import {OpenDecision, OpenDecisionHTTPError, OpenDecisionTimeoutError} from "../dist/index.js";

const request = {state: "A charge was duplicated.", question: "Team?", choices: ["billing", "technical"]};

test("routes requests and serializes the documented batch envelope", async () => {
  const calls = [];
  const client = new OpenDecision({baseUrl: "http://127.0.0.1:8042/", fetch: async (url, options) => {
    calls.push({url, options});
    return new Response(JSON.stringify({choice: "billing"}), {status: 200});
  }});
  assert.equal((await client.choose(request)).choice, "billing");
  await client.chooseBatch([request]);
  await client.rank(request);
  await client.boolean({state: "", question: "Ready?"});
  await client.score({state: "", question: "Severity?", levels: ["none", "minor", "major"]});
  await client.ask({state: "", questions: {
    team: {type: "choice", question: "Team?", choices: ["billing", "technical"]},
    urgent: {type: "boolean", statement: "The message is urgent."},
    severity: {type: "score", question: "Severity?", levels: ["none", "major"]},
  }});
  await client.multiLabel({state: "", labels: ["Ready?"]});
  await client.health();
  await client.models();
  assert.deepEqual(calls.map(c => new URL(c.url).pathname), [
    "/v1/decide", "/v1/decide/batch", "/v1/rank", "/v1/boolean", "/v1/score", "/v1/ask",
    "/v1/multi-label", "/health", "/v1/models"
  ]);
  assert.deepEqual(JSON.parse(calls[0].options.body), request);
  const structured = {
    state: {message: "charged twice", order_id: "A-104"},
    question: "Team?",
    choices: ["technical", {label: "billing", description: "payments and refunds", examples: ["charged twice"]}],
  };
  await client.choose(structured);
  assert.deepEqual(JSON.parse(calls.at(-1).options.body), structured);
  assert.deepEqual(JSON.parse(calls[1].options.body), {requests: [request]});
  assert.deepEqual(JSON.parse(calls[4].options.body).levels, ["none", "minor", "major"]);
  assert.deepEqual(Object.keys(JSON.parse(calls[5].options.body).questions), ["team", "urgent", "severity"]);
  assert.equal(calls[7].options.method, "GET");
  assert.equal(calls[7].options.body, undefined);
});

test("retains structured validation errors", async () => {
  const body = {detail: [{msg: "choices must be unique"}]};
  const client = new OpenDecision({fetch: async () => new Response(JSON.stringify(body), {status: 422})});
  await assert.rejects(client.choose(request), error => {
    assert.ok(error instanceof OpenDecisionHTTPError);
    assert.equal(error.status, 422);
    assert.deepEqual(error.body, body);
    return true;
  });
});

test("retains non-JSON proxy errors", async () => {
  const client = new OpenDecision({fetch: async () => new Response("Service busy", {status: 503})});
  await assert.rejects(client.choose(request), error => error instanceof OpenDecisionHTTPError && error.body === "Service busy");
});

test("aborts overdue requests with a typed timeout", async () => {
  const client = new OpenDecision({timeoutMs: 10, fetch: (_url, options) => new Promise((_resolve, reject) => {
    options.signal.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
  })});
  await assert.rejects(client.choose(request), OpenDecisionTimeoutError);
});

test("checks configuration and malformed server responses", async () => {
  assert.throws(() => new OpenDecision({baseUrl: "file:///tmp/socket"}), TypeError);
  assert.throws(() => new OpenDecision({timeoutMs: 0}), TypeError);
  const client = new OpenDecision({fetch: async () => new Response("{broken json")});
  await assert.rejects(client.health(), /invalid JSON/);
});

test("sends the shared systemone request unchanged", async () => {
  const calls = [];
  const reply = {
    model: "m",
    answers: {is_urgent: {type: "noul", noul: 0.9}},
    usage: {input_tokens: 5, processed_input_tokens: 11, output_tokens: 0},
  };
  const client = new OpenDecision({fetch: async (url, options) => {
    calls.push({url, options});
    return new Response(JSON.stringify(reply), {status: 200});
  }});
  const shared = {
    state: "I have been waiting three days.",
    model: "any-name",
    questions: {
      team: {type: "choice", instructions: "Which team?", criteria: {billing: {what: "payments"}, sales: null}},
      frustration: {type: "score", instructions: "How frustrated?", criteria: ["calm", "angry"]},
      is_urgent: {type: "noul", instructions: "It is urgent.", criteria: {true: "a deadline is named"}},
    },
  };
  assert.deepEqual(await client.systemone(shared), reply);
  assert.equal(new URL(calls[0].url).pathname, "/v1/systemone");
  assert.equal(calls[0].options.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].options.body), shared);
});

test("routes OpenAI /v1/decisions requests and parses typed responses and errors", async () => {
  const calls = [];
  const reply = {
    id: "dec_0123456789abcdef01234567",
    object: "decision",
    model: "opendecision/token-overlap-demo",
    answers: [
      {
        id: "is_urgent",
        type: "predicate",
        decision: true,
        probabilities: {true: 0.91, false: 0.09},
        confidence: 0.82,
      },
      {
        id: "team",
        type: "choice",
        decision: "billing",
        probabilities: {billing: 0.85, support: 0.1, triage: 0.05},
        confidence: 0.75,
      },
      {
        id: "severity",
        type: "score",
        score: 1.7,
        level: 2,
        probabilities: {"0": 0.05, "1": 0.2, "2": 0.75},
        confidence: 0.55,
      },
    ],
    usage: {
      input_tokens: 42,
      processed_input_tokens: 42,
      output_tokens: 0,
      total_tokens: 42,
      output_tokens_details: {reasoning_tokens: 0},
    },
  };
  const client = new OpenDecision({
    fetch: async (url, options) => {
      calls.push({url, options});
      return new Response(JSON.stringify(reply), {status: 200});
    },
  });
  const payload = {
    model: "gpt-6-luna",
    input: [
      {type: "input_text", text: "Customer was double-charged on invoice #778."},
      {type: "input_image", image_url: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="},
    ],
    questions: [
      {id: "is_urgent", type: "predicate", statement: "Requires immediate billing review."},
      {
        id: "team",
        type: "choice",
        question: "Which queue?",
        idk_cutoff: 0.75,
        options: [
          {id: "billing", description: "Payments and refunds"},
          {id: "support", description: "General help"},
          {id: "triage", is_fallback: true},
        ],
      },
      {id: "severity", type: "score", question: "Severity?", levels: ["low", "medium", "high"]},
    ],
  };
  const response = await client.decisions(payload);
  assert.deepEqual(response, reply);
  assert.equal(response.object, "decision");
  assert.equal(response.usage.output_tokens, 0);
  assert.equal(response.usage.output_tokens_details.reasoning_tokens, 0);
  assert.equal(new URL(calls[0].url).pathname, "/v1/decisions");
  assert.equal(calls[0].options.method, "POST");
  assert.deepEqual(JSON.parse(calls[0].options.body), payload);

  const errBody = {detail: "image URLs are not fetched"};
  const failing = new OpenDecision({
    fetch: async () => new Response(JSON.stringify(errBody), {status: 422}),
  });
  await assert.rejects(failing.decisions(payload), error => {
    assert.ok(error instanceof OpenDecisionHTTPError);
    assert.equal(error.status, 422);
    assert.deepEqual(error.body, errBody);
    return true;
  });
});

test("serializes named image assets maps across systemone, decisions, and choose", async () => {
  const calls = [];
  const client = new OpenDecision({
    fetch: async (url, options) => {
      calls.push({url, options});
      return new Response(JSON.stringify({ok: true}), {status: 200});
    },
  });
  const pngB64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
  const assets = Object.fromEntries(
    Array.from({length: 8}, (_, i) => [
      `IMG_${i + 1}`,
      {type: "image", format: "png", data_base64: pngB64},
    ]),
  );

  await client.systemone({
    state: {panel_a: "IMG_1", summary: "Compare [IMG_1] through [IMG_8]"},
    model: "lightning_vision",
    assets,
    questions: {
      status: {type: "choice", instructions: "Inspect IMG_1", criteria: {healthy: "ok", degraded: "alert"}},
    },
  });
  await client.decisions({
    model: "lightning_vision",
    input: "Compare [IMG_1] and {{IMG_2}}",
    assets: {
      IMG_1: {type: "image", format: "png", data_base64: pngB64},
      IMG_2: {type: "image", format: "webp", data: pngB64},
    },
    questions: [{id: "same", type: "predicate", statement: "IMG_1 matches IMG_2."}],
  });
  await client.choose({
    state: "Receipt: [IMG_1]",
    question: "Department for IMG_1?",
    choices: ["meals", "travel"],
    assets: {IMG_1: {type: "image", format: "png", data_base64: pngB64}},
  });

  assert.deepEqual(calls.map(c => new URL(c.url).pathname), [
    "/v1/systemone",
    "/v1/decisions",
    "/v1/decide",
  ]);
  assert.equal(Object.keys(JSON.parse(calls[0].options.body).assets).length, 8);
  assert.deepEqual(Object.keys(JSON.parse(calls[1].options.body).assets), ["IMG_1", "IMG_2"]);
  assert.equal(JSON.parse(calls[2].options.body).assets.IMG_1.format, "png");
});

test("serializes truncation, fallback, idk_cutoff, and OpenAIInputAssetBlock contracts", async () => {
  const calls = [];
  const client = new OpenDecision({
    fetch: async (url, options) => {
      calls.push({url, options});
      return new Response(JSON.stringify({ok: true}), {status: 200});
    },
  });
  const pngB64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

  await client.choose({
    state: "Ambiguous ticket",
    question: "Team?",
    choices: ["billing", {label: "triage", is_fallback: true}],
    idk_cutoff: 0.65,
    truncation: "head_tail",
  });
  await client.boolean({state: "Long log", question: "Paid?", truncation: "prefix"});
  await client.score({
    state: "Long log",
    question: "Severity?",
    levels: ["low", "high"],
    truncation: "error",
  });
  await client.ask({
    state: "Long log",
    truncation: "head_tail",
    questions: {
      route: {
        type: "choice",
        question: "Team?",
        choices: ["billing", {label: "unknown", is_fallback: true}],
        idk_cutoff: 0.7,
      },
    },
  });
  await client.multiLabel({state: "Long log", labels: ["urgent"], truncation: "error"});
  await client.systemone({
    state: "Unclear request",
    model: "lightning",
    idk_cutoff: 0.6,
    questions: {
      route: {
        type: "choice",
        instructions: "Pick team",
        criteria: {billing: "payments", other: "fallback"},
        fallback: "other",
        idk_cutoff: 0.75,
      },
    },
  });
  await client.decisions({
    model: "lightning_vision",
    truncation: "head_tail",
    idk_cutoff: 0.55,
    assets: {IMG_1: {type: "image", format: "png", data_base64: pngB64}},
    input: [
      {type: "input_text", text: "Inspect attachment"},
      {type: "asset", asset: "IMG_1"},
    ],
    questions: [{id: "ok", type: "predicate", statement: "Attachment is legible."}],
  });

  assert.equal(JSON.parse(calls[0].options.body).choices[1].is_fallback, true);
  assert.equal(JSON.parse(calls[0].options.body).idk_cutoff, 0.65);
  assert.equal(JSON.parse(calls[0].options.body).truncation, "head_tail");
  assert.equal(JSON.parse(calls[1].options.body).truncation, "prefix");
  assert.equal(JSON.parse(calls[2].options.body).truncation, "error");
  assert.equal(JSON.parse(calls[3].options.body).questions.route.idk_cutoff, 0.7);
  assert.equal(JSON.parse(calls[4].options.body).truncation, "error");
  assert.equal(JSON.parse(calls[5].options.body).idk_cutoff, 0.6);
  assert.equal(JSON.parse(calls[5].options.body).questions.route.fallback, "other");
  assert.deepEqual(JSON.parse(calls[6].options.body).input[1], {type: "asset", asset: "IMG_1"});

  const dts = readFileSync(new URL("../dist/index.d.ts", import.meta.url), "utf8");
  for (const snippet of [
    'export type TruncationMode = "head_tail" | "prefix" | "error";',
    "is_fallback?: boolean;",
    "export interface OpenAIInputAssetBlock",
    "fallback?: string | null;",
  ]) {
    assert.ok(dts.includes(snippet), `missing declaration snippet: ${snippet}`);
  }
});
