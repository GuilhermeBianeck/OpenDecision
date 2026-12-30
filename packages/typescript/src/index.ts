/** Context to decide about: text, a record with named fields, or a list of texts. */
export type StateValue = string | Record<string, unknown> | string[];

/** State truncation policy when a tokenized prompt exceeds the backend's `max_length`. */
export type TruncationMode = "head_tail" | "prefix" | "error";

/** Supported inline image formats in a named `assets` reference map. */
export type ImageAssetFormat = "png" | "jpg" | "jpeg" | "webp" | "gif";

/** Named inline base64 image entry in a request's `assets` map. Remote URLs are rejected offline. */
export interface ImageAsset {
  type: "image";
  format?: ImageAssetFormat;
  data_base64?: string;
  data?: string;
  url?: string;
}

/** A candidate with optional text that separates it from its neighbours. Results key by label. */
export interface ChoiceOption {
  label: string;
  description?: string | null;
  not_for?: string | null;
  examples?: string[] | null;
  is_fallback?: boolean;
}

/** A finite-choice request, evaluated locally by a resident HTTP server. */
export interface DecisionRequest {
  state: StateValue;
  question: string;
  choices: (string | ChoiceOption)[];
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  idk_cutoff?: number | null;
  include_raw_scores?: boolean;
  truncation?: TruncationMode | null;
  images?: string[];
  assets?: Record<string, ImageAsset>;
}

export interface DecisionResult {
  type: "choice";
  choice: string | null;
  /** Calibrated values when a profile is loaded; normalized scores otherwise. */
  probabilities: Record<string, number>;
  normalized_probabilities: Record<string, number>;
  calibrated_probabilities: Record<string, number> | null;
  /** Margin between the top two probabilities, not correctness probability. */
  confidence: number;
  top_probability: number;
  abstained: boolean;
  raw_scores: Record<string, number> | null;
  latency_ms: number;
  backend: string;
  model: string;
  metadata: Record<string, unknown>;
}

export interface BooleanRequest {
  state: StateValue;
  /** Read as a statement about the state. */
  question: string;
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  /** Abstain when the state neither supports nor contradicts the statement; NLI backends only. */
  unsupported_threshold?: number | null;
  truncation?: TruncationMode | null;
  images?: string[];
  assets?: Record<string, ImageAsset>;
}

export interface BooleanResult {
  type: "boolean";
  value: boolean | null;
  /** Yes probability, even when abstained. */
  probability: number;
  /** p(state settles neither way) under statement scoring; null for binary choice. */
  unsupported: number | null;
  method: "statement" | "binary_choice";
  decision: DecisionResult;
}

/** Rate the state on ordered rubric levels, lowest first. */
export interface ScoreRequest {
  state: StateValue;
  question: string;
  levels: string[];
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  include_raw_scores?: boolean;
  truncation?: TruncationMode | null;
}

export interface ScoreResult {
  type: "score";
  /** Probability-weighted level index; may fall between two levels. */
  score: number;
  /** Most probable level index, or null when abstained. */
  level: number | null;
  /** Keyed by level index as a string, in rubric order. */
  probabilities: Record<string, number>;
  legend: Record<string, string>;
  confidence: number;
  abstained: boolean;
  decision: DecisionResult;
}

export interface ChoiceQuestion {
  type: "choice";
  question: string;
  choices: (string | ChoiceOption)[];
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  idk_cutoff?: number | null;
  include_raw_scores?: boolean;
}

export interface BooleanQuestion {
  type: "boolean";
  statement: string;
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  unsupported_threshold?: number | null;
}

export interface ScoreQuestion {
  type: "score";
  question: string;
  levels: string[];
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  include_raw_scores?: boolean;
}

export type Question = ChoiceQuestion | BooleanQuestion | ScoreQuestion;

/** Independent typed questions about one state, keyed by your own ids (at most 128). */
export interface AskRequest {
  state: StateValue;
  questions: Record<string, Question>;
  truncation?: TruncationMode | null;
  images?: string[];
  assets?: Record<string, ImageAsset>;
}

/** Discriminated on `type`, matching the question that produced it. */
export type Answer = DecisionResult | BooleanResult | ScoreResult;

export interface RankedChoice {
  choice: string;
  probability: number;
  raw_score: number | null;
}

export interface RankingResult {
  type: "ranking";
  ranking: RankedChoice[];
  decision: DecisionResult;
}

export interface MultiLabelRequest {
  state: StateValue;
  labels: string[];
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  unsupported_threshold?: number | null;
  truncation?: TruncationMode | null;
}

/** Any JSON value: instructions and criteria may be text, a record or a list. */
export type JsonValue = string | number | boolean | null | JsonValue[] | {[key: string]: JsonValue};

/** Shared format: pick one option. Keys are option names; values describe them. */
export interface SystemOneChoice {
  type: "choice";
  instructions: JsonValue;
  /** 2 to 255 options. */
  criteria: Record<string, JsonValue>;
  fallback?: string | null;
  idk_cutoff?: number | null;
}

/** Shared format: rate on 2 to 10 ordered levels, lowest first. */
export interface SystemOneScore {
  type: "score";
  instructions: JsonValue;
  criteria: JsonValue[];
}

/** Shared format: a statement about the state, answered with p(true). */
export interface SystemOneNoul {
  type: "noul";
  instructions: JsonValue;
  /** Optional definitions of what counts as true and as false. */
  criteria?: {true?: JsonValue; false?: JsonValue} | null;
}

/** Experimental, vision backends only: where the named thing is in the request's one image. */
export interface SystemOneBox {
  type: "box";
  instructions: JsonValue;
}

export type SystemOneQuestion = SystemOneChoice | SystemOneScore | SystemOneNoul | SystemOneBox;

/** The shared `/v1/systemone` request. `model` is accepted as given. */
export interface SystemOneRequest {
  state: StateValue;
  model: string;
  questions: Record<string, SystemOneQuestion>;
  idk_cutoff?: number | null;
  /** Up to eight images as base64 data URIs or image parts; images may also sit inside `state`. */
  images?: JsonValue[];
  /** Named inline base64 image assets referenced across `state` and `questions`, deduplicated up to eight images. */
  assets?: Record<string, ImageAsset>;
}

export interface SystemOneChoiceAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface SystemOneScoreAnswer {
  type: "score";
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface SystemOneNoulAnswer {
  type: "noul";
  /** Probability that the statement is true. */
  noul: number;
}

export interface SystemOneBoxAnswer {
  type: "box";
  /** [left, top, right, bottom] as fractions of the image; null when no box was found. */
  box: [number, number, number, number] | null;
  /** The same box in the original image's pixels. */
  pixels: [number, number, number, number] | null;
}

export type SystemOneAnswer =
  | SystemOneChoiceAnswer
  | SystemOneScoreAnswer
  | SystemOneNoulAnswer
  | SystemOneBoxAnswer;

export interface SystemOneResponse {
  /** The checkpoint that answered, not the requested name. */
  model: string;
  answers: Record<string, SystemOneAnswer>;
  /** output_tokens is 0 except for box answers, which are generated. */
  usage: {input_tokens: number; processed_input_tokens?: number; output_tokens: number};
}

/** Text content block inside an OpenAI `/v1/decisions` `input` array. */
export interface OpenAIInputTextBlock {
  type: "input_text" | "text";
  text: string;
}

/** Inline base64 image block inside an OpenAI `/v1/decisions` `input` array. Remote URLs are rejected offline. */
export interface OpenAIInputImageBlock {
  type: "input_image" | "image_url";
  image_url: string | {url: string; detail?: "auto" | "low" | "high" | "original" | null};
  detail?: "auto" | "low" | "high" | "original" | null;
}

/** Named image asset reference block inside an OpenAI `/v1/decisions` `input` array. */
export interface OpenAIInputAssetBlock {
  type: "asset" | "image_asset";
  asset?: string;
  ref?: string;
  name?: string;
  id?: string;
  asset_id?: string;
}

export type OpenAIInputContentBlock =
  | OpenAIInputTextBlock
  | OpenAIInputImageBlock
  | OpenAIInputAssetBlock;

export interface OpenAIInputMessage {
  role: "user" | "system" | "developer";
  type?: "message";
  content: string | OpenAIInputContentBlock[];
}

export type OpenAIDecisionsInput =
  | string
  | Record<string, unknown>
  | OpenAIInputContentBlock[]
  | OpenAIInputMessage[]
  | JsonValue[];

/** OpenAI `/v1/decisions` yes/no statement question (`predicate`). */
export interface PredicateQuestion {
  id?: string;
  name?: string;
  type: "predicate" | "boolean";
  statement?: JsonValue;
  prompt?: JsonValue;
  question?: JsonValue;
  instructions?: JsonValue;
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
  unsupported_threshold?: number | null;
}

/** Structured option entry inside an OpenAI `/v1/decisions` `choice` question. */
export interface OpenAIChoiceOption {
  id?: string;
  label?: string;
  value?: string;
  description?: JsonValue;
  not_for?: string | null;
  examples?: string[] | null;
  is_fallback?: boolean;
  fallback?: boolean;
}

/** OpenAI `/v1/decisions` finite-choice question (2 to 255 options). */
export interface OpenAIChoiceQuestion {
  id?: string;
  name?: string;
  type: "choice";
  question?: JsonValue;
  prompt?: JsonValue;
  instructions?: JsonValue;
  options?: (string | OpenAIChoiceOption)[];
  choices?: (string | OpenAIChoiceOption)[];
  fallback?: string | null;
  idk_cutoff?: number | null;
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
}

export interface OpenAIScoreLevel {
  label?: string;
  id?: string;
  description?: JsonValue;
}

export interface OpenAIScoreRange {
  min: number;
  max: number;
  descriptions?: Record<string, JsonValue> | JsonValue[];
}

/** OpenAI `/v1/decisions` ordered rubric question (2 to 10 levels). */
export interface OpenAIScoreQuestion {
  id?: string;
  name?: string;
  type: "score";
  question?: JsonValue;
  prompt?: JsonValue;
  instructions?: JsonValue;
  levels?:
    | (string | OpenAIScoreLevel | JsonValue)[]
    | OpenAIScoreRange
    | Record<string, JsonValue>;
  rubric?:
    | (string | OpenAIScoreLevel | JsonValue)[]
    | OpenAIScoreRange
    | Record<string, JsonValue>;
  abstain_threshold?: number | null;
  margin_threshold?: number | null;
}

export type OpenAIDecisionsQuestion =
  | PredicateQuestion
  | OpenAIChoiceQuestion
  | OpenAIScoreQuestion;

/** OpenAI `/v1/decisions` request payload. `model` is accepted as given locally. */
export interface OpenAIDecisionsRequest {
  model: string;
  input: OpenAIDecisionsInput;
  questions: OpenAIDecisionsQuestion[] | Record<string, OpenAIDecisionsQuestion>;
  assets?: Record<string, ImageAsset>;
  safety_identifier?: string | null;
  idk_cutoff?: number | null;
  truncation?: TruncationMode | null;
}

export interface PredicateAnswer {
  id: string;
  type: "predicate";
  decision: boolean | null;
  probabilities: {true: number; false: number};
  confidence: number;
}

export interface OpenAIChoiceAnswer {
  id: string;
  type: "choice";
  decision: string | null;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface OpenAIScoreAnswer {
  id: string;
  type: "score";
  score: number;
  level: number | null;
  probabilities: Record<string, number>;
  confidence: number;
}

export type OpenAIDecisionsAnswer =
  | PredicateAnswer
  | OpenAIChoiceAnswer
  | OpenAIScoreAnswer;

export interface OpenAIDecisionsUsage {
  input_tokens: number;
  processed_input_tokens: number;
  output_tokens: 0;
  total_tokens: number;
  output_tokens_details: {
    reasoning_tokens: 0;
  };
}

export interface OpenAIDecisionsResponse {
  id: string;
  object: "decision";
  /** The checkpoint that answered, not necessarily the requested name. */
  model: string;
  answers: OpenAIDecisionsAnswer[];
  usage: OpenAIDecisionsUsage;
}

export interface ModelInfo {
  name: string;
  model_id: string;
  revision: string;
  license: string;
  family: string;
  parameters: number | string | null;
  weights_bytes: number | null;
  description: string;
}

export interface HealthResult {
  status: "ok";
  model: string;
  inference: "local";
  telemetry: false;
  /** Whether booleans are scored as statements (entailment vs contradiction). */
  supports_statements: boolean;
}

export interface ClientOptions {
  /** Defaults to the loopback server. No API key is needed. */
  baseUrl?: string;
  /** Per-request timeout, including reading the response body. Default 30 s. */
  timeoutMs?: number;
  /** Optional fetch implementation for embedding and testing. */
  fetch?: typeof globalThis.fetch;
}

export class OpenDecisionHTTPError extends Error {
  readonly status: number;
  readonly body: unknown;
  constructor(status: number, body: unknown) {
    super(`OpenDecision HTTP request failed (${status})`);
    this.name = "OpenDecisionHTTPError";
    this.status = status;
    this.body = body;
  }
}

export class OpenDecisionTimeoutError extends Error {
  constructor(readonly timeoutMs: number) {
    super(`OpenDecision request timed out after ${timeoutMs} ms`);
    this.name = "OpenDecisionTimeoutError";
  }
}

/** Dependency-free, typed HTTP client. This does not load models in the browser. */
export class OpenDecision {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof globalThis.fetch;

  constructor(options: ClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://127.0.0.1:8042").replace(/\/+$/, "");
    const url = new URL(this.baseUrl);
    if (!["http:", "https:"].includes(url.protocol)) {
      throw new TypeError("baseUrl must be an HTTP or HTTPS URL");
    }
    this.timeoutMs = options.timeoutMs ?? 30_000;
    if (!Number.isFinite(this.timeoutMs) || this.timeoutMs <= 0) {
      throw new TypeError("timeoutMs must be a finite positive number");
    }
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
  }

  private async request<T>(path: string, body?: unknown): Promise<T> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: body === undefined ? "GET" : "POST",
        headers: body === undefined ? {Accept: "application/json"} : {
          Accept: "application/json", "Content-Type": "application/json"
        },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: controller.signal,
      });
      const text = await response.text();
      let data: unknown;
      try {
        data = text ? JSON.parse(text) : null;
      } catch {
        if (!response.ok) throw new OpenDecisionHTTPError(response.status, text);
        throw new Error("OpenDecision server returned invalid JSON");
      }
      if (!response.ok) throw new OpenDecisionHTTPError(response.status, data);
      return data as T;
    } catch (error) {
      if (controller.signal.aborted) throw new OpenDecisionTimeoutError(this.timeoutMs);
      throw error;
    } finally {
      clearTimeout(timer);
    }
  }

  health(): Promise<HealthResult> {
    return this.request("/health");
  }
  models(): Promise<{models: ModelInfo[]; active_model: string}> {
    return this.request("/v1/models");
  }
  choose(request: DecisionRequest): Promise<DecisionResult> {
    return this.request("/v1/decide", request);
  }
  chooseBatch(requests: DecisionRequest[]): Promise<DecisionResult[]> {
    return this.request("/v1/decide/batch", {requests});
  }
  rank(request: DecisionRequest): Promise<RankingResult> {
    return this.request("/v1/rank", request);
  }
  boolean(request: BooleanRequest): Promise<BooleanResult> {
    return this.request("/v1/boolean", request);
  }
  score(request: ScoreRequest): Promise<ScoreResult> {
    return this.request("/v1/score", request);
  }
  ask(request: AskRequest): Promise<Record<string, Answer>> {
    return this.request("/v1/ask", request);
  }
  multiLabel(request: MultiLabelRequest): Promise<Record<string, BooleanResult>> {
    return this.request("/v1/multi-label", request);
  }
  /** The shared decision format, as other runtimes and SDKs send it. */
  systemone(request: SystemOneRequest): Promise<SystemOneResponse> {
    return this.request("/v1/systemone", request);
  }
  /** OpenAI `/v1/decisions` wire format, evaluated locally in one pass. */
  decisions(request: OpenAIDecisionsRequest): Promise<OpenAIDecisionsResponse> {
    return this.request("/v1/decisions", request);
  }
}
