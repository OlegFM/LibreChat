import { setTimeout as wait } from 'node:timers/promises';
import { DEFAULT_REQUEST_TIMEOUT_MSEC } from '@modelcontextprotocol/sdk/shared/protocol.js';
import type { RequestOptions } from '@modelcontextprotocol/sdk/shared/protocol.js';
import type { MCPOptions } from './types';

/** The SDK forwards a fetch rejection to its caller but drops headers from HTTP errors. */
export class ToolRateLimitError extends Error {
  readonly code = 429;

  constructor(readonly delay?: number) {
    super('MCP tool rate limited (HTTP 429)');
  }

  get toolMessage(): string {
    const message = 'MCP server rate limit reached (HTTP 429).';
    if (!this.delay) return message;
    const seconds = Math.ceil(this.delay / 1000);
    return `${message} The server requested a wait of ${seconds} ${seconds === 1 ? 'second' : 'seconds'}.`;
  }
}

export function retryDelay(value: string | null): number | undefined {
  if (!value) return;
  if (/^\d+$/.test(value)) {
    const delay = Number(value) * 1000;
    return Number.isSafeInteger(delay) ? delay : undefined;
  }
  // Date.parse also accepts signed and fractional numbers as calendar dates.
  const date = Date.parse(value);
  if (Number.isFinite(date) && new Date(date).toUTCString() === value) {
    return Math.max(0, date - Date.now());
  }
}

export async function retryTool<T>(
  request: (remaining?: number) => Promise<T>,
  { maxRateLimitAttempts = 3, maxRetryAfterMs = 30_000 }: MCPOptions,
  options: RequestOptions,
  authorize: () => Promise<void>,
  stillCurrent: () => boolean,
): Promise<T> {
  const timeout = options.timeout ?? DEFAULT_REQUEST_TIMEOUT_MSEC;
  const deadline = Date.now() + Math.min(timeout, options.maxTotalTimeout ?? timeout);
  let remaining: number | undefined;
  for (let attempt = 1; ; attempt++) {
    try {
      return await request(remaining);
    } catch (error) {
      if (
        !(error instanceof ToolRateLimitError) ||
        error.delay == null ||
        attempt >= maxRateLimitAttempts ||
        error.delay > maxRetryAfterMs ||
        error.delay >= deadline - Date.now() ||
        !stillCurrent()
      ) {
        throw error;
      }
      await wait(error.delay, undefined, { signal: options.signal });
      if (Date.now() >= deadline || !stillCurrent()) throw error;
      await authorize();
      options.signal?.throwIfAborted();
      remaining = deadline - Date.now();
      if (remaining <= 0 || !stillCurrent()) throw error;
    }
  }
}
