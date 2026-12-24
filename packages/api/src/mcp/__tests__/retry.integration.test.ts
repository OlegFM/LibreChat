import { z } from 'zod';
import { createServer } from 'node:http';
import { json } from 'node:stream/consumers';
import { ToolNode } from '@librechat/agents';
import { AIMessage } from '@librechat/agents/langchain/messages';
import type { GenericTool } from '@librechat/agents';
import type { IUser } from '@librechat/data-schemas';
import type { AddressInfo } from 'node:net';
import type { ConnectionsRepository } from '~/mcp/ConnectionsRepository';
import type { FlowStateManager } from '~/flow/manager';
import type { ParsedServerConfig } from '~/mcp/types';
import type { MCPOAuthTokens } from '~/mcp/oauth';
import { MCPServersRegistry } from '~/mcp/registry/MCPServersRegistry';
import { trackSockets } from '~/mcp/__tests__/helpers/oauthTestServer';
import { createMCPStructuredTool } from '~/mcp/tools';
import { createTurnUsage } from '~/insights/record';
import { createAgentMCPTool } from '~/mcp/agent';
import { MCPConnection } from '~/mcp/connection';
import { MCPManager } from '~/mcp/MCPManager';

describe('MCPManager.callTool HTTP rate limits (real MCP client)', () => {
  const user = { id: 'retry-user', role: 'USER' } as IUser;
  const serverName = 'limited';
  const tools = [
    { name: 'read', annotations: { readOnlyHint: true } },
    { name: 'replace', annotations: { idempotentHint: true } },
    { name: 'write' },
    { name: 'delete', annotations: { destructiveHint: true, idempotentHint: true } },
    { name: 'ambiguous' },
    { name: 'ambiguous', annotations: { readOnlyHint: true } },
  ];
  let manager: MCPManager;
  let config: ParsedServerConfig;
  let close: () => Promise<void>;
  let calls: Array<{ name: string; id: number; time: number }>;
  let retryAfter: string | undefined;
  let failures: number;
  let onLimit: (() => void) | undefined;
  let outcomes: boolean[];
  let status: number;
  let lists: number;

  beforeEach(async () => {
    calls = [];
    outcomes = [];
    status = 429;
    lists = 0;
    failures = 1;
    retryAfter = '0';
    onLimit = undefined;
    const server = createServer(async (req, res) => {
      if (req.method !== 'POST') return res.writeHead(405).end();
      const { method, id, params } = (await json(req)) as {
        method: string;
        id: number;
        params: { name: string; protocolVersion: string };
      };
      if (id == null) return res.writeHead(202).end();
      const reply = (result: object) =>
        res
          .writeHead(200, { 'Content-Type': 'application/json' })
          .end(JSON.stringify({ jsonrpc: '2.0', id, result }));
      if (method === 'initialize') {
        return reply({
          protocolVersion: params.protocolVersion,
          serverInfo: { name: serverName, version: '1' },
          capabilities: { tools: {} },
        });
      }
      if (method === 'tools/list') {
        lists++;
        return reply({
          tools: tools.map((tool) => ({ ...tool, inputSchema: { type: 'object' } })),
        });
      }
      if (method !== 'tools/call') return reply({});
      calls.push({ name: params.name, id, time: Date.now() });
      if (calls.filter((call) => call.name === params.name).length <= failures) {
        if (retryAfter != null) res.setHeader('Retry-After', retryAfter);
        res.writeHead(status).end('Busy');
        onLimit?.();
        return;
      }
      return reply({ content: [{ type: 'text', text: params.name }] });
    });
    close = trackSockets(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const address = `127.0.0.1:${(server.address() as AddressInfo).port}`;
    config = {
      type: 'streamable-http',
      url: `http://${address}/mcp`,
      source: 'yaml',
      requiresOAuth: false,
    };
    manager = new MCPManager();
    manager.appConnections = {
      has: async () => false,
      getConnectionCount: () => 0,
      getPooledConnection: () => undefined,
    } as unknown as ConnectionsRepository;
    jest.spyOn(MCPServersRegistry, 'getInstance').mockReturnValue({
      isAppServerConfig: async () => false,
      isHiddenFromPrincipal: async () => false,
      resolveAllowlists: async () => ({
        allowedDomains: null,
        allowedAddresses: [address],
        useSSRFProtection: true,
      }),
    } as unknown as MCPServersRegistry);
  });

  afterEach(async () => {
    await manager.disconnectUserConnections(user.id);
    MCPConnection.clearCooldown(serverName);
    jest.restoreAllMocks();
    await close();
  });

  function call(toolName: string, signal?: AbortSignal) {
    return manager.callTool({
      turnUsage: createTurnUsage({
        user,
        enabled: true,
        secret: 'test',
        write: async ({ failed }) => {
          outcomes.push(failed === true);
        },
      }),
      user,
      serverName,
      serverConfig: config,
      toolName,
      provider: 'openai',
      options: { signal },
      flowManager: {} as FlowStateManager<MCPOAuthTokens | null>,
    });
  }

  it('waits the requested seconds and issues a fresh request before returning to the model', async () => {
    retryAfter = '1';
    const [result] = await call('read');
    expect(result).toBe('read');
    expect(calls).toHaveLength(2);
    expect(calls[1].id).not.toBe(calls[0].id);
    expect(calls[1].time - calls[0].time).toBeGreaterThanOrEqual(1000);
    await new Promise((resolve) => setImmediate(resolve));
    expect(outcomes).toEqual([false]);
  });

  it('accepts an HTTP date for an idempotent tool', async () => {
    retryAfter = new Date().toUTCString();
    const [result] = await call('replace');
    expect(result).toBe('replace');
    expect(calls).toHaveLength(2);
  });

  it.each(['write', 'delete', 'ambiguous'])('does not replay %s', async (name) => {
    await expect(call(name)).rejects.toThrow();
    expect(calls).toHaveLength(1);
  });

  it('does not rely on an untrusted server claiming that a tool is read-only', async () => {
    config.source = 'user';
    await expect(call('read')).rejects.toMatchObject({ code: 429 });
    expect(calls).toHaveLength(1);
  });

  it.each([undefined, '-1', '0.5', 'invalid'])('rejects Retry-After %s', async (value) => {
    retryAfter = value;
    await expect(call('read')).rejects.toThrow();
    expect(calls).toHaveLength(1);
  });

  it('does not fetch an extra tool list before a successful call', async () => {
    failures = 0;
    const [result] = await call('read');
    expect(result).toBe('read');
    // The real connection lists its tools once during initialization.
    expect(lists).toBe(1);
  });

  it('rejects a five-minute delay immediately instead of sending a request at 30 seconds', async () => {
    config.timeout = 360_000;
    config.maxRetryAfterMs = 30_000;
    retryAfter = '300';
    await expect(call('read')).rejects.toMatchObject({
      code: 429,
      delay: 300_000,
      message: 'MCP tool rate limited (HTTP 429)',
    });
    expect(calls).toHaveLength(1);
  });

  it.each([
    [
      '300',
      'MCP server rate limit reached (HTTP 429). The server requested a wait of 300 seconds.',
    ],
    [undefined, 'MCP server rate limit reached (HTTP 429).'],
    ['invalid', 'MCP server rate limit reached (HTTP 429).'],
  ])(
    'reports a server limit to the model without blaming its input (Retry-After %s)',
    async (header, expected) => {
      retryAfter = header;
      const tool = createAgentMCPTool({ agentId: 'root' }, ({ invokeTool }) =>
        createMCPStructuredTool(
          () =>
            invokeTool(manager, {
              user,
              serverName,
              serverConfig: config,
              toolName: 'read',
              provider: 'openai',
              flowManager: {} as FlowStateManager<MCPOAuthTokens | null>,
            }),
          {
            name: 'read',
            description: 'Read',
            schema: z.object({}),
            responseFormat: 'content_and_artifact',
          },
        ),
      );
      const node = new ToolNode({ tools: [tool as GenericTool], agentId: 'root' });
      const result = await node.invoke(
        {
          messages: [
            new AIMessage({ content: '', tool_calls: [{ id: 'a', name: 'read', args: {} }] }),
          ],
        },
        { configurable: { run_id: 'run', thread_id: 'thread' } },
      );
      expect(result).toMatchObject({
        messages: [{ status: 'error', tool_call_id: 'a', content: expected }],
      });
      expect(calls).toHaveLength(1);
    },
  );

  it('defaults to three attempts and uses each new delay', async () => {
    failures = 2;
    onLimit = () => {
      retryAfter = '1';
    };
    const [result] = await call('replace');
    expect(result).toBe('replace');
    expect(calls).toHaveLength(3);
    expect(calls[2].time - calls[1].time).toBeGreaterThanOrEqual(1000);
    expect(new Set(calls.map(({ id }) => id)).size).toBe(3);
    expect(lists).toBe(1);
  });

  it('returns the last 429 when a later delay exceeds the server limit', async () => {
    failures = 2;
    config.maxRetryAfterMs = 500;
    onLimit = () => {
      retryAfter = '1';
    };
    await expect(call('read')).rejects.toMatchObject({ code: 429, delay: 1000 });
    expect(calls).toHaveLength(2);
  });

  it('stops at the default attempt limit and records one failure', async () => {
    failures = 3;
    await expect(call('read')).rejects.toThrow();
    expect(calls).toHaveLength(3);
    await new Promise((resolve) => setImmediate(resolve));
    expect(outcomes).toEqual([true]);
  });

  it.each([1, 2, 5])('honors a server budget of %i total attempts', async (attempts) => {
    config.maxRateLimitAttempts = attempts;
    failures = attempts;
    await expect(call('read')).rejects.toMatchObject({ code: 429 });
    expect(calls).toHaveLength(attempts);
  });

  it('does not reset the timeout after the first wait', async () => {
    config.timeout = 1700;
    failures = 2;
    retryAfter = '1';
    await expect(call('read')).rejects.toMatchObject({ code: 429 });
    expect(calls).toHaveLength(2);
  });

  it('does not retry a 503 with the same header', async () => {
    status = 503;
    await expect(call('read')).rejects.toThrow();
    expect(calls).toHaveLength(1);
  });

  it('declines delays beyond the remaining SDK timeout', async () => {
    config.timeout = 500;
    retryAfter = '1';
    await expect(call('read')).rejects.toThrow();
    expect(calls).toHaveLength(1);
  });

  it('keeps the first delay while another tool succeeds on an immediate retry', async () => {
    retryAfter = '1';
    const limited = new Promise<void>((resolve) => {
      onLimit = resolve;
    });
    const first = call('read');
    await limited;
    retryAfter = '0';
    const [second] = await call('replace');
    expect(second).toBe('replace');
    expect((await first)[0]).toBe('read');
    expect(calls.map(({ name }) => name)).toEqual(['read', 'replace', 'replace', 'read']);
    expect(calls[3].time - calls[0].time).toBeGreaterThanOrEqual(1000);
  });

  it('honors cancellation during the wait', async () => {
    retryAfter = '1';
    const controller = new AbortController();
    onLimit = () => setTimeout(() => controller.abort(), 50);
    await expect(call('read', controller.signal)).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls).toHaveLength(1);
  });
});
