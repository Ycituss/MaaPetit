import { describe, expect, it } from 'vitest';

import {
  formatLocalDateTime,
  formatLogArg,
  formatLogLine,
  redactSensitiveText,
} from '../src/utils/logFormatter';

describe('Error serialization', () => {
  it('keeps name, message, stack and custom enumerable properties', () => {
    const error = Object.assign(new Error('boom'), { requestId: 'req-1' });
    error.name = 'CustomError';
    const output = formatLogArg(error);

    expect(output).toContain('CustomError: boom');
    expect(output).toContain(error.stack ?? '');
    expect(output).toContain('requestId: req-1');
  });

  it('expands a cause chain and marks circular causes', () => {
    const root = new Error('root cause');
    const outer = new Error('outer');
    Object.defineProperty(outer, 'cause', { value: root, enumerable: false });
    expect(formatLogArg(outer)).toContain('Caused by: Error: root cause');

    const self = new Error('self');
    Object.defineProperty(self, 'cause', { value: self, enumerable: false });
    expect(formatLogArg(self)).toContain('Caused by: [Circular]');
  });

  it('lists AggregateError children', () => {
    const aggregate = new AggregateError([new Error('first'), new Error('second')], 'many');
    const output = formatLogArg(aggregate);

    expect(output).toContain('AggregateError: many');
    expect(output).toContain('Errors: [Error: first');
    expect(output).toContain('Error: second');
  });

  it('truncates deep structures with [MaxDepth]', () => {
    let nested: Record<string, unknown> = { leaf: true };
    for (let index = 0; index < 10; index += 1) nested = { nested };
    expect(formatLogArg(nested)).toContain('[MaxDepth]');
  });
});

describe('complex object serialization', () => {
  it('marks circular references but expands shared non-circular ones', () => {
    const circular: Record<string, unknown> = { name: 'loop' };
    circular.self = circular;
    expect(formatLogArg(circular)).toContain('self: [Circular]');

    const shared = { value: 1 };
    const output = formatLogArg({ left: shared, right: shared });
    expect(output.match(/\{ value: 1 \}/g)).toHaveLength(2);
  });

  it('formats primitives and built-ins without throwing', () => {
    expect(formatLogArg(10n)).toBe('10n');
    expect(formatLogArg(Symbol('tag'))).toBe('Symbol(tag)');
    expect(formatLogArg(function named() {})).toBe('[Function: named]');
    expect(formatLogArg(new Date('2026-12-10T00:00:00Z'))).toBe('2026-12-10T00:00:00.000Z');
    expect(formatLogArg(new Date('invalid'))).toBe('Invalid Date');
    expect(formatLogArg(/ab+c/gi)).toBe('/ab+c/gi');
    expect(formatLogArg(new Map([['a', 1]]))).toBe('Map(1) { a => 1 }');
    expect(formatLogArg(new Set([1, 2]))).toBe('Set(2) { 1, 2 }');
    expect(formatLogArg(null)).toBe('null');
    expect(formatLogArg(undefined)).toBe('undefined');
  });

  it('isolates throwing getters from the rest of the object', () => {
    const value = { safe: 1 } as Record<string, unknown>;
    Object.defineProperty(value, 'bad', {
      enumerable: true,
      get() {
        throw new Error('getter boom');
      },
    });

    const output = formatLogArg(value);
    expect(output).toContain('safe: 1');
    expect(output).toContain('bad: [Thrown: getter boom]');
  });

  it('falls back safely when toJSON throws', () => {
    const value = {
      toJSON() {
        throw new Error('json boom');
      },
    };
    expect(formatLogArg(value)).toBe('[Unserializable Object: json boom]');
  });

  it('never throws for hostile coercion objects', () => {
    const value = {
      [Symbol.toPrimitive]() {
        throw new Error('primitive boom');
      },
    };
    expect(() => formatLogArg(value)).not.toThrow();
  });

  it('truncates oversized strings with a length note', () => {
    const output = formatLogArg('x'.repeat(9000));
    expect(output).toContain('truncated, 9000 chars');
    expect(output.length).toBeLessThan(8300);
  });
});

describe('conservative redaction', () => {
  it('redacts sensitive object keys by name', () => {
    const output = formatLogArg({
      password: 'hunter2',
      apiKey: 'key-123',
      githubPat: 'ghp_abcdefghijklmnopqrstuvwxyz',
      cdkEncrypted: 'enc-value',
      appSecret: 'qq-secret',
      sendKey: 'scx-475415-AbCdEfGhIjKlMnOpQrStUvWx',
      userOpenid: 'openid-value',
      runResultWebhook: 'https://hooks.example/secret',
    });

    expect(output).not.toContain('hunter2');
    expect(output).not.toContain('key-123');
    expect(output).not.toContain('ghp_abcdefghijklmnopqrstuvwxyz');
    expect(output).not.toContain('enc-value');
    expect(output).not.toContain('qq-secret');
    expect(output).not.toContain('AbCdEfGhIjKlMnOpQrStUvWx');
    expect(output).not.toContain('openid-value');
    expect(output).not.toContain('hooks.example');
    expect(output.match(/\*\*\*/g)?.length).toBeGreaterThanOrEqual(8);
  });

  it('redacts known credential patterns in free text', () => {
    expect(redactSensitiveText('Authorization: Bearer abc.def.ghi')).toBe(
      'Authorization: Bearer ***',
    );
    expect(redactSensitiveText('https://alice:pa55@example.com/path')).toBe(
      'https://***@example.com/path',
    );
    expect(redactSensitiveText('token ghp_abcdefghijklmnopqrstuvwxyz')).not.toContain('ghp_');
    expect(redactSensitiveText('token github_pat_abcdefghijklmnopqrstuvwxyz')).not.toContain(
      'github_pat_',
    );
    expect(redactSensitiveText('sk-abcdefghijklmnopqrstuvwxyz')).not.toContain('sk-abcdef');
    expect(redactSensitiveText('SendKey scx-475415-AbCdEfGhIjKlMnOpQrStUvWx')).toBe('SendKey ***');
    expect(redactSensitiveText('value SCX-535273-Ab3Ab3Ab3Ab3Ab3Ab3Ab3Ab3')).toBe('value ***');
    expect(redactSensitiveText('sendKey=scx-475415-AbCdEfGhIjKlMnOpQrStUvWx')).toBe('sendKey=***');
    expect(redactSensitiveText('https://475415.max.ft07.com/v1/send')).toBe('https://***/v1/send');
    expect(redactSensitiveText('错误_scx-475415-AbCdEfGhIjKlMnOpQrStUvWx_来自日志 client_475415.max.ft07.com_1')).toBe('错误_***_来自日志 client_***_1');
    expect(redactSensitiveText('doc.max.ft07.com 475415')).toBe('doc.max.ft07.com 475415');
    expect(redactSensitiveText('password=hunter2')).toBe('password=***');
    expect(redactSensitiveText('"secret": "hunter2"')).toBe('"secret": ***');
    expect(redactSensitiveText('socks5://alice:pa55@proxy:1080')).toBe(
      'socks5://***@proxy:1080',
    );
    expect(redactSensitiveText('socks5h://alice:pa55@proxy:1080')).toBe(
      'socks5h://***@proxy:1080',
    );
    expect(redactSensitiveText('Authorization: Basic dXNlcjpwYXNz')).toBe(
      'Authorization: Basic ***',
    );
    expect(
      redactSensitiveText('Authorization: Digest username="Mufasa", realm="test"'),
    ).toBe('Authorization: Digest ***');
  });

  it('redacts credentials in getter and toJSON error messages', () => {
    const getter = { safe: 1 } as Record<string, unknown>;
    Object.defineProperty(getter, 'bad', {
      enumerable: true,
      get() {
        throw new Error('password=hunter2');
      },
    });
    const getterOutput = formatLogArg(getter);
    expect(getterOutput).toContain('[Thrown: password=***]');
    expect(getterOutput).not.toContain('hunter2');

    const toJson = {
      toJSON() {
        throw new Error('token ghp_abcdefghijklmnopqrstuvwxyz');
      },
    };
    const toJsonOutput = formatLogArg(toJson);
    expect(toJsonOutput).not.toContain('ghp_');
  });

  it('masks Telegram bot paths, standalone tokens and chat fields', () => {
    const token = '123456:synthetic-test-token-only';
    const message = 'https://api.telegram.org/bot' + token + '/sendMessage ' + token;
    expect(redactSensitiveText(message)).not.toContain('synthetic');
    expect(redactSensitiveText('chat_id=-1234 messageThreadId=987 botToken=broken')).toBe('chat_id=*** messageThreadId=*** botToken=***');
  });

  it('masks Bark device keys and api.day.app key paths', () => {
    const key = 'SyntheticBarkDeviceKey22';
    expect(redactSensitiveText('https://api.day.app/' + key + '/title')).not.toContain(key);
    expect(redactSensitiveText('device_key=' + key + ' deviceKey=' + key)).toBe('device_key=*** deviceKey=***');
    expect(formatLogArg({ deviceKey: key, level: 'timeSensitive' })).toBe('{ deviceKey: ***, level: timeSensitive }');
  });

  it('does not mangle ordinary paths, UUIDs, hashes or task names', () => {
    const ordinary =
      'C:/Users/alice/Obsyc/tasks/daily/UUID-1234-5678-90ab-cdef-1234567890ab/task.json sha256:9f86d081884c7d659a2feaa0c55ad015';
    expect(redactSensitiveText(ordinary)).toBe(ordinary);
    expect(redactSensitiveText('compat=true, tokenizer=on')).toBe('compat=true, tokenizer=on');
  });

  it('redacts credentials embedded in Error messages', () => {
    const output = formatLogArg(new Error('request failed password=hunter2'));
    expect(output).not.toContain('hunter2');
    expect(output).toContain('password=***');
  });
});

describe('line assembly', () => {
  it('formats local timestamps and log lines', () => {
    const date = new Date(2026, 11, 10, 9, 8, 7);
    expect(formatLocalDateTime(date, 'date')).toBe('2026-12-10');
    expect(formatLocalDateTime(date, 'time')).toBe('09:08:07');
    expect(formatLocalDateTime(date)).toBe('2026-12-10 09:08:07');
    expect(formatLogLine(date, 'info', 'App', ['hello', 1])).toBe(
      '2026-12-10 09:08:07 INFO  [App] hello 1',
    );
    expect(formatLogLine(date, 'warn', undefined, ['root'])).toBe(
      '2026-12-10 09:08:07 WARN  root',
    );
  });
});
