from base64 import b64decode
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

import acp_openai_proxy as proxy
import warm_session

FAKE = r'''
import json, sys

if '--print-auth' in sys.argv:
    print(json.dumps({'Authorization': 'Bearer vibe'}))
    sys.exit()

def send(**fields):
    print(json.dumps({'jsonrpc': '2.0', **fields}), flush=True)

def update(kind, content):
    send(method='session/update', params={'sessionId': 's', 'update': {'sessionUpdate': kind, 'content': content}})

def say_hello():
    for text in ('he', 'llo'):
        update('agent_message_chunk', {'type': 'text', 'text': text})

def options(current):
    return [{'id': 'model', 'category': 'model', 'currentValue': current, 'options': [{'value': 'm1'}, {'value': 'm2'}]}]

for line in sys.stdin:
    request = json.loads(line)
    method, params = request['method'], request['params']
    result = {}
    if method == 'session/new':
        result = {'sessionId': 's', 'configOptions': options('m1')}
    elif method == 'session/set_config_option':
        result = {'configOptions': options(params['value'])}
    elif method == '_hermes/v1/complete':
        rows = params['messages']
        if rows[-1].get('content') == 'fail':
            send(id=request['id'], error={'code': -32600, 'message': 'boom'})
            continue
        if params['stream']:
            say_hello()
        earlier = [row.get('reasoning_content') for row in rows if row['role'] == 'assistant']
        message = {'content': 'hello', 'reasoning_content': (earlier or [None])[-1] or 'think'}
        if params['tools']:
            message['tool_calls'] = [{'id': 'c1', 'function': {'name': 'f', 'arguments': '{}'}}]
        result = {'message': message, 'model': params['model'], 'finishReason': 'stop',
                  'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'cached_tokens': 1}}
    elif method == 'session/prompt':
        update('tool_call', [{'type': 'content'}])
        say_hello()
        result = {'stopReason': 'end_turn', 'usage': {'inputTokens': 5, 'outputTokens': 2}}
    send(id=request['id'], result=result)
'''
CMD = [sys.executable, '-c', FAKE]
FAKE_PLUGIN = r'''
import json
from types import SimpleNamespace as O

calls = []
BIN = '/pinned/claude'

class RequestRejected(ValueError):
    pass

class ClaudeModelNotFound(RequestRejected):
    status_code = 404

class ClaudeCodeLoggedOut(RuntimeError):
    status_code = 401

def resolve_claude(command, env, probe=True):
    return [BIN, *command[1:]]

def obj(value):
    if isinstance(value, dict):
        return O(**{k: obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [obj(v) for v in value]
    return value

class Stream:
    def __init__(self, chunks):
        self.chunks, self.closed = iter(chunks), False
    def __iter__(self):
        return self
    def __next__(self):
        return next(self.chunks)
    def close(self):
        self.closed = True

class Client:
    def __init__(self, timeout=None):
        self.timeout = timeout
        calls.append(self)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        model = kwargs['model']
        if model == 'nope':
            raise ClaudeModelNotFound("Model not found: 'nope'")
        if model == 'signed-out':
            raise ClaudeCodeLoggedOut("Claude Code isn't signed in")
        user = kwargs['messages'][-1]
        if isinstance(user.get('content'), list) and any(part['type'] == 'image_url' for part in user['content']):
            colour = 'blue'
        else:
            colour = 'hello'
        usage = {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7}
        if kwargs.get('stream'):
            return Stream([obj({'id': 'c', 'model': model, 'choices': [{'index': 0, 'delta': {'content': colour}, 'finish_reason': None}], 'usage': None}),
                           obj({'id': 'c', 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}], 'usage': usage})])
        return obj({'id': 'c', 'model': model, 'choices': [{'index': 0, 'finish_reason': 'stop',
                      'message': {'role': 'assistant', 'content': colour}}], 'usage': usage})
'''

TOOLS = [{'type': 'function', 'function': {'name': 'f', 'parameters': {}}}]


class Vendor(BaseHTTPRequestHandler):
    """Stands in for api.mistral.ai and chatgpt.com: echoes requests, serves one image."""

    def log_message(self, *args):
        pass

    def answer(self, status, data):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.answer(200 if 'Authorization' not in self.headers else 400, b'jpeg')

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length'])).decode()
        if self.path == '/v1/conversations':
            url = json.dumps({'url': f'http://{self.headers["Host"]}/image'})
            outputs = [{'type': 'message.output', 'content': 'no picture'}]
            if json.loads(body)['inputs'] != 'refuse':
                outputs.insert(0, {'type': 'tool.execution', 'info': {'result': url}})
            return self.answer(200, json.dumps({'outputs': outputs}).encode())
        self.answer(422 if body == 'bad' else 200, json.dumps({
            'path': self.path, 'auth': self.headers['Authorization'], 'type': self.headers['Content-Type'], 'body': body,
        }).encode())


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.mkdtemp()
        (Path(directory) / 'directsdk.py').write_text(FAKE_PLUGIN)
        cls.plugin = Path(directory)
        for target, name, value in (
            (proxy, 'WORKSPACE', Path(tempfile.gettempdir())),
            (proxy.Handler, 'token', 'tok'),
            (proxy.Handler, 'log_message', lambda *args: None),
        ):
            cls.enterClassContext(patch.object(target, name, value))
        cls.enterClassContext(patch.object(proxy.Handler, 'backends', proxy.load_backends({
            'vibe': {'driver': 'vibe', 'command': CMD}, 'agent': {'driver': 'acp', 'command': CMD},
            'chatgpt': {'driver': 'chatgpt', 'auth_command': ['echo', '{"access_token": "chatgpt-token"}']},
            'claude': {'driver': 'claude', 'plugin': str(cls.plugin), 'command': '/pinned/claude'}})))
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), proxy.Handler)
        cls.vendor = ThreadingHTTPServer(('127.0.0.1', 0), Vendor)
        for server in (cls.server, cls.vendor):
            Thread(target=server.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{cls.vendor.server_port}'
        cls.enterClassContext(patch.object(proxy, 'MISTRAL_API', base))
        cls.enterClassContext(patch.object(proxy, 'CHATGPT_TRANSCRIBE', f'{base}/transcribe'))

    @classmethod
    def tearDownClass(cls):
        warm_session.POOL.close()
        for server in (cls.server, cls.vendor):
            server.shutdown()
            server.server_close()

    def post(self, path, body, token='tok'):
        connection = HTTPConnection(*self.server.server_address, timeout=20)
        self.addCleanup(connection.close)
        data = body if isinstance(body, str) else json.dumps(body)
        connection.request('POST', path, data, {'Authorization': f'Bearer {token}'})
        response = connection.getresponse()
        return response.status, response.read().decode()

    def ask(self, name, content='hi', history=(), **options):
        messages = [*history, {'role': 'user', 'content': content}]
        return self.post(f'/{name}/v1/chat/completions', {'model': 'm2', 'messages': messages} | options)

    def chunks(self, text):
        lines = [line for line in text.splitlines() if line]
        self.assertEqual(lines[-1], 'data: [DONE]')
        rows = [json.loads(line.removeprefix('data: ')) for line in lines[:-1]]
        choices = [row['choices'][0] for row in rows if row['choices']]
        return (''.join(choice['delta'].get('content') or '' for choice in choices),
                choices[-1], [row['usage'] for row in rows if row['usage']])

    def test_vibe_answer(self):
        status, text = self.ask('vibe')
        self.assertEqual(status, 200)
        body = json.loads(text)
        message = body['choices'][0]['message']
        self.assertEqual((message['role'], message['content']), ('assistant', 'hello'))
        self.assertEqual(body['usage']['total_tokens'], 7)
        self.assertEqual(body['usage']['prompt_tokens_details']['cached_tokens'], 1)

    def test_vibe_stream_with_tools(self):
        status, text = self.ask('vibe', tools=TOOLS, stream=True)
        self.assertEqual(status, 200)
        content, last, usage = self.chunks(text)
        self.assertEqual((content, last['finish_reason']), ('hello', 'tool_calls'))
        self.assertEqual(last['delta']['tool_calls'][0]['id'], 'c1')
        self.assertEqual(usage[0]['total_tokens'], 7)

    def test_vibe_gets_earlier_reasoning(self):
        thinking = [{'type': 'thinking', 'thinking': [{'type': 'text', 'text': 'r1'}], 'closed': True}]
        status, text = self.ask('vibe', history=[{'role': 'assistant', 'content': thinking}])
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(text)['choices'][0]['message']['reasoning_content'], 'r1')

    def test_vibe_errors_reach_the_caller(self):
        for expected, options in (('boom', {'content': 'fail'}), ('does not offer', {'model': 'nope', 'stream': True})):
            with self.subTest(expected):
                status, text = self.ask('vibe', **options)
                self.assertEqual(status, 502)
                self.assertIn(expected, json.loads(text)['error']['message'])

    def test_agent_answer_and_stream(self):
        status, text = self.ask('agent')
        body = json.loads(text)
        self.assertEqual((status, body['choices'][0]['message']['content']), (200, 'hello'))
        self.assertEqual((body['choices'][0]['finish_reason'], body['usage']['total_tokens']), ('stop', 7))
        status, text = self.ask('agent', stream=True)
        content, last, usage = self.chunks(text)
        self.assertEqual((status, content, last['finish_reason']), (200, 'hello', 'stop'))
        self.assertEqual(usage[0]['total_tokens'], 7)

    def test_agent_gets_images_as_acp_blocks(self):
        picture = [{'type': 'text', 'text': 'colour?'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]
        history = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': 'hello'}]
        self.assertEqual(proxy.render_blocks([{'role': 'user', 'content': picture}]), [
            {'type': 'text', 'text': 'colour?'}, {'type': 'image', 'data': 'AAAA', 'mimeType': 'image/png'}])
        blocks = proxy.render_blocks(history + [{'role': 'user', 'content': picture}])
        self.assertEqual([block['type'] for block in blocks], ['text', 'text', 'text', 'text', 'text', 'text', 'image'])
        self.assertEqual(blocks[2]['text'], '\n\nAssistant:\n')
        self.assertEqual(self.ask('agent', content=picture)[0], 200)
        link = [{'type': 'image_url', 'image_url': {'url': 'https://x/y.png'}}]
        status, text = self.ask('agent', content=link)
        self.assertEqual(status, 400)
        self.assertIn('base64', json.loads(text)['error']['message'])

    def test_agent_model_variant_selects_thought_level(self):
        client = proxy.AgentClient('google', CMD)
        session = {'sessionId': 's', 'configOptions': [
            {'id': 'model', 'category': 'model', 'currentValue': 'gemini-4-neon',
             'options': [{'value': 'gemini-4-neon'}]},
            {'id': 'thought_level', 'currentValue': 'high', 'options': [
                {'value': 'low'}, {'value': 'medium'}, {'value': 'high'}, {'value': 'xhigh'}]},
        ]}
        calls = []

        def request(method, params, **options):
            calls.append((method, params))
            return {'configOptions': [{'id': 'thought_level', 'currentValue': params['value']}]}

        client._select_requested_model(session, request, 'gemini-4-neon-xhigh')
        self.assertEqual(calls, [('session/set_config_option', {
            'sessionId': 's', 'configId': 'thought_level', 'value': 'xhigh'})])

    def test_refused_requests(self):
        path = '/vibe/v1/chat/completions'
        valid = {'model': 'm2', 'messages': [{'role': 'user', 'content': 'hi'}]}
        self.assertEqual(self.ask('agent', tools=TOOLS)[0], 400)
        self.assertEqual(self.ask('agent', response_format={'type': 'json_object'})[0], 400)
        self.assertEqual(self.post(path, valid, token='wrong')[0], 401)
        self.assertEqual(self.post('/nope/v1/chat/completions', valid)[0], 404)
        for body in ('{', {}, valid | {'stop': ['a']}):
            with self.subTest(body=body):
                self.assertEqual(self.post(path, body)[0], 400)

    def test_full_backend_does_not_block_the_other(self):
        slots = proxy.Handler.backends['vibe'][1]
        for _ in range(4):
            slots.acquire()
        try:
            self.assertEqual(self.ask('vibe')[0], 429)
            self.assertEqual(self.ask('agent')[0], 200)
        finally:
            slots.release(4)

    def test_other_mistral_endpoints_use_the_vibe_sign_in(self):
        status, text = self.post('/vibe/v1/audio/speech', 'payload')
        self.assertEqual((status, json.loads(text)['path']), (200, '/v1/audio/speech'))
        self.assertEqual((json.loads(text)['auth'], json.loads(text)['body']), ('Bearer vibe', 'payload'))
        self.assertEqual(self.post('/vibe/v1/ocr', 'bad')[0], 422)
        self.assertEqual(self.post('/vibe/v1/ocr', 'payload', token='wrong')[0], 401)
        for path in ('/vibe/v1/files', '/agent/v1/ocr'):
            self.assertEqual(self.post(path, 'payload')[0], 404)

    def test_mistral_image(self):
        path = '/vibe/v1/images/generations'
        status, text = self.post(path, {'model': 'm', 'prompt': 'a cat'})
        self.assertEqual((status, b64decode(json.loads(text)['data'][0]['b64_json'])), (200, b'jpeg'))
        self.assertEqual(self.post(path, {'model': 'm', 'prompt': 'a cat', 'n': 2})[0], 400)
        status, text = self.post(path, {'model': 'm', 'prompt': 'refuse'})
        self.assertEqual(status, 502)
        self.assertIn('no picture', text)

    def test_chatgpt_transcription_uses_the_litellm_sign_in(self):
        status, text = self.post('/chatgpt/v1/audio/transcriptions', 'audio')
        self.assertEqual((status, json.loads(text)['path']), (200, '/transcribe'))
        self.assertEqual(json.loads(text)['auth'], 'Bearer chatgpt-token')
        self.assertEqual(self.post('/chatgpt/v1/audio/transcriptions', 'audio', token='wrong')[0], 401)
        self.assertEqual(self.post('/chatgpt/v1/chat/completions', '{}')[0], 404)

    def test_claude_answer_stream_and_pinned_binary(self):
        proxy.Handler.backends['claude'][0].transport = None
        proxy.Handler.backends['claude'][0].client = None
        status, text = self.ask('claude')
        body = json.loads(text)
        self.assertEqual((status, body['choices'][0]['message']['content']), (200, 'hello'))
        self.assertEqual(body['usage']['total_tokens'], 7)
        status, text = self.ask('claude', stream=True)
        content, last, usage = self.chunks(text)
        self.assertEqual((status, content, last['finish_reason']), (200, 'hello', 'stop'))
        self.assertEqual(usage[0]['total_tokens'], 7)
        client = proxy.Handler.backends['claude'][0].client
        self.assertEqual(client.timeout, proxy.TIMEOUT)
        self.assertEqual((client.calls[0]['model'], client.calls[0]['messages'][-1]['content']), ('m2', 'hi'))
        self.assertEqual(proxy.Handler.backends['claude'][0].transport.resolve_claude(['claude', '--x'], {}), ['/pinned/claude', '--x'])

    def test_claude_images_and_reasoning(self):
        link = [{'type': 'text', 'text': 'colour?'}, {'type': 'image_url', 'image_url': {'url': 'https://x/y.png'}}]
        status, text = self.ask('claude', content=link)
        self.assertEqual(status, 400)
        self.assertIn('base64', json.loads(text)['error']['message'])
        picture = [{'type': 'text', 'text': 'colour?'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]
        status, text = self.ask('claude', content=picture, reasoning_effort='low')
        self.assertEqual((status, json.loads(text)['choices'][0]['message']['content']), (200, 'blue'))
        call = proxy.Handler.backends['claude'][0].client.calls[-1]
        self.assertEqual(call['extra_body'], {'reasoning': {'effort': 'low'}})
        self.assertEqual(call['messages'][-1]['content'], picture)

    def test_claude_failure_statuses(self):
        for model, status in (('nope', 404), ('signed-out', 401)):
            with self.subTest(model):
                answer, text = self.ask('claude', model=model)
                self.assertEqual(answer, status)
                self.assertIn('error', json.loads(text))
        self.assertEqual(self.post('/claude/v1/audio/speech', 'payload')[0], 404)

    def test_unknown_driver_stops_startup(self):
        with self.assertRaises(SystemExit):
            proxy.load_backends({'x': {'driver': 'y'}})


if __name__ == '__main__':
    unittest.main()
