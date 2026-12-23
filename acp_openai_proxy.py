"""OpenAI-compatible endpoints over local ACP agents, for LiteLLM. One URL prefix per backend."""
from base64 import b64encode
from contextvars import ContextVar
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
import json
from pathlib import Path
import subprocess
from threading import BoundedSemaphore
from time import monotonic, time
import tomllib
from types import SimpleNamespace as NS
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import live_stream
import native_provider
import warm_session

ADDRESS = ('172.17.0.1', 8647)  # docker0: reachable from containers, not from the LAN.
CONFIG = Path.home() / '.config/acp-proxy'  # token, backends.toml
WORKSPACE = Path.home() / '.cache/acp-proxy'
MISTRAL_API = 'https://api.mistral.ai'
CHATGPT_TRANSCRIBE = 'https://chatgpt.com/backend-api/transcribe'
TIMEOUT = 600.0
FORWARDED = ('model', 'messages', 'tools', 'tool_choice', 'temperature', 'max_tokens', 'max_completion_tokens')
INTERNAL = {'call_id', 'reasoning', 'reasoning_details'}


class Unsupported(Exception):
    """The request asks for something this backend cannot do."""


class AcpProcess(native_provider.ModelSelection):
    """What warm_session.Worker needs from its owner, without Hermes."""
    label = 'Mistral Vibe ACP'

    def __init__(self, acp_command, acp_args, acp_cwd=None):
        self._acp_command = acp_command
        self._acp_args = list(acp_args)
        self._acp_cwd = str(acp_cwd or WORKSPACE)

    def _spawn(self):
        return subprocess.Popen(
            [self._acp_command, *self._acp_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', bufsize=1, cwd=WORKSPACE,
        )

    def _release_process(self, proc):
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def early_exit_error(self, stderr):
        return None

    def _request_error(self, method, error):
        return f"{self.label} {method} failed: {error.get('message')}"


def forward(url, body, headers):
    """Send one request; the vendor's own error statuses are passed on like any answer."""
    try:
        response = urlopen(Request(url, body, {'User-Agent': 'acp-proxy', **headers}), timeout=TIMEOUT)
    except HTTPError as exc:
        response = exc
    with response:
        return response.status, response.headers.get('Content-Type', 'application/json'), response.read()


# Structured completion through the Vibe shim: the caller owns the tools, workers stay warm.
class VibeClient(native_provider.client_class(
        AcpProcess, ContextVar('acp_proxy_stream', default=None), live_stream, warm_session, lambda: 'acp-proxy')):
    """Chat goes through ACP; ACP has no audio, OCR or embeddings, so those go to Mistral's API with the same sign-in."""
    routes = {'v1/audio/speech', 'v1/audio/transcriptions', 'v1/embeddings', 'v1/moderations', 'v1/ocr',
              'v1/images/generations'}

    def relay(self, route, body, content_type):
        auth = subprocess.run([self._acp_command, *self._acp_args, '--print-auth'],
                              capture_output=True, text=True, timeout=60)
        if auth.returncode:
            raise RuntimeError(auth.stderr.strip())
        headers = json.loads(auth.stdout) | {'Content-Type': content_type}
        if route == 'v1/images/generations':
            return self.generate_image(json.loads(body), headers)
        return forward(f'{MISTRAL_API}/{route}', body, headers)

    def generate_image(self, args, headers):
        """Mistral has no image endpoint, only a tool that a chat model calls."""
        if (args.get('n') or 1) != 1:
            raise Unsupported('only one image per request is supported')
        status, kind, data = forward(f'{MISTRAL_API}/v1/conversations', json.dumps({
            'model': args['model'], 'inputs': args['prompt'], 'tools': [{'type': 'image_generation'}],
            'instructions': "Call the image generation tool exactly once, with the user's text as the prompt.",
            'stream': False, 'store': False,
        }).encode(), headers)
        if status != 200:
            return status, kind, data
        result = json.loads(data)
        url = next((json.loads(entry['info']['result'])['url'] for entry in result['outputs']
                    if entry['type'] == 'tool.execution'), None)
        if url is None:
            raise RuntimeError(f"Mistral made no image: {result['outputs'][-1].get('content')}")
        status, kind, image = forward(url, None, {})
        if status != 200:
            raise RuntimeError(f'Mistral image download failed with HTTP {status}')
        return 200, 'application/json', json.dumps(
            {'created': int(time()), 'data': [{'b64_json': b64encode(image).decode()}]}).encode()


class ChatGPTClient:
    """Transcription, which LiteLLM's own chatgpt provider lacks, with the sign-in LiteLLM keeps."""
    routes = {'v1/audio/transcriptions'}

    def __init__(self, auth_command):
        self.auth_command = auth_command

    def relay(self, route, body, content_type):
        auth = subprocess.run(self.auth_command, capture_output=True, text=True, timeout=60)
        if auth.returncode:
            raise RuntimeError(auth.stderr.strip())
        # shortcut: never refreshes, LiteLLM owns that; if no *-chatgpt model ran for days, call one first.
        return forward(CHATGPT_TRANSCRIBE, body, {
            'Content-Type': content_type, 'Authorization': f"Bearer {json.loads(auth.stdout)['access_token']}"})


class AgentClient(AcpProcess):
    """Any stock ACP agent. It runs its own loop and tools; one fresh process per request."""
    routes = frozenset()

    def __init__(self, name, command, cwd=None):
        super().__init__(command[0], command[1:], cwd)
        self.label = name

    def _create_chat_completion(self, *, model, messages, tools, stream, timeout, **_):
        if tools:
            raise Unsupported(f'{self.label} runs its own tools; caller tools are not supported')
        prompt = render_prompt(messages)
        deadline = monotonic() + timeout

        def run(sink):
            worker = warm_session.Worker(self)
            try:
                if sink is not None:
                    sink.attach(worker.abort)

                def request(method, params, **options):
                    return worker.request(method, params, deadline=deadline, **options)

                request('initialize', warm_session._INIT)
                session = request('session/new', {'cwd': self._acp_cwd, 'mcpServers': []})
                self._select_requested_model(session, request, model)
                text = [] if sink is None else live_stream.StreamText(sink)
                result = request('session/prompt', {
                    'sessionId': session['sessionId'], 'prompt': [{'type': 'text', 'text': prompt}],
                }, text_parts=text)
            finally:
                worker.close()
            usage = result.get('usage') or {}
            return native_provider.response_from_wire({
                'model': model, 'message': {'content': ''.join(text)}, 'finishReason': result.get('stopReason'),
                'usage': {'prompt_tokens': usage.get('inputTokens', 0), 'completion_tokens': usage.get('outputTokens', 0),
                          'cached_tokens': usage.get('cachedReadTokens') or 0},
            }, stream=sink is not None)

        return live_stream.LiveStream(run, model, structured=True) if stream else run(None)


def vibe_backend(name, options):
    launcher = options.get('command') or [str(Path(__file__).resolve().with_name('vibe-acp-local')), '--hermes-native']
    return VibeClient(launcher[0], launcher[1:])


def acp_backend(name, options):
    return AgentClient(name, options['command'], options.get('cwd'))


DRIVERS = {'vibe': vibe_backend, 'acp': acp_backend, 'chatgpt': lambda name, options: ChatGPTClient(options['auth_command'])}


def load_backends(config):
    backends = {}
    for name, options in config.items():
        if options.get('driver') not in DRIVERS:
            raise SystemExit(f"[{name}] driver must be one of {', '.join(DRIVERS)}")
        # Same limit as warm_session.Pool; a full backend answers 429 at once so LiteLLM can fall back.
        backends[name] = (DRIVERS[options['driver']](name, options), BoundedSemaphore(4))
    return backends


def message_text(content):
    if isinstance(content, list):
        if any(part.get('type') != 'text' for part in content):
            raise Unsupported('only text messages are supported')
        return '\n'.join(part['text'] for part in content)
    return content or ''


def render_prompt(messages):
    if len(messages) == 1:
        return message_text(messages[0].get('content'))
    return '\n\n'.join(f"{row['role'].capitalize()}:\n{message_text(row.get('content'))}" for row in messages)


def plain_message(row):
    """LiteLLM's mistral provider sends earlier reasoning as "thinking" parts; Vibe takes reasoning_content."""
    content = row.get('content')
    if not isinstance(content, list) or not any(part.get('type') == 'thinking' for part in content):
        return row
    thoughts = [item['text'] for part in content if part.get('type') == 'thinking' for item in part['thinking']]
    rest = [part for part in content if part.get('type') != 'thinking']
    return row | {'content': rest or None, 'reasoning_content': ''.join(thoughts)}


def request_args(body):
    if not isinstance(body, dict) or not isinstance(body.get('model'), str) or not body['model'].strip():
        raise ValueError('model is required')
    if not isinstance(body.get('messages'), list) or not body['messages']:
        raise ValueError('messages is required')
    # Refuse what would silently change the answer; plain sampling hints are ignored.
    if (body.get('n') or 1) != 1 or body.get('stop') or (body.get('response_format') or {}).get('type', 'text') != 'text':
        raise ValueError('n, stop and response_format are not supported')
    args = {key: body.get(key) for key in FORWARDED}
    return args | {'messages': [plain_message(row) for row in body['messages']], 'stream': bool(body.get('stream'))}


def encode(value):
    if isinstance(value, NS):
        return {key: encode(item) for key, item in vars(value).items() if key not in INTERNAL}
    if isinstance(value, list):
        return [encode(item) for item in value]
    return value


def failure(exc):
    return {'error': {'message': str(exc), 'type': type(exc).__name__}}


class Handler(BaseHTTPRequestHandler):
    backends = {}
    token = None

    def reply(self, status, payload):
        self.send(status, 'application/json', json.dumps(payload).encode())

    def send(self, status, content_type, data):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def event(self, payload):
        self.wfile.write(b'data: ' + json.dumps(payload).encode() + b'\n\n')

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get('Authorization', '').encode(), f'Bearer {self.token}'.encode()):
            return self.reply(401, failure(PermissionError('invalid bearer token')))
        name, _, route = self.path.lstrip('/').partition('/')
        client, slots = self.backends.get(name, (None, None))
        chat = route == 'v1/chat/completions' and isinstance(client, AcpProcess)
        if not chat and route not in getattr(client, 'routes', ()):
            return self.reply(404, failure(LookupError(f'unknown route {self.path}')))
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        if not chat:
            return self.relay(client, route, body)
        try:
            args = request_args(json.loads(body))
        except (ValueError, AttributeError, KeyError, TypeError) as exc:
            return self.reply(400, failure(exc))
        if not slots.acquire(blocking=False):
            return self.reply(429, failure(RuntimeError(f'All {name} workers are busy')))
        try:
            self.complete(client, args)
        except ConnectionError:
            pass  # The caller hung up; complete() has already stopped the worker.
        finally:
            slots.release()

    def relay(self, client, route, body):
        try:
            answer = client.relay(route, body, self.headers.get('Content-Type', 'application/json'))
        except Exception as exc:
            return self.reply(400 if isinstance(exc, Unsupported) else 502, failure(exc))
        self.send(*answer)

    def complete(self, client, args):
        envelope = {'id': f'chatcmpl-{uuid4().hex}', 'created': int(time())}
        try:
            result = client._create_chat_completion(**args, timeout=TIMEOUT)
            first = next(result) if args['stream'] else None
        except Exception as exc:  # Before any byte is sent, so LiteLLM can still fall back.
            status = 400 if isinstance(exc, Unsupported) else 504 if isinstance(exc, TimeoutError) else 502
            return self.reply(status, failure(exc))
        if not args['stream']:
            payload = envelope | {'object': 'chat.completion'} | encode(result)
            payload['choices'][0]['index'] = 0
            payload['choices'][0]['message']['role'] = 'assistant'
            return self.reply(200, payload)
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            try:
                for chunk in chain([first], result):
                    self.event(envelope | {'object': 'chat.completion.chunk'} | encode(chunk))
            except ConnectionError:
                raise
            except Exception as exc:
                return self.event(failure(exc))
            self.wfile.write(b'data: [DONE]\n\n')
        finally:
            result.close()


def main():
    Handler.token = (CONFIG / 'token').read_text().strip()
    if not Handler.token:
        raise SystemExit(f"{CONFIG / 'token'} is empty")
    Handler.backends = load_backends(tomllib.loads((CONFIG / 'backends.toml').read_text()))
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    # A Vibe worker holds about 240 MB and starts in 3 s: keep two spares for five minutes, not four for an hour.
    warm_session.POOL.limit, warm_session.POOL.idle_seconds = 2, 300
    ThreadingHTTPServer(ADDRESS, Handler).serve_forever()


if __name__ == '__main__':
    main()
