"""A structured Hermes model provider over Mistral Vibe's local ACP process."""
from contextvars import ContextVar
import importlib.util
from pathlib import Path
import sys

from agent.acp_client import ACPClient
from providers import register_provider
from providers.base import ProviderProfile


def _load_sibling(name):
    spec = importlib.util.spec_from_file_location(f'{__name__}.{name}', Path(__file__).with_name(f'{name}.py'))
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Mistral ACP component: {name}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # This plugin's own namespace only.
    spec.loader.exec_module(module)
    return module


_native = _load_sibling('native_provider')


class VibeTransport(_native.ModelSelection, ACPClient):
    default_command = str(Path(__file__).with_name('vibe-acp-local').resolve())
    default_args = ('--hermes-native',)
    marker_base_url = 'process://mistral-vibe-native'
    placeholder_model = 'mistral-acp'
    label = 'Mistral Vibe ACP'
    missing_command_hint = 'Install the supported Vibe version: uv tool install mistral-vibe==3.2.7.'
    auth_required_hint = 'Sign in using the Mistral Vibe CLI: vibe --setup.'

    def _spawn(self):
        process = super()._spawn()
        if (stream := _STREAM.get()) is not None:
            stream.attach(process.terminate)
        return process


_STREAM = ContextVar('mistral_acp_stream', default=None)
_client = _native.client_class(VibeTransport, _STREAM, _load_sibling('live_stream'), _load_sibling('warm_session'))


class MistralACPProfile(ProviderProfile):
    def create_client(self, **kwargs):
        # Always use this package's scoped launcher, not an inherited launcher
        # path or argv from a prior plugin revision or CLI installation.
        for key in ('command', 'args', 'acp_command', 'acp_args', 'cwd'):
            kwargs.pop(key, None)
        return _client(**kwargs)


register_provider(MistralACPProfile(
    name='mistral-acp',
    aliases=('vibe-acp', 'mistral-vibe-acp', 'mistral-acp-native'),
    api_mode='chat_completions',
    display_name='Mistral Vibe (ACP)',
    description='Local Vibe ACP with structured Hermes-owned tools and live streaming',
    signup_url='https://console.mistral.ai/',
    env_vars=(),
    base_url=_client.marker_base_url,
    auth_type='external_process',
    process_command=_client.default_command,
    process_args=_client.default_args,
    login_args=('--setup',),
    supports_health_check=False,
    supports_vision=False,
    supports_streaming=True,
    fallback_models=('mistral-large-4-0', 'zai-glm-5-3', 'zai-glm-5-3-flash', 'deepseek-v4-1-flash-1017'),
    model_aliases={'large': 'mistral-large-4-0', 'glm': 'zai-glm-5-3',
                   'glm-flash': 'zai-glm-5-3-flash', 'deepseek': 'deepseek-v4-1-flash-1017',
                   'ds': 'deepseek-v4-1-flash-1017'},
))
