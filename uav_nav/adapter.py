"""Pin the reviewed adapter and restrict its use to its trained localization task."""
import hashlib
import json
from pathlib import Path

from uav_nav.perception import localization_case

ADAPTER = json.loads((Path(__file__).resolve().parents[1] / 'config/localization-adapter.json').read_text())


def verify_adapter(directory):
    directory = Path(directory)
    for name, key in (('adapter_model.safetensors', 'weights_sha256'), ('adapter_config.json', 'config_sha256')):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != ADAPTER[key]:
            raise ValueError('adapter checksum mismatch: ' + name)
    return directory


def uses_localization_adapter(data):
    variant = data.get('localization_model', 'base')
    if variant not in ('base', 'lora'):
        raise ValueError('localization_model must be base or lora')
    if variant == 'base':
        return False
    names = {c['name'] for c in data.get('choices', [])}
    allowed = [{c['name'] for c in localization_case(axis)['choices']} for axis in ('row', 'column')]
    if data.get('input_mode', 'vision') != 'vision' or names not in allowed:
        raise ValueError('adapter is restricted to RGB row/column localization')
    return True
