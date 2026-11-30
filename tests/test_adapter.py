import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from uav_nav.adapter import ADAPTER, uses_localization_adapter, verify_adapter
from uav_nav.client import evaluate
from uav_nav.image_layout import format_case
from uav_nav.perception import localization_case
from uav_nav.scoring import Scorer, validate_request


def request():
    raw=io.BytesIO();Image.new('RGB',(224,184),'gray').save(raw,format='PNG')
    return {'observation_id':'frame','timestamp':100.,'localization_model':'lora',
            'image_base64':base64.b64encode(raw.getvalue()).decode(),
            **format_case(localization_case('row'),False)}


class AdapterTests(unittest.TestCase):
    def test_adapter_scope_and_image_size_are_validated(self):
        payload=request();self.assertEqual(validate_request(payload,now=101).size,(224,184))
        self.assertTrue(uses_localization_adapter(payload))
        for change in ({'input_mode':'state_only'}, {'input_mode':'coordinates'},
                       {'choices':[{'name':'hold'},{'name':'scan'}]}, {'localization_model':'other'}):
            with self.assertRaises(ValueError):validate_request({**payload,**change},now=101)
        raw=io.BytesIO();Image.new('RGB',(384,304)).save(raw,format='PNG')
        with self.assertRaises(ValueError):validate_request({**payload,'image_base64':base64.b64encode(raw.getvalue()).decode()},now=101)

    def test_adapter_checksums_prevent_loading_changed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);weights=b'weights';config=b'config'
            (p/'adapter_model.safetensors').write_bytes(weights);(p/'adapter_config.json').write_bytes(config)
            with patch.dict(ADAPTER,weights_sha256=hashlib.sha256(weights).hexdigest(),config_sha256=hashlib.sha256(config).hexdigest()):
                self.assertEqual(verify_adapter(p),p)
                (p/'adapter_model.safetensors').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'checksum'):verify_adapter(p)

    def test_native_lora_is_used_only_on_explicit_localization_requests(self):
        scorer=Scorer.__new__(Scorer);scorer.localization_adapter=object()
        scorer.tokenizer=types.SimpleNamespace(encode=lambda text,**kwargs:list(map(ord,text)),
                                              apply_chat_template=lambda *a,**k:'prompt')
        def chat(*args,**kwargs):
            ids=kwargs['sampling_params'].logprob_token_ids
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(logprobs=[dict.fromkeys(ids,-2.)],token_ids=[ids[0]])])]
        scorer.llm=types.SimpleNamespace(chat=Mock(side_effect=chat))
        vllm=types.SimpleNamespace(SamplingParams=lambda **kwargs:types.SimpleNamespace(**kwargs))
        with patch.dict(sys.modules,{'vllm':vllm}):
            payload=request();names=[c['name'] for c in payload['choices']]
            result=scorer.score_once(payload,Image.new('RGB',(224,184)),names,names)
            self.assertIs(scorer.llm.chat.call_args.kwargs['lora_request'],scorer.localization_adapter)
            self.assertEqual(result['adapter_sha256'],ADAPTER['weights_sha256'])
            payload['localization_model']='base';scorer.score_once(payload,None,names,names)
            self.assertIsNone(scorer.llm.chat.call_args.kwargs['lora_request'])
            action={'state':{},'input_mode':'state_only','choices':[{'name':'hold'},{'name':'scan'}]}
            self.assertIsNone(scorer.score_once(action,None,['hold','scan'],['hold','scan'])['adapter_sha256'])
            self.assertIsNone(scorer.llm.chat.call_args.kwargs['lora_request'])
            payload['localization_model']='lora';scorer.localization_adapter=None
            with self.assertRaisesRegex(ValueError,'not loaded'):scorer.score_once(payload,None,names,names)

    def test_client_rejects_missing_wrong_or_unrequested_adapter(self):
        payload=request();names=[c['name'] for c in payload['choices']]
        result={'observation_id':'frame','choice':names[0],'probabilities':dict.fromkeys(names,1/len(names))}
        for selected,actual,valid in [('lora',None,False),('lora','0'*64,False),
                                      ('base',ADAPTER['weights_sha256'],False),('lora',ADAPTER['weights_sha256'],True)]:
            payload['localization_model']=selected
            response=io.BytesIO(json.dumps({**result,'adapter_sha256':actual}).encode())
            with patch('urllib.request.urlopen',return_value=response):
                if valid:self.assertEqual(evaluate('http://unused',payload)['choice'],names[0])
                else:
                    with self.assertRaisesRegex(ValueError,'adapter mismatch'):evaluate('http://unused',payload)
