"""CPU-only protocol, graph, padding and HTTP contract checks."""
import base64
import io
import json
import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request
from http.server import HTTPServer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools/convert"))
from pplx_decider_npu import NpuDecider
from pplx_decider_npu.protocol_loader import protocol
from pplx_decider_npu.vision_pad import copy_index
from pplx_decider_npu.server import handler_for
from make_bidir import rewrite

def checkpoint():
    if os.environ.get("PPLX_CHECKPOINT"): return Path(os.environ["PPLX_CHECKPOINT"])
    config = ROOT / "configs/local.json"
    if config.exists(): return Path(json.loads(config.read_text())["model_path"])
    raise RuntimeError("Set PPLX_CHECKPOINT or run setup.ps1 before protocol tests")

class PaddingTest(unittest.TestCase):
    def test_supported_edges(self):
        for n in (4, 1020, 1024, 1028, 4092, 4096, 4100, 8188, 8192):
            with self.subTest(n=n):
                index = copy_index(n)
                self.assertEqual(index.dtype, np.int64)
                self.assertEqual(len(index), next(s for s in (1024,4096,8192) if s >= n))
                np.testing.assert_array_equal(index[:n], np.arange(n))
                self.assertGreaterEqual(index.min(), 0); self.assertLess(index.max(), n)
                windows = index[n:].reshape(-1,4)
                np.testing.assert_array_equal(windows % 4, np.tile(np.arange(4), (len(windows),1)))
                if len(windows): self.assertTrue(np.all(windows[:,3]-windows[:,0] == 3))

    def test_invalid(self):
        for n in (-4, 0, 1, 1025, 8196, 1.5, True):
            with self.subTest(n=n), self.assertRaises(ValueError): copy_index(n)

class PathTest(unittest.TestCase):
    def test_binary_identifier_and_real_paths(self):
        sys.path.insert(0,str(ROOT/'tools'))
        from check_paths import scan
        self.assertFalse(scan(io.BytesIO(b'\nkgf:\\BGG\\cf(lfyK{dig\x8c'),[]))
        self.assertTrue(scan(io.BytesIO(b'file=D:\\build-machine\\model\\cache\0'),[]))
        self.assertFalse(scan(io.BytesIO(b'C:\\Program Files\\RyzenAI\\1.9.0\\deployment'),[],True,user_only=True))
        self.assertTrue(scan(io.BytesIO(b'C:\\Users\\name\\models'),[],True,user_only=True))
        value='C:'+chr(92)+'Users'+chr(92)+'person'+chr(92)+'model'
        self.assertTrue(scan(io.BytesIO(('prefix'+value).encode('utf-16le')),[]))

class LimitsTest(unittest.TestCase):
    def test_limits_before_loading(self):
        for value in (None, 0, -1, 4097, float('inf'), 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NpuDecider.from_pretrained('unused', parts='unused', max_length=value)
        for value in (-1, 0, 2097153, float('nan'), 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NpuDecider.from_pretrained('unused', parts='unused', max_pixels=value)
        for n in (1,4096): NpuDecider.validate_limits(n, 2097152)

    def test_temperature_and_single_scaling(self):
        d = NpuDecider.__new__(NpuDecider); d.temperature=2.; d.lock=threading.RLock()
        d.protocol=Mock(); d.protocol.answer=lambda q,p:p
        record={'request':{'questions':{'q':{'type':'noul'}}}, 'logits':{'q':[0.,2.]},
                'chunks':[Mock(length=12)]}
        d._execute=Mock(return_value=[record])
        for t in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError): d.decide({}, temperature=t)
        d._execute.assert_not_called()
        value=d.decide(record['request'])
        self.assertAlmostEqual(value['answers']['q'][1], 1/(1+np.exp(-1)), places=6)
        self.assertEqual(value['usage'],{'input_tokens':12,'output_tokens':0,'sequences':1})
        self.assertIsInstance(d.decide([record['request']]),list)

class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        cls.proto=protocol(checkpoint())
        processor=AutoProcessor.from_pretrained(str(checkpoint()),local_files_only=True)
        cfg=json.loads((checkpoint()/'decision_config.json').read_text())
        processor.image_processor.size={'shortest_edge':cls.proto.MIN_PIXELS,'longest_edge':cfg['max_pixels']}
        cls.encoder=cls.proto.Encoder(processor,cfg['codes'])

    def make_decider(self):
        d=NpuDecider.__new__(NpuDecider); d.encoder=self.encoder;d.max_length=4096
        return d

    def test_official_plan_and_overlength(self):
        d=self.make_decider()
        request={'state':'An example.','questions':{f'q{i}':{'type':'noul','instructions':'Is this visible? '*20} for i in range(100)}}
        actual=d.plan(request); expected=self.encoder.plan(request,4096)
        self.assertGreaterEqual(len(actual),2)
        self.assertEqual([c.keys for c in actual],[c.keys for c in expected])
        for a,b in zip(actual,expected):
            self.assertTrue(a.input_ids.equal(b.input_ids));self.assertTrue(a.markers.equal(b.markers))
        request={'state':'word '*5000,'questions':{'q':{'type':'noul'}}}
        with self.assertRaises(self.proto.LengthError): d.plan(request)
        with self.assertRaises(self.proto.RequestError): d.plan({})

    def test_image_forms_and_guard(self):
        from PIL import Image
        image=Image.new('RGB',(256,256),'white'); buf=io.BytesIO();image.save(buf,format='PNG')
        uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
        request={'state':'Image.','questions':{'q':{'type':'noul'}}}
        d=self.make_decider()
        a=d.plan({**request,'images':[image]})[0];b=d.plan({**request,'images':[uri]})[0]
        self.assertTrue(a.pixel_values.equal(b.pixel_values));self.assertTrue(a.input_ids.equal(b.input_ids))
        import torch
        with patch.object(d.encoder,'plan',return_value=[Mock(image_grid_thw=torch.tensor([[1,128,128]]))]):
            with self.assertRaisesRegex(ValueError,'8192'):d.plan(request)

    def test_protocol_does_not_import_model(self):
        self.assertNotIn(self.proto.__package__+'.model',sys.modules)

    def test_protocol_load_never_writes_checkpoint_bytecode(self):
        import shutil,tempfile
        with tempfile.TemporaryDirectory(dir=ROOT/'logs') as tmp:
            folder=Path(tmp)/'source/src/pplx_decider';folder.mkdir(parents=True)
            for name in ('protocol.py','types.py'):
                shutil.copyfile(checkpoint()/'source/src/pplx_decider'/name,folder/name)
            with patch.object(sys,'dont_write_bytecode',False):protocol(tmp)
            self.assertFalse(list(folder.rglob('*.pyc')))
            self.assertFalse((folder/'__pycache__').exists())

class BidirTest(unittest.TestCase):
    def test_synthetic(self):
        import onnx
        import tempfile
        from onnx import helper as h, TensorProto as T
        with tempfile.TemporaryDirectory(dir=ROOT/'logs') as tmp:
            path=Path(tmp)/'model.onnx'
            nodes=[h.make_node('GroupQueryAttention',['x'],[f'y{i}'],domain='com.microsoft',causal=1,local_window_size=128) for i in range(8)]
            m=h.make_model(h.make_graph(nodes,'test',[h.make_tensor_value_info('x',T.FLOAT,[1])],
                                      [h.make_tensor_value_info('y0',T.FLOAT,[1])]))
            onnx.save(m,str(path));self.assertEqual(rewrite(path),8)
            for node in onnx.load(str(path)).graph.node:
                attrs={a.name:h.get_attribute_value(a) for a in node.attribute}
                self.assertEqual(attrs['causal'],0);self.assertEqual(attrs['local_window_size'],-1)

class StateTest(unittest.TestCase):
    def test_zero_states_and_empty_past_for_every_request(self):
        from types import SimpleNamespace
        from pplx_decider_npu.runtime import Runner
        class Value:
            def __init__(self, array): self.array=array
            @staticmethod
            def ortvalue_from_numpy_with_onnx_type(array, elem): return Value(array)
            def data_type(self): return 'tensor(float)'
            def numpy(self): return self.array
        class Binding:
            def __init__(self): self.inputs={};self.outputs={}
            def bind_ortvalue_input(self,name,value):self.inputs[name]=value
            def bind_output(self,name):self.outputs[name]=None
            def get_outputs(self):return list(self.outputs.values())
        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name=n,type=t,shape=s) for n,t,s in [
                    ('inputs_embeds','tensor(float)',[1,'length',2]),
                    ('past_key_values.0.key','tensor(float)',[1,1,'past_length',2]),
                    ('past_key_values.1.conv','tensor(float)',[1,2,3]),
                    ('past_key_values.1.recurrent','tensor(float)',[1,2,2])]]
            def get_outputs(self):return [SimpleNamespace(name='hidden_states')]
            def io_binding(self):return Binding()
            def run_with_iobinding(session,b):
                self.assertEqual(b.inputs['past_key_values.0.key'].array.shape[2],0)
                for key,value in b.inputs.items():
                    if key.startswith('past_key_values.'):
                        self.assertFalse(value.array.any());value.array.fill(123)
                b.outputs['hidden_states']=Value(b.inputs['inputs_embeds'].array.copy())
        with patch.dict(sys.modules,onnxruntime=SimpleNamespace(OrtValue=Value)):
            runner=Runner(Session(),None)
            a={'inputs_embeds':np.ones((1,3,2),np.float32)}
            first=runner.run(a)[0];runner.run({'inputs_embeds':np.zeros((1,2,2),np.float32)})
            np.testing.assert_array_equal(first,runner.run(a)[0])

    def test_lru_key_includes_pixels_and_grid(self):
        import torch
        from collections import OrderedDict
        d=NpuDecider.__new__(NpuDecider);d.cache=OrderedDict();d.cache_size=1
        d.vision=Mock();d.vision.run.return_value=(np.ones((1,2),np.float32),.1)
        from types import SimpleNamespace
        chunk=SimpleNamespace(pixel_values=torch.zeros((4,2)),image_grid_thw=torch.tensor([[1,2,2]]))
        self.assertEqual(d._features(chunk)[2],[False]);self.assertEqual(d._features(chunk)[2],[True])
        chunk.image_grid_thw=torch.tensor([[1,1,4]])
        self.assertEqual(d._features(chunk)[2],[False])
        chunk.image_grid_thw=torch.tensor([[1,2,2]])
        self.assertEqual(d._features(chunk)[2],[False]);self.assertEqual(len(d.cache),1)
        d.cache_size=0;d.cache.clear();d._features(chunk);self.assertFalse(d.cache)

class ServerTest(unittest.TestCase):
    def setUp(self):
        proto=protocol(checkpoint())
        class Fake:
            max_length=4096
            def decide(self, value, *, temperature=None):
                if value == {}:raise proto.RequestError('Invalid request')
                if value == {'length':5000}:raise proto.LengthError('Too long')
                if value == {'fail':True}:raise RuntimeError('Failure')
                return [{'answer':i} for i,_ in enumerate(value)] if isinstance(value,list) else {'answer':1}
            def logits(self,value):return [{'q':[0.,1.]} for _ in value]
        self.http=HTTPServer(('127.0.0.1',0),handler_for(Fake()))
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True);self.thread.start()
    def tearDown(self):
        self.http.shutdown();self.http.server_close();self.thread.join()
    def send(self,path,body=None):
        req=urllib.request.Request(f'http://127.0.0.1:{self.http.server_port}'+path,data=body,
                                   headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req) as r:return r.status,json.load(r)
        except urllib.error.HTTPError as exc:return exc.code,json.load(exc)
    def test_routes(self):
        self.assertEqual(self.send('/health')[1]['max_length'],4096)
        self.assertEqual(self.send('/v1/decide',b'{"state":"x"}'),(200,{'answer':1}))
        self.assertEqual(len(self.send('/v1/decide',b'[{},{}]')[1]),2)
        for body,status,kind in [(b'{',400,'JSONDecodeError'),(b'{}',422,'RequestError'),
                                 (b'{"length":5000}',422,'LengthError'),(b'{"fail":true}',500,'RuntimeError')]:
            result=self.send('/v1/decide',body);self.assertEqual(result[0],status);self.assertEqual(result[1]['error']['type'],kind)
        self.assertEqual(self.send('/v1/logits',b'[{}]'),(200,[{'q':[0.,1.]}]))
        self.assertEqual(self.send('/v1/logits',b'{}')[0],422)
        self.assertEqual(self.send('/v1/decide?temperature=nan',b'{}')[0],422)

if __name__ == '__main__':unittest.main()
