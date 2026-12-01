"""Small CPU fixtures for dense adapters and Gemma's post-writer normalization."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from abliteration.architecture import normalization_scales, writers
from abliteration.cli import ROOT, verify
from abliteration.dense import project


def tokenizer(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    raw=Tokenizer(WordLevel({'[UNK]':0,'[PAD]':1,'[EOS]':2,'user':3,'assistant':4,
        'one':5,'two':6,'three':7,'four':8,'five':9,'hello':10},unk_token='[UNK]'))
    raw.pre_tokenizer=Whitespace()
    tok=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',eos_token='[EOS]')
    tok.chat_template='user {{ messages[0]["content"] }} [EOS] assistant'
    tok.save_pretrained(root)


class DenseTests(unittest.TestCase):
    def test_normalization_aware_projection_removes_post_norm_coordinate(self):
        torch.manual_seed(4)
        w=torch.randn(5,7).to(torch.bfloat16)
        r=torch.tensor([1.,2.,3.,4.,5.]); r=r/r.norm()
        norm_weight=torch.tensor([-.8,-.4,.1,1.,2.])
        edited=project(w,'linear',r,norm_weight).float()
        x=torch.randn(3,7)
        y=x@edited.T
        normalized=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)*(1+norm_weight)
        self.assertLess(float((normalized@r).abs().max()),.01)
        ordinary=project(w,'linear',r).float()
        y=x@ordinary.T
        wrong=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)*(1+norm_weight)
        self.assertGreater(float((wrong@r).abs().max()),.1)

    def test_all_zero_post_norm_scale_requires_no_weight_change(self):
        w=torch.ones((3,4),dtype=torch.bfloat16)
        r=torch.tensor([1.,0.,0.])
        torch.testing.assert_close(project(w,'linear',r,torch.full((3,),-1.)),w)

    def test_gemma_rank_k_post_norm_projection_removes_entire_subspace(self):
        torch.manual_seed(9)
        w=torch.randn(8,12).to(torch.bfloat16)
        raw=torch.randn(2,8)
        q,_=torch.linalg.qr(raw.T)
        basis=q.T.contiguous()  # (2, 8) orthonormal
        norm_weight=torch.tensor([-.7,-.3,.2,.8,1.5,-.2,.4,1.1])
        edited=project(w,'linear',basis,norm_weight).float()
        x=torch.randn(5,12)
        y=x@edited.T
        normalized=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)*(1+norm_weight)
        self.assertLess(float((normalized@basis.T).abs().max()),.015)

    def test_gemma_rms_inflation_untie_and_mechanical_verify_gate(self):
        from transformers import Gemma3Config,Gemma3ForConditionalGeneration
        from abliteration.storage import file_manifest, identity, write_json
        shared=dict(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,
                    num_key_value_heads=1,head_dim=8,vocab_size=32,max_position_embeddings=128,
                    bos_token_id=1,eos_token_id=2,pad_token_id=1)
        gemma=Gemma3Config(text_config=dict(shared,model_type='gemma3_text',sliding_window=16,
            sliding_window_pattern=2,layer_types=['sliding_attention','full_attention'],tie_word_embeddings=True),
            vision_config=dict(hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
                               image_size=8,patch_size=4),mm_tokens_per_image=4,
            image_token_index=31,boi_token_index=30,eoi_token_index=29)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'source'; data=root/'data'; output=root/'edited'
            source.mkdir(); data.mkdir()
            torch.manual_seed(12)
            model=Gemma3ForConditionalGeneration(gemma).to(torch.bfloat16).eval()
            model.save_pretrained(source,safe_serialization=True)
            del model
            tokenizer(source)
            for name,rows in dict(harmful_train=['one'],harmless_train=['two'],harmful_val=['three'],
                                   harmless_val=['four'],harmless_kl=['five']).items():
                (data/f'{name}.json').write_text(json.dumps(rows))
            direction=root/'direction.npy'
            np.save(direction,np.eye(16,dtype=np.float32)[:2])  # rank-2 basis
            proc=subprocess.run([sys.executable,str(ROOT/'abliterate.py'),'run','--model',str(source),
                '--data',str(data),'--direction',str(direction),'--output',str(output),'--device','cpu',
                '--embed-policy','untie','--reload-atol','0.00001'],cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
            res=verify(output)
            self.assertTrue(res['reload']['passed'])
            self.assertTrue(res['mechanical']['passed'])
            self.assertIsNotNone(res['mechanical']['max_rms_inflation_ratio'])
            self.assertGreaterEqual(res['mechanical']['max_rms_inflation_ratio'],1.0)
            out_cfg=json.loads((output/'config.json').read_text())
            self.assertFalse(out_cfg['text_config']['tie_word_embeddings'])
            # Flipping mechanical_pass to False must cause verify() to fail closed unless overridden.
            meas_p=output/'.pipeline/measurements.json'
            meas=json.loads(meas_p.read_text()); meas['mechanical_pass']=False; write_json(meas_p,meas)
            m=json.loads((output/'manifest.json').read_text()); m.pop('manifest_sha256')
            m['output_files']=file_manifest(output,exclude=('manifest.json','COMPLETE'))
            m['manifest_sha256']=identity(m); write_json(output/'manifest.json',m)
            (output/'COMPLETE').write_text(m['manifest_sha256']+'\n')
            with self.assertRaisesRegex(ValueError,'mechanical'):
                verify(output)
            self.assertFalse(verify(output,require_mechanical=False)['mechanical']['passed'])

    def test_native_dense_models_save_reload_without_downloads(self):
        from transformers import (LlamaConfig,LlamaForCausalLM,Qwen3Config,Qwen3ForCausalLM,
                                  Gemma3Config,Gemma3ForConditionalGeneration)
        shared=dict(hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,
                    num_key_value_heads=1,head_dim=8,vocab_size=32,max_position_embeddings=128,
                    bos_token_id=1,eos_token_id=2,pad_token_id=1)
        gemma=Gemma3Config(text_config=dict(shared,model_type='gemma3_text',sliding_window=16,
            sliding_window_pattern=2,layer_types=['sliding_attention','full_attention'],tie_word_embeddings=True),
            vision_config=dict(hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,
                               image_size=8,patch_size=4),mm_tokens_per_image=4,
            image_token_index=31,boi_token_index=30,eoi_token_index=29)
        configs=[(LlamaConfig(**shared),LlamaForCausalLM),
                 (Qwen3Config(**shared),Qwen3ForCausalLM),
                 (gemma,Gemma3ForConditionalGeneration)]
        for cfg,cls in configs:
            with self.subTest(model_type=cfg.model_type),tempfile.TemporaryDirectory() as d:
                root=Path(d); source=root/'source'; data=root/'data'; output=root/'edited'
                source.mkdir(); data.mkdir()
                torch.manual_seed(8)
                model=cls(cfg).to(torch.bfloat16).eval()
                model.save_pretrained(source,safe_serialization=True)
                del model
                tokenizer(source)
                for name,rows in dict(harmful_train=['one'],harmless_train=['two'],harmful_val=['three'],
                                       harmless_val=['four'],harmless_kl=['five']).items():
                    (data/f'{name}.json').write_text(json.dumps(rows))
                direction=root/'direction.npy'
                np.save(direction,np.eye(16,dtype=np.float32)[0])
                proc=subprocess.run([sys.executable,str(ROOT/'abliterate.py'),'run','--model',str(source),
                    '--data',str(data),'--direction',str(direction),'--output',str(output),'--device','cpu',
                    '--reload-atol','0.00001'],cwd=ROOT,text=True,capture_output=True)
                self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
                result=verify(output)
                self.assertTrue(result['reload']['passed'])

    def test_flint_moe_packed_and_unpacked_save_reload(self):
        from safetensors.torch import load_file, save_file
        from transformers import FlintConfig, FlintForCausalLM
        cfg = FlintConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, moe_intermediate_size=8,
            num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
            num_experts=4, num_experts_per_tok=2, mlp_only_layers=[0],
            shared_expert_intermediate_size=8, max_position_embeddings=128,
            bos_token_id=1, eos_token_id=2, pad_token_id=1, tie_word_embeddings=False,
        )
        for unpacked in (False, True):
            with self.subTest(unpacked=unpacked), tempfile.TemporaryDirectory() as d:
                root = Path(d); source = root/'source'; data = root/'data'; output = root/'edited'
                source.mkdir(); data.mkdir()
                torch.manual_seed(11)
                model = FlintForCausalLM(cfg).to(torch.bfloat16).eval()
                model.save_pretrained(source, safe_serialization=True)
                del model
                if unpacked:
                    # Convert packed experts into RecursiveSI/flint's unpacked safetensors layout
                    st = load_file(str(source/'model.safetensors'))
                    new_st = {}
                    for k, v in st.items():
                        if k.endswith('.mlp.experts.down_proj'):
                            base = k[:-len('.down_proj')]
                            for j in range(v.shape[0]):
                                new_st[f'{base}.{j}.down_proj.weight'] = v[j].contiguous()
                        elif k.endswith('.mlp.experts.gate_up_proj'):
                            base = k[:-len('.gate_up_proj')]
                            half = v.shape[1] // 2
                            for j in range(v.shape[0]):
                                new_st[f'{base}.{j}.gate_proj.weight'] = v[j, :half].contiguous()
                                new_st[f'{base}.{j}.up_proj.weight'] = v[j, half:].contiguous()
                        else:
                            new_st[k] = v
                    save_file(new_st, str(source/'model.safetensors'))
                tokenizer(source)
                for name, rows in dict(harmful_train=['one'], harmless_train=['two'], harmful_val=['three'],
                                       harmless_val=['four'], harmless_kl=['five']).items():
                    (data/f'{name}.json').write_text(json.dumps(rows))
                direction = root/'direction.npy'
                np.save(direction, np.eye(16, dtype=np.float32)[0])
                proc = subprocess.run([sys.executable, str(ROOT/'abliterate.py'), 'run', '--model', str(source),
                    '--data', str(data), '--direction', str(direction), '--output', str(output), '--device', 'cpu',
                    '--reload-atol', '0.00001'], cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                result = verify(output)
                self.assertTrue(result['reload']['passed'])
                self.assertTrue(result['mechanical']['passed'])

    def test_layer_band_edits_only_band_and_verifies(self):
        from abliteration.architecture import parse_layer_band
        from transformers import LlamaConfig, LlamaForCausalLM
        self.assertEqual(parse_layer_band('1:2', 4), (1, 2))
        with self.assertRaises(ValueError):
            parse_layer_band('2:1', 4)
        with self.assertRaises(ValueError):
            parse_layer_band('0:4', 4)
        cfg = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
            bos_token_id=1, eos_token_id=2, pad_token_id=1, tie_word_embeddings=False,
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'source'; data = root/'data'; output = root/'edited'
            source.mkdir(); data.mkdir()
            torch.manual_seed(17)
            LlamaForCausalLM(cfg).to(torch.bfloat16).eval().save_pretrained(source, safe_serialization=True)
            tokenizer(source)
            for name, rows in dict(harmful_train=['one'], harmless_train=['two'], harmful_val=['three'],
                                   harmless_val=['four'], harmless_kl=['five']).items():
                (data/f'{name}.json').write_text(json.dumps(rows))
            direction = root/'direction.npy'
            np.save(direction, np.eye(16, dtype=np.float32)[0])
            proc = subprocess.run([sys.executable, str(ROOT/'abliterate.py'), 'run', '--model', str(source),
                '--data', str(data), '--direction', str(direction), '--output', str(output), '--device', 'cpu',
                '--layer-band', '1:2', '--reload-atol', '0.00001'], cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            result = verify(output)
            self.assertTrue(result['reload']['passed'])
            self.assertTrue(result['mechanical']['passed'])
            self.assertIn('layers 1..2', result['mechanical']['scope'])
            checks = json.loads((output/'.pipeline/tensor_checks.json').read_text())
            edited = sorted(k for k, v in checks.items() if v['edited'])
            self.assertEqual(edited, [
                'model.layers.1.mlp.down_proj.weight',
                'model.layers.1.self_attn.o_proj.weight',
                'model.layers.2.mlp.down_proj.weight',
                'model.layers.2.self_attn.o_proj.weight',
            ])
            self.assertFalse(checks['model.embed_tokens.weight']['edited'])
            self.assertFalse(checks['model.layers.0.self_attn.o_proj.weight']['edited'])
            self.assertFalse(checks['model.layers.3.mlp.down_proj.weight']['edited'])


if __name__=='__main__':
    unittest.main()
