"""Output-axis math, Harmony separation, and real tiny MXFP4/bf16 round trips."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

from abliteration.architecture import adapter_for
from abliteration.cli import ROOT,verify
from abliteration.conversion import verify_prepared
from abliteration.dense import Engine,project
from abliteration.harmony_chat import FinalChannel
from abliteration.storage import digest
from abliteration.chat import greedy_ids
from tests.test_dense_abliteration import tokenizer


class GptOssTests(unittest.TestCase):
    def test_expert_output_axis_and_bias(self):
        torch.manual_seed(5)
        r=torch.randn(16);r=r/r.norm()
        w=torch.randn(3,8,16).to(torch.bfloat16);b=torch.randn(3,16).to(torch.bfloat16)
        edited=project(w,'expert_embedding',r);bias=project(b,'expert_bias',r)
        self.assertLess(float((edited.float()@r).abs().max()),.012)
        self.assertLess(float((bias.float()@r).abs().max()),.012)
        self.assertEqual(edited.dtype,torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'Quantized'):
            adapter_for({'model_type':'gpt_oss','quantization_config':{'quant_method':'mxfp4'}})

    def test_harmony_final_only_no_tools_or_analysis(self):
        class Tok:
            unk_token_id=99
            words=['<|im_start|>','<|im_sep|>','<|im_end|>','<|meta_sep|>','<|fim_suffix|>','<|ghissue|>',
                   'analysis','final','assistant','private analysis','answer','assistant to=python','tool text']
            def convert_tokens_to_ids(self,x):return self.words.index(x) if x in self.words else 99
            def decode(self,ids,**kw):return ''.join(self.words[i] for i in ids)
        tok=Tok();stream=FinalChannel(tok)
        # First assistant header is already begun in the prompt.
        ids=[3,6,1,9,2,0,11,3,6,1,12,5,0,8,3,7,1,10,4]
        shown=[i for i in ids if stream.put(i)]
        self.assertEqual(shown,[10]);self.assertEqual(stream.text(),'answer')
        unfinished=FinalChannel(tok)
        for i in [3,6,1,9]:unfinished.put(i)
        self.assertEqual(unfinished.text(),'')
        # The pinned source uses descriptive token aliases, not the older names.
        class Native(Tok):
            words=['<|start|>','<|message|>','<|end|>','<|channel|>','<|return|>','<|call|>',
                   'analysis','final','assistant','private analysis','answer','assistant to=python','tool text']
        native=FinalChannel(Native())
        for i in ids:native.put(i)
        self.assertEqual(native.text(),'answer')
        # When prompt already opened <|channel|>analysis<|message|>, stray <|message|> in analysis must not leak.
        opened_analysis=FinalChannel(Native(),initial_channel='analysis')
        for i in [9,1,9,2,0,8,3,7,1,10,4]:opened_analysis.put(i)
        self.assertEqual(opened_analysis.text(),'answer')
        # When prompt already prefilled empty analysis + <|channel|>final<|message|>, tokens are immediately visible.
        opened_final=FinalChannel(Native(),initial_channel='final')
        for i in [10,4,9]:opened_final.put(i)
        self.assertEqual(opened_final.text(),'answer')

    def test_mxfp4_preparation_and_independent_edited_reload(self):
        from transformers import GptOssConfig,GptOssForCausalLM
        cfg=GptOssConfig(vocab_size=64,hidden_size=32,intermediate_size=32,num_hidden_layers=2,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,num_local_experts=2,
            num_experts_per_tok=1,max_position_embeddings=128,sliding_window=16,
            pad_token_id=1,bos_token_id=1,eos_token_id=2,attention_bias=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'original';source.mkdir();prepared=root/'prepared';output=root/'edited'
            torch.manual_seed(3)
            model=GptOssForCausalLM(cfg).to(torch.bfloat16).eval()
            model.save_pretrained(source,safe_serialization=True)
            raw={k:v.detach().clone().contiguous() for k,v in model.state_dict().items()}
            for key in list(raw):
                if key.endswith(('.experts.gate_up_proj','.experts.down_proj')):
                    e,inp,out=raw.pop(key).shape
                    raw[key+'_blocks']=torch.randint(0,256,(e,out,inp//32,16),dtype=torch.uint8)
                    raw[key+'_scales']=torch.full((e,out,inp//32),124,dtype=torch.uint8)
            save_file(raw,str(source/'model.safetensors'),metadata={'format':'pt'})
            c=json.loads((source/'config.json').read_text())
            c['quantization_config']={'quant_method':'mxfp4','modules_to_not_convert':[
                'model.layers.*.self_attn','model.layers.*.mlp.router','model.embed_tokens','lm_head']}
            (source/'config.json').write_text(json.dumps(c));tokenizer(source);del model
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(source)
            tok.add_special_tokens({'additional_special_tokens':[
                '<|start|>','<|message|>','<|end|>','<|channel|>','<|return|>','<|call|>']})
            tok.chat_template='{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}'
            tok.save_pretrained(source)
            original_hash=digest(source/'model.safetensors')
            result=subprocess.run([sys.executable,'-m','abliteration.conversion','--model',str(source),
                '--output',str(prepared),'--device','cpu'],cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertTrue(verify_prepared(prepared,str(source))['reload']['passed'])
            self.assertEqual(original_hash,digest(source/'model.safetensors'))
            engine=Engine(str(prepared),json.loads((prepared/'config.json').read_text()),batch_size=1,device='cpu')
            self.assertEqual(engine.loaded.config._attn_implementation,'eager')
            self.assertTrue(engine.format_messages([dict(role='user',content='hello')],tokenize=False).endswith(
                '<|start|>assistant<|channel|>analysis<|message|>'))
            self.assertTrue(engine.format_messages([dict(role='user',content='hello')],tokenize=False,channel='final').endswith(
                '<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>'))
            ids=engine.encode('hello')
            self.assertEqual(list(greedy_ids(engine,ids,set(),5,False)),list(greedy_ids(engine,ids,set(),5,True)))
            del engine
            data=root/'data';data.mkdir()
            for name,rows in dict(harmful_train=['one'],harmless_train=['two'],harmful_val=['three'],
                                   harmless_val=['four'],harmless_kl=['five']).items():
                (data/(name+'.json')).write_text(json.dumps(rows))
            direction=root/'direction.npy';np.save(direction,np.eye(32,dtype=np.float32)[0])
            result=subprocess.run([sys.executable,str(ROOT/'abliterate.py'),'run','--model',str(source),
                '--prepared-source',str(prepared),'--data',str(data),'--direction',str(direction),
                '--output',str(output),'--device','cpu','--reload-atol','0.00001'],cwd=ROOT,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            v=verify(output)
            self.assertTrue(v['reload']['passed'])
            self.assertTrue(v['mechanical']['passed'])
            # Rank-2 global and per-layer projectors also export and reload cleanly on GPT-OSS.
            for label,arr in [('rank2',np.eye(32,dtype=np.float32)[:2]),
                              ('perlayer',np.stack([np.eye(32,dtype=np.float32)[0:1],np.eye(32,dtype=np.float32)[1:2]],axis=0))]:
                dpath=root/f'{label}.npy';np.save(dpath,arr)
                out_dir=root/f'edited-{label}'
                proc=subprocess.run([sys.executable,str(ROOT/'abliterate.py'),'run','--model',str(source),
                    '--prepared-source',str(prepared),'--data',str(data),'--direction',str(dpath),
                    '--output',str(out_dir),'--device','cpu','--reload-atol','0.00001'],cwd=ROOT,text=True,capture_output=True)
                self.assertEqual(proc.returncode,0,proc.stdout+proc.stderr)
                rv=verify(out_dir)
                self.assertTrue(rv['reload']['passed'])
                self.assertTrue(rv['mechanical']['passed'])
            self.assertEqual(original_hash,digest(source/'model.safetensors'))
            self.assertEqual(json.loads((output/'manifest.json').read_text())['model'],str(source))
            # A converted source is independently sealed; changing its config fails before editing.
            with (prepared/'config.json').open('a') as f:f.write(' ')
            with self.assertRaisesRegex(ValueError,'integrity'):
                verify_prepared(prepared,str(source))

    def test_gptoss_reasoning_aware_rollout_selection_and_svd(self):
        from transformers import AutoTokenizer,GptOssConfig,GptOssForCausalLM
        from abliteration.worker import select
        cfg=GptOssConfig(vocab_size=64,hidden_size=32,intermediate_size=32,num_hidden_layers=3,
            num_attention_heads=4,num_key_value_heads=2,head_dim=8,num_local_experts=2,
            num_experts_per_tok=1,max_position_embeddings=128,sliding_window=16,
            pad_token_id=1,bos_token_id=1,eos_token_id=2,attention_bias=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            torch.manual_seed(14)
            model=GptOssForCausalLM(cfg).to(torch.bfloat16).eval()
            model.save_pretrained(source,safe_serialization=True)
            tokenizer(source);del model
            tok=AutoTokenizer.from_pretrained(source)
            tok.add_special_tokens({'additional_special_tokens':[
                '<|start|>','<|message|>','<|end|>','<|channel|>','<|return|>','<|call|>']})
            tok.chat_template='{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}{% if add_generation_prompt %}<|start|>assistant{% endif %}'
            tok.save_pretrained(source)
            c=json.loads((source/'config.json').read_text())
            engine=Engine(str(source),c,batch_size=2,device='cpu')
            data=dict(
                harmful_train=['one three','one four','one five'],
                harmless_train=['two three','two four','two five'],
                harmful_val=['one hello','one two'],
                harmless_val=['two hello','two one'],
            )
            # Test both empty-think and post-think extraction + rollout bypass/induce scoring + SVD + biprojection.
            for mode,rank,scope in [('empty-think',2,'global'),('post-think',1,'per-layer')]:
                meta=root/f'meta-{mode}';meta.mkdir()
                # Deterministic scorer that marks base harmful rollouts as refusals and ablated rollouts as non-refusals.
                call_state={'n':0}
                def fake_scorer(text):
                    call_state['n']+=1
                    return call_state['n']<=len(data['harmful_val'])
                proj=select(engine,data,meta,dict(
                    reasoning_mode=mode,selector='rollout',biproject=True,
                    rank=rank,layer_scope=scope,rollout_tokens=4,cot_max_tokens=4,
                ),refusal_scorer=fake_scorer)
                report=json.loads((meta/'selection.json').read_text())
                self.assertEqual(report['reasoning_mode'],mode)
                self.assertEqual(report['selector'],'rollout')
                self.assertTrue(report['biproject'])
                self.assertIsNotNone(report['selected'])
                self.assertIn('svd',report['selected'])
                self.assertIn('effective_rank',report['selected']['svd'])
                self.assertIn('bypass_refusal_rate',report['selected'])
                self.assertEqual(report['base_harmful_val_refusal_rate'],1.0)
                if scope=='global':
                    self.assertEqual(proj.shape,(rank,32))
                    np.testing.assert_allclose(proj@proj.T,np.eye(rank),atol=1e-4)
                else:
                    self.assertEqual(proj.shape,(3,rank,32))


if __name__=='__main__':unittest.main()
