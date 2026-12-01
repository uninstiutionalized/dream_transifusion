#!/usr/bin/env python3
import argparse,json,time
from pathlib import Path
import torch
from online_degrade_pairs.audio_file_dataset import load_audio,convert_channels
from enhance_dream.audio_backend import build_s3_tokenizer_target,build_longcat_semantic_target
from enhance_dream.device import resolve_device,set_device

p=argparse.ArgumentParser(); p.add_argument('--backend',choices=('s3_sense','longcat_semantic'),required=True); p.add_argument('--inference-dir',type=Path,required=True); p.add_argument('--clean-dir',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
dev=set_device(resolve_device('npu:0'))
ns=argparse.Namespace(device='npu:0',audio_codebook_size=4096 if a.backend=='s3_sense' else 8192,audio_token_rate=50.0 if a.backend=='s3_sense' else 1000.0/60.0,sample_rate=24000,s3tokenizer_download_root=None,s3tokenizer_model_name=None,longcat_root='/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec',longcat_encoder_config=None,longcat_encoder_ckpt='/aistor/sjtu/hpc_stor01/home/chenguanyu/CGY_WORK/code/LongCat-Audio-Codec/ckpts/LongCatAudioCodec_encoder.pt')
tok=build_s3_tokenizer_target(ns) if a.backend=='s3_sense' else build_longcat_semantic_target(ns)
clean={x.stem:x for x in a.clean_dir.glob('fileid_*.*')}; files=sorted(a.inference_dir.glob('shard*/fileid_*.tokens.json'))
total=correct=compared=length_equal=0; per=[]
for f in files:
 d=json.loads(f.read_text()); pred=d['token_ids']; pred=pred[0] if pred and isinstance(pred[0],list) else pred; stem=f.name.split('.tokens.json')[0]; cp=clean.get(stem)
 if cp is None: continue
 w,sr=load_audio(str(cp)); w=convert_channels(w,1).to(dev); codes,lens=tok.encode_wav_with_lengths(w,sample_rate=sr); gt=codes[0,:int(lens[0])].detach().cpu().tolist(); n=min(len(pred),len(gt)); c=sum(int(x==y) for x,y in zip(pred[:n],gt[:n])); total+=1; correct+=c; compared+=n; length_equal+=int(len(pred)==len(gt)); per.append({'id':stem,'accuracy':c/max(n,1),'pred_len':len(pred),'gt_len':len(gt)})
 a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps({'backend':a.backend,'files':total,'compared_tokens':compared,'correct_tokens':correct,'token_accuracy':correct/max(compared,1),'length_equal_files':length_equal,'per_file':per},indent=2))
 print(json.dumps({'files':total,'token_accuracy':correct/max(compared,1),'length_equal_files':length_equal}))
