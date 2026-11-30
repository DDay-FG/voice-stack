#!/usr/bin/env python3
"""Local MLX file transcription with timestamped speaker labels and bounded chunks."""
from __future__ import annotations
import argparse
import json
import time
import sys
import subprocess
import tempfile
from pathlib import Path
from huggingface_hub.constants import HF_HUB_CACHE
import mlx.core as mx
import soundfile as sf
import numpy as np
from mlx_audio.stt import load
from speechAlignment import align_chronologically, assign_speakers

DEFAULT_MODEL = 'nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B'
DEFAULT_REVISION = 'c17667641642c4265ff2b7037dd101b7d4567634'
MODEL_REVISIONS = {DEFAULT_MODEL: DEFAULT_REVISION, 'nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4': '66c6adc4020179567074d0399cda2a4eeb2bb347'}
DIARIZATION_MODEL = 'mlx-community/Nemotron-3-Diarization'
DIARIZATION_REVISION = '59ed2dbfc1346dcea9d423c71306a3a2499c568f'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--text', action='store_true', help='Print only the transcript to stdout')
    parser.add_argument('--language', default='auto')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--quality-model', help='Explicit quality model override')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float)
    parser.add_argument('--chunk-seconds', type=float, default=600)
    parser.add_argument('--max-tokens', type=int, default=16384)
    parser.add_argument('--speculative', action='store_true')
    args=parser.parse_args()
    args.model=args.quality_model or (DEFAULT_MODEL if args.model in ('default','local','voice-stack') else args.model)
    if args.chunk_seconds<=0 or args.chunk_seconds>3600:
        parser.error('--chunk-seconds must be in (0, 3600]')
    if not args.output and not args.text:
        parser.error('provide --output or --text')
    if args.output and args.output.exists():
        parser.error('output already exists; choose a new path')
    temporary=tempfile.TemporaryDirectory(prefix='voiceQuality')
    normalized=Path(temporary.name)/'audio.wav'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(args.audio),'-ar','16000','-ac','1',str(normalized)],check=True)
    info=sf.info(normalized)
    end=min(args.end if args.end is not None else info.duration,info.duration)
    if not 0<=args.start<end:
        parser.error('require 0 <= start < end <= audio duration')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
    mx.set_cache_limit(512*1024*1024)
    print('Loading',args.model,flush=True,file=sys.stderr)
    revision=MODEL_REVISIONS.get(args.model)
    cached=Path(HF_HUB_CACHE)/('models--'+args.model.replace('/','--'))/'snapshots'/revision if revision else None
    source=cached if cached and (cached/'config.json').is_file() else args.model
    model=load(source,strict=True,**({'revision':revision} if revision and isinstance(source,str) else {}))
    diarizer=None
    if args.output:
        from mlx_audio.vad import load as load_diarizer
        diarizer=load_diarizer(DIARIZATION_MODEL,revision=DIARIZATION_REVISION,strict=True)
    print('Model ready',flush=True,file=sys.stderr)
    record={'audio':str(args.audio.resolve()),'model':args.model,'model_revision':MODEL_REVISIONS.get(args.model),'sample_rate':16000,
            'speaker_scope':'IDs are local to each chunk; at most eight speakers per chunk; establish identity separately',
            'diarization_model':DIARIZATION_MODEL if args.output else None,
            'diarization_revision':DIARIZATION_REVISION if args.output else None,
            'chunks':[]}
    start=args.start
    while start<end:
        stop=min(start+args.chunk_seconds,end)
        if stop<end:
            radius=min(5,args.chunk_seconds/4)
            lo=max(start,stop-radius);hi=min(end,start+3600,stop+radius)
            boundary_audio,_=sf.read(normalized,start=round(lo*16000),stop=round(hi*16000),dtype='float32')
            frame=4000
            energy=[np.mean(boundary_audio[i:i+frame]**2) for i in range(0,len(boundary_audio)-frame+1,frame)]
            if energy:stop=lo+(int(np.argmin(energy))+.5)*frame/16000
        waveform,sr=sf.read(normalized,start=round(start*16000),stop=round(stop*16000),dtype='float32')
        began=time.monotonic()
        print(f'Transcribing {start:.2f}-{stop:.2f}',flush=True,file=sys.stderr)
        audio=mx.array(waveform)
        result=model.generate(audio,task='saa',word_timestamps=False,
                              temperature=0,max_tokens=args.max_tokens,
                              speculative=args.speculative,enable_thinking=False,language=None if args.language=='auto' else args.language)
        segments=None
        if args.output and result.finish_reason!='length':
            words=align_chronologically(model,audio,result.text,args.language if args.language!='auto' else None)
            segments=assign_speakers(words,diarizer.generate(audio).segments)
        chunk={'start':start,'end':stop,'seconds':round(time.monotonic()-began,3),
               'finish_reason':result.finish_reason,'text':result.text,
               'segments':segments,'generation_tokens':result.generation_tokens}
        record['chunks'].append(chunk)
        if args.output:
            args.output.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
        print(f"Saved {len(segments or [])} words; finish={result.finish_reason}; {chunk['seconds']}s",flush=True,file=sys.stderr)
        if result.finish_reason=='length':
            raise RuntimeError('Output token budget reached; retry this chunk at shorter duration')
        mx.clear_cache()
        start=stop
    if args.text:
        import re
        print(' '.join(re.sub(r'<spk:\d+>', '', c['text']).strip() for c in record['chunks']))
    else:
        print('Complete',args.output,flush=True,file=sys.stderr)
    temporary.cleanup()

if __name__=='__main__':main()
