"""Chronological CTC alignment followed by independent speaker assignment."""
from __future__ import annotations
import re


def align_chronologically(model, audio, text, language=None):
    """Keep generated token order when model speaker tags change identity."""
    import numpy as np
    from mlx_audio.stt.models.nemotron_transcribe.timestamps import align_words

    _, states, probabilities = model.perception(audio, return_alignment=True)
    plain = re.sub(r'<spk:\d+>', '', text)
    # A single all-active alignment stream avoids incorrect per-speaker ordering.
    activity = np.ones((probabilities.shape[1], 1), dtype=np.float32)
    return align_words(
        plain, model._alignment_tokenizer, model.ctc_timestamp,
        states, activity, audio.shape[0] / model.sample_rate,
        model.config.pe_encoder_config, language=language,
        special_tokens=model._tokenizer.all_special_tokens,
        speaker_frame_seconds=model.config.processor_config.hop_length/model.sample_rate,
    )


def assign_speakers(words, turns):
    """Assign by greatest temporal overlap; mark unaligned words explicitly."""
    result=[]
    for word in words:
        candidates=[(max(0, min(word['end'], turn.end)-max(word['start'], turn.start)),turn.speaker)
                    for turn in turns if turn.end>=word['start'] and turn.start<=word['end']]
        match=max(candidates,key=lambda item:item[0]) if candidates else None
        point_match=next((turn.speaker for turn in turns if word['start']==word['end'] and turn.start<=word['start']<=turn.end),None)
        result.append({**word,'speaker':match[1] if match and match[0]>0 else point_match})
    return result
