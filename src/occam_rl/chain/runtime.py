"""Batch policy decoding and serialized NF4 judging on a single local GPU.

Transformers EOS lists and max_length include the prompt in the sequence bound.
https://huggingface.co/docs/transformers/main_classes/text_generation
"""

import time
from contextlib import contextmanager

from ..models import QwenJudge, assert_gpu_model, clear_gpu, generation_eos_ids, parked_policy


def completion(padded, eos):
    """Strip only transport padding after EOS. Repetition never terminates generation."""
    end = next((i+1 for i, t in enumerate(padded) if t in eos), None)
    tokens = padded[:end]
    loop = any(tokens[i-4*n:i] == tokens[i-n:i]*4
               for i in range(64, len(tokens)+1, 8) for n in range(16, min(64, i//4)+1))
    return tokens, "eos" if end else "context", loop


class BatchStream:
    """Mirror generated token IDs for every row in real time, then decode losslessly."""

    def __init__(self, log, tokenizer=None):
        self.log, self.prompt, self.tokenizer = log, True, tokenizer

    def put(self, tensor):
        if self.prompt:
            self.prompt = False
        else:
            ids = tensor.flatten().tolist()
            fragments = [self.tokenizer.decode([i]) for i in ids] if self.tokenizer else None
            self.log.emit("batch_tokens", ids=ids, text=fragments)

    def end(self):
        self.log.emit("batch_end")


def generate_batch(model, tokenizer, prompts, cfg, log, *, sample, draw=None):
    """Use all remaining context. The same template and EOS rules apply to all arms."""
    import torch
    assert_gpu_model(model)
    encoded = [tokenizer.apply_chat_template(p, tokenize=True, add_generation_prompt=True,
               enable_thinking=cfg["policy_thinking"], return_dict=False) for p in prompts]
    width = max(map(len, encoded))
    if width >= cfg["sequence_window"]:
        raise ValueError(f"Full prompt exceeds the profiled context ({width})")
    eos = generation_eos_ids(model, tokenizer)
    padded = tokenizer.pad({"input_ids": encoded}, padding=True, return_tensors="pt",
                           return_attention_mask=True).to("cuda")
    log.emit("llm_prompt", role="policy", messages=prompts, prompt_ids=encoded,
             thinking=cfg["policy_thinking"], eos_token_ids=eos, sample=sample, width=width, **(draw or {}))
    sampling = dict(do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"],
                    top_k=cfg["top_k"], min_p=0.) if sample else dict(do_sample=False)
    start = time.monotonic()
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            if draw is not None:
                # Restart the shared stream only for sampled evaluation batches.
                # https://docs.pytorch.org/docs/2.14/generated/torch.cuda.manual_seed_all.html
                if not sample or any(sampling[k] != draw[k] for k in ("top_k", "top_p", "temperature")):
                    raise ValueError("Unexpected one-draw sampling parameters")
                torch.cuda.manual_seed_all(draw["draw_seed"])
            output = model.generate(input_ids=padded.input_ids, attention_mask=padded.attention_mask,
                max_new_tokens=cfg["sequence_window"] - width, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos, repetition_penalty=1., use_cache=True, streamer=BatchStream(log, tokenizer),
                **sampling)
        rows = []
        for i, sequence in enumerate(output[:, width:].tolist()):
            ids, stop, loop = completion(sequence, eos)
            if stop != "eos" and len(ids)+width != cfg["sequence_window"]:
                raise RuntimeError("Unexpected generation stop before EOS or context exhaustion")
            result = dict(prompt_ids=encoded[i], completion_ids=ids, stop=stop, repeated=loop,
                          trace=tokenizer.decode(ids, skip_special_tokens=False), tokens=len(ids),
                          batch_seconds=time.monotonic()-start)
            log.emit("llm_output", role="policy", index=i, **result)
            rows.append(result)
        return rows
    finally:
        model.train(training)


class SerializedJudge:
    """Keep inactive NF4 weights in RAM instead of re-quantizing for every group."""

    def __init__(self, cfg, log):
        self.runtime = QwenJudge(cfg, log)
        self.loaded = False

    @contextmanager
    def active(self, policy):
        """Only compute on CUDA, with policy weights and RNG restored after judging."""
        with parked_policy(policy):
            if self.loaded:
                self.runtime.model.to("cuda")
            else:
                self.runtime.__enter__()
                self.loaded = True
            assert_gpu_model(self.runtime.model)
            try:
                yield self.runtime
            finally:
                self.runtime.model.to("cpu")
                clear_gpu()

    def close(self):
        if self.loaded:
            self.runtime.__exit__(None, None, None)
            self.loaded = False
