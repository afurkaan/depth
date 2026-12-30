"""Binoculars (Hans et al., 2024) and Fast-DetectGPT with two models (Bao et al., 2024), for one text.

Both models read the same tokens. The performer (Llama-2-7B-chat) rates the text, the observer (Llama-2-7B)
says what was to be expected at every position:

  ll      log-probability of the actual token under the performer
  cross   cross-entropy between the observer's and the performer's prediction
  var     variance of the performer's log-probability under the observer's prediction

  binoculars   = - mean(-ll) / mean(cross)
  fastdetect2  = (sum ll + sum cross) / sqrt(sum var)

Higher = AI. No training and no reference texts. The models run in 4-bit with fp32 arithmetic, the papers did not.
"""
import torch

MAX_TOKENS, MIN_TOKENS = 512, 10


@torch.inference_mode()
def scores(observer, performer, tokenizer, text):
    """({"binoculars": x, "fastdetect2": y}, number of scored tokens); no scores for a text that is too short.
    The two models may be on two cards."""
    ids = tokenizer(text, truncation=True, max_length=MAX_TOKENS)["input_ids"]           # begins with the start token
    if len(ids) - 1 < MIN_TOKENS:
        return {}, len(ids) - 1
    predict = lambda model: model(input_ids=torch.tensor([ids], device=model.device)).logits[0, :-1].float()
    logp = torch.log_softmax(predict(performer), -1)
    p = torch.softmax(predict(observer), -1).to(logp.device)
    ll = logp.gather(1, torch.tensor(ids[1:], device=logp.device)[:, None]).squeeze(1).double()
    cross = -(p * logp).sum(1)
    var = ((p * logp.square()).sum(1) - cross.square()).clamp_(min=0).double().sum()
    cross = cross.double()
    return {"binoculars": float(ll.mean() / cross.mean()), "fastdetect2": float((ll.sum() + cross.sum()) / var.sqrt())}, len(ll)
