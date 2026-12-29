# train_grpo.py — E1 (standart GRPO) ve E2 (öğreterek öğrenmek GRPO) eğitimleri.
# Tek fark ödül fonksiyonu: E2'de doğru çözümlerin ilk T token'ını donuk öğrenci devam ettirir,
# öğrenci doğru cevaba ulaşırsa çözüm λ kadar ek puan alır.
import argparse
import glob
import inspect
import json
import os
import random

# TRL colocate modu tek GPU'da da dağıtık ortam değişkenleri bekler
for k, v in {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1",
             "MASTER_ADDR": "localhost", "MASTER_PORT": "12355"}.items():
    os.environ.setdefault(k, v)

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import (build_messages, chat_kwargs, last_boxed, is_correct, make_prefix,
                    prefix_leaks, load_jsonl, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["standard", "teach"], required=True)
p.add_argument("--model", required=True)
p.add_argument("--student", default=None)
p.add_argument("--train_file", required=True)
p.add_argument("--out_dir", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--max_steps", type=int, default=250)
p.add_argument("--num_gen", type=int, default=8)
p.add_argument("--prompts_per_step", type=int, default=8)
p.add_argument("--grad_accum", type=int, default=4)
p.add_argument("--max_completion", type=int, default=768)
p.add_argument("--lam", type=float, default=0.5)
p.add_argument("--lam_wrong", type=float, default=0.0)  # v5: yanlış çözümlere kısmi öğrenci puanı ağırlığı (0 = kapalı)
p.add_argument("--t_frac", type=float, default=0.5)
p.add_argument("--student_k", type=int, default=1)
p.add_argument("--student_frac", type=float, default=1.0)
p.add_argument("--student_max_new", type=int, default=512)
p.add_argument("--student_bs", type=int, default=32)
p.add_argument("--format_penalty", type=float, default=0.1)
p.add_argument("--vllm_util", type=float, default=0.3)
p.add_argument("--save_steps", type=int, default=25)
p.add_argument("--lora_r", type=int, default=16)
a = p.parse_args()
set_seed(a.seed)
os.makedirs(a.out_dir, exist_ok=True)
json.dump(vars(a), open(os.path.join(a.out_dir, "run_args.json"), "w"), indent=2)

# ------------------------------------------------------------------ veri
rows = load_jsonl(a.train_file)
ds = Dataset.from_list([{"prompt": build_messages(r["problem"]), "answer": r["answer"],
                         "problem": r["problem"]} for r in rows]).shuffle(seed=a.seed)


def _text(c):  # konuşma formatında completion = [{"role": "assistant", "content": ...}]
    return c[0]["content"] if isinstance(c, list) else c


# ------------------------------------------------------------------ ödüller
def correctness_reward(completions, answer, **kw):
    return [1.0 if is_correct(_text(c), g) else 0.0 for c, g in zip(completions, answer)]


def format_reward(completions, **kw):
    return [0.0 if last_boxed(_text(c)) is not None else -a.format_penalty for c in completions]


class StudentScorer:
    """Donuk (eğitilmeyen) öğrenci model. HF generate ile toplu, greedy devam üretir."""

    def __init__(self, name):
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda").eval()
        self.kw = chat_kwargs(name)

    @torch.no_grad()
    def success(self, problems, prefixes, golds):
        texts = [self.tok.apply_chat_template(build_messages(pb), tokenize=False,
                                              add_generation_prompt=True, **self.kw) + pre
                 for pb, pre in zip(problems, prefixes)]
        scores = []
        for s in range(0, len(texts), a.student_bs):
            chunk = texts[s:s + a.student_bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            gen_kw = dict(max_new_tokens=a.student_max_new, pad_token_id=self.tok.pad_token_id)
            if a.student_k > 1:
                gen_kw.update(do_sample=True, temperature=0.7, num_return_sequences=a.student_k)
            else:
                gen_kw.update(do_sample=False)
            out = self.model.generate(**enc, **gen_kw)
            conts = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for j in range(len(chunk)):
                ks = conts[j * a.student_k:(j + 1) * a.student_k]
                idx = s + j
                scores.append(sum(is_correct(prefixes[idx] + c, golds[idx]) for c in ks) / a.student_k)
        return scores


scorer = StudentScorer(a.student) if a.mode == "teach" else None


def student_reward(completions, answer, problem, **kw):
    texts = [_text(c) for c in completions]
    rewards = [0.0] * len(texts)
    cand = []
    for i, (t, g, pb) in enumerate(zip(texts, answer, problem)):
        ok = is_correct(t, g)
        if not ok and a.lam_wrong <= 0:  # v1-v4: yanlış çözüm öğretici sayılmaz, öğrenci çağrılmaz
            continue
        pre, T, L = make_prefix(scorer.tok, t, a.t_frac)
        if prefix_leaks(pre):     # önek cevabı sızdırıyorsa ödül yok
            continue
        cand.append((i, pb, pre, g, ok))
    if a.student_frac < 1.0 and cand:
        cand = random.sample(cand, max(1, int(len(cand) * a.student_frac)))
    if cand:
        sc = scorer.success([c[1] for c in cand], [c[2] for c in cand], [c[3] for c in cand])
        for (i, _, _, _, ok), s in zip(cand, sc):
            # doğru çözüm: s (ağırlık λ) | yanlış çözüm (v5): s · lam_wrong/λ → etkin ağırlık lam_wrong
            rewards[i] = float(s) if ok else float(s) * a.lam_wrong / a.lam
        log_metric = kw.get("log_metric")
        if callable(log_metric):
            try:
                log_metric("student/success_on_scored", sum(sc) / len(sc))
                log_metric("student/scored_frac", len(cand) / len(texts))
                wr = [s for (_, _, _, _, ok), s in zip(cand, sc) if not ok]
                if wr:
                    log_metric("student/success_on_wrong", sum(wr) / len(wr))
            except Exception:
                pass
    return rewards


reward_funcs = [correctness_reward, format_reward]
weights = [1.0, 1.0]
if a.mode == "teach":
    reward_funcs.append(student_reward)
    weights.append(a.lam)

# ------------------------------------------------------------------ model + config
tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
completions_per_step = a.prompts_per_step * a.num_gen
assert completions_per_step % a.grad_accum == 0

cfg = dict(output_dir=a.out_dir, seed=a.seed, learning_rate=a.lr, max_steps=a.max_steps,
           per_device_train_batch_size=completions_per_step // a.grad_accum,
           gradient_accumulation_steps=a.grad_accum, num_generations=a.num_gen,
           max_completion_length=a.max_completion, temperature=1.0, beta=0.0,
           lr_scheduler_type="constant_with_warmup", warmup_ratio=0.03, max_grad_norm=1.0,
           bf16=True, gradient_checkpointing=True, logging_steps=1,
           save_strategy="steps", save_steps=a.save_steps, report_to="none",
           use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_util,
           reward_weights=weights, log_completions=False)
if chat_kwargs(a.model):
    cfg["chat_template_kwargs"] = chat_kwargs(a.model)
# TRL sürümleri arasında parametre adları değişebiliyor: tanınmayanları at ve yazdır
valid = inspect.signature(GRPOConfig.__init__).parameters
dropped = [k for k in cfg if k not in valid]
if dropped:
    print("UYARI — bu TRL sürümünde olmayan parametreler atlandı:", dropped)
args = GRPOConfig(**{k: v for k, v in cfg.items() if k in valid})

peft_cfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                      target_modules="all-linear", task_type="CAUSAL_LM")

trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_funcs,
                      args=args, train_dataset=ds, peft_config=peft_cfg)

ckpts = sorted(glob.glob(os.path.join(a.out_dir, "checkpoint-*")), key=lambda x: int(x.split("-")[-1]))
trainer.train(resume_from_checkpoint=ckpts[-1] if ckpts else None)  # Colab koparsa kaldığı yerden devam

trainer.save_model(os.path.join(a.out_dir, "final"))
with open(os.path.join(a.out_dir, "log_history.json"), "w") as f:
    json.dump(trainer.state.log_history, f, indent=1)
print("BİTTİ:", a.out_dir)
