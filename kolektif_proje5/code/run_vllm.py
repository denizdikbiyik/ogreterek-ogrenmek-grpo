# run_vllm.py — vLLM ile toplu üretim. Her çağrı AYRI bir süreçtir (vLLM belleği süreç bitince temizce boşalır).
#   --mode eval    : modeli bir soru kümesinde çözdürür (E0/E1/E2 testi ve zorluk filtresi için n>1 örnekleme)
#   --mode student : öğretmen çözümlerinin ilk T token'ını öğrenciye verip devam ettirir (pilot + test metriği)
import argparse
import gc
import json
import os
import time

from common import (build_messages, chat_kwargs, last_boxed, answers_equal, is_correct,
                    make_prefix, prefix_leaks, load_jsonl, save_jsonl, set_seed)


def merge_adapter(base, adapter, out_dir):
    """LoRA adaptörünü base modele birleştirip vLLM'in okuyabileceği tam model olarak kaydeder."""
    if os.path.exists(os.path.join(out_dir, "config.json")):
        return out_dir
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    del m
    gc.collect()
    return out_dir


def render(tok, model_name, problems, prefixes=None):
    kw = chat_kwargs(model_name)
    out = []
    for i, p in enumerate(problems):
        s = tok.apply_chat_template(build_messages(p), tokenize=False, add_generation_prompt=True, **kw)
        if prefixes is not None:
            s += prefixes[i]
        out.append(s)
    return out


def make_llm(path, util, max_len, seed):
    from vllm import LLM
    return LLM(model=path, dtype="bfloat16", gpu_memory_utilization=util,
               max_model_len=max_len, seed=seed)


def mode_eval(a):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    data = load_jsonl(a.data)
    if a.limit:
        data = data[:a.limit]
    path = merge_adapter(a.base, a.adapter, a.merged_dir) if a.adapter else a.base
    tok = AutoTokenizer.from_pretrained(path)
    llm = make_llm(path, a.gpu_util, a.max_len, a.seed)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=1.0,
                        max_tokens=a.max_tokens, seed=a.seed)
    t0 = time.time()
    outs = llm.generate(render(tok, a.base, [r["problem"] for r in data]), sp)
    dt = time.time() - t0
    rows = []
    for r, o in zip(data, outs):
        for k, c in enumerate(o.outputs):
            pred = last_boxed(c.text)
            rows.append({"unique_id": r["unique_id"], "subject": r.get("subject"), "level": r.get("level"),
                         "problem": r["problem"], "answer": r["answer"], "sample": k,
                         "completion": c.text, "pred": pred, "has_boxed": pred is not None,
                         "correct": answers_equal(pred, r["answer"]),
                         "n_tokens": len(c.token_ids), "finish": c.finish_reason})
    save_jsonl(rows, a.out)
    first = [x for x in rows if x["sample"] == 0]
    summ = {"name": a.name, "model": a.base, "adapter": a.adapter, "n_questions": len(data), "n_samples": a.n,
            "temperature": a.temperature, "accuracy_sample0": sum(x["correct"] for x in first) / len(first),
            "accuracy_all_samples": sum(x["correct"] for x in rows) / len(rows),
            "boxed_rate": sum(x["has_boxed"] for x in rows) / len(rows),
            "truncated_rate": sum(x["finish"] == "length" for x in rows) / len(rows),
            "mean_tokens": sum(x["n_tokens"] for x in rows) / len(rows), "gen_seconds": dt}
    with open(a.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


def mode_student(a):
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    rows = [r for r in load_jsonl(a.data) if r.get("sample", 0) == 0 or a.all_samples]
    if a.only_correct:
        rows = [r for r in rows if r["correct"]]
    if a.limit:
        rows = rows[:a.limit]
    tok = AutoTokenizer.from_pretrained(a.student)
    llm = make_llm(a.student, a.gpu_util, a.max_len, a.seed)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=a.max_tokens, seed=a.seed)
    results, summary = [], {"student": a.student, "source": a.data, "n_rows": len(rows), "by_t": {}}
    for t in [float(x) for x in a.t_list.split(",")]:
        pre = [make_prefix(tok, r["completion"], t) for r in rows]
        keep = [i for i, p in enumerate(pre) if not prefix_leaks(p[0])]
        outs = llm.generate(render(tok, a.student, [rows[i]["problem"] for i in keep],
                                   [pre[i][0] for i in keep]), sp)
        succ = 0
        for i, o in zip(keep, outs):
            full = pre[i][0] + o.outputs[0].text
            ok = is_correct(full, rows[i]["answer"])
            succ += ok
            results.append({"unique_id": rows[i]["unique_id"], "t_frac": t, "T": pre[i][1],
                            "L": pre[i][2], "student_correct": ok})
        summary["by_t"][str(t)] = {"n_scored": len(keep), "n_leak_skipped": len(rows) - len(keep),
                                   "student_success": succ / max(1, len(keep))}
        print(t, summary["by_t"][str(t)])
    save_jsonl(results, a.out)
    with open(a.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["eval", "student"], required=True)
    p.add_argument("--name", default="run")
    p.add_argument("--base", help="öğretmen/base model (eval)")
    p.add_argument("--adapter", default=None, help="LoRA klasörü (eğitilmiş model)")
    p.add_argument("--merged_dir", default="/content/merged/tmp")
    p.add_argument("--student", default=None)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--gpu_util", type=float, default=0.85)
    p.add_argument("--t_list", default="0.5")
    p.add_argument("--only_correct", action="store_true")
    p.add_argument("--all_samples", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    set_seed(a.seed)
    mode_eval(a) if a.mode == "eval" else mode_student(a)
