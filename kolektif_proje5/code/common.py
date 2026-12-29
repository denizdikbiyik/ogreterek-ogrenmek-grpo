# common.py — Proje 5 (Öğreterek Öğrenmek) ortak yardımcıları
# Tüm script'ler (run_vllm.py, train_grpo.py) ve defterdeki analiz hücreleri bunu kullanır.
import json
import os
import random
import re

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def build_messages(problem):
    """Öğretmen ve öğrenci için AYNI prompt (adil karşılaştırma için)."""
    return [{"role": "user", "content": f"{problem}\n\n{INSTRUCTION}"}]


def chat_kwargs(model_name):
    """Qwen3 / Qwen3.5 ailesinde düşünme modunu kapatır (uzun <think> blokları token bütçesini yer)."""
    return {"enable_thinking": False} if "qwen3" in model_name.lower() else {}


# ---------------------------------------------------------------- cevap çıkarma
def last_boxed(text):
    """Metindeki SON \\boxed{...} (ya da \\fbox{...}) içeriğini, iç içe süslü parantezleri sayarak döndürür."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None  # kapanmamış kutu = geçersiz format


def norm_answer(s):
    """Basit LaTeX normalizasyonu (math-verify'dan önce hızlı eşleşme ve oylama anahtarı için)."""
    if s is None:
        return None
    s = s.strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
                 ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""), (" ", "")]:
        s = s.replace(a, b)
    s = s.rstrip(".")
    if s.startswith("x=") or s.startswith("y="):  # "x=5" ile "5" eşleşsin
        s = s[2:]
    return s


try:
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAS_MATH_VERIFY = True
except Exception:  # paket yoksa sadece normalize eşleşme
    HAS_MATH_VERIFY = False


def answers_equal(pred, gold):
    if pred is None or gold is None:
        return False
    if norm_answer(pred) == norm_answer(gold):
        return True
    if HAS_MATH_VERIFY:
        try:
            return bool(_mv_verify(_mv_parse("$" + gold + "$"), _mv_parse("$" + pred + "$")))
        except Exception:
            return False
    return False


def is_correct(completion, gold):
    return answers_equal(last_boxed(completion), gold)


# ---------------------------------------------------------------- öğrenci öneki
def make_prefix(tok, completion, t_frac, min_tokens=16):
    """Öğretmen çözümünün ilk T token'ı. T = max(min_tokens, t_frac * uzunluk)."""
    ids = tok(completion, add_special_tokens=False)["input_ids"]
    if t_frac <= 0:
        return "", 0, len(ids)
    T = min(len(ids), max(min_tokens, int(round(t_frac * len(ids)))))
    return tok.decode(ids[:T], skip_special_tokens=True), T, len(ids)


def prefix_leaks(prefix):
    """Önek nihai cevabı içeriyorsa öğrenci 'kopya çeker' → ödül verilmez (reward hacking koruması)."""
    return ("\\boxed" in prefix) or ("\\fbox" in prefix)


# ---------------------------------------------------------------- G/Ç
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
