import argparse
import json
import re
import time

import torch
from common import bin_of, cut_to_words, record, rng_for, text_hash, used_hashes, write_split
from transformers import AutoModelForCausalLM, AutoTokenizer

from detector.paths import VAULT

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
GENERATOR = "qwen2.5-1.5b-instruct"
PARTIAL = VAULT / "sealed_ai.partial.jsonl"
BINS = [(100, 199), (200, 299), (300, 499)]

TOPICS = """the history of the printing press|how vaccines work|a small town bakery|the water cycle
urban beekeeping|a lighthouse keeper|the invention of the bicycle|why the sky is blue|migrating birds
a long train journey|the economics of coffee|a lost dog|the French Revolution|how to learn a language
solar panels on a roof|the life of a medieval monk|a flooded village|the rules of chess|volcanoes
a family dinner that goes wrong|the Silk Road|public libraries|the first day at a new job
renewable energy policy|a mountain rescue|the origin of jazz|how bridges carry weight|a night shift nurse
the Roman aqueducts|community gardens|a stubborn old fisherman|how credit scores work|the moon landing
a village festival|plastic in the oceans|the telephone|an unexpected letter|how a bill becomes a law
the deep sea|a country doctor|the history of tea|marathon training|a broken clock|glaciers
the stock market crash of 1929|a young violinist|how the internet routes data|wolves in forests
a quarrel between neighbours|the Industrial Revolution|a rainy market day|sleep and memory|ancient Egypt
a shipwreck survivor|how to repot a plant|the printing of money|a widow's farm|earthquakes
the Olympic Games|a haunted house on the hill|the life of a lighthouse|how elections are counted
a childhood summer|the Great Wall|a small business closing|quantum computers|a travelling circus
freshwater lakes|the history of football|a soldier returning home|how to write a cover letter
tropical rainforests|a chess prodigy|the Renaissance|a hospital at night|remote work|the Arctic
a letter from the sea|bread making|how antibiotics work|a candle maker|the Panama Canal|city traffic
a village school|the human heart|a thunderstorm at sea|medieval castles|a street musician|salt
the discovery of penicillin|a disagreement between sisters|desert survival|the printing of newspapers
a garden in winter|the history of the railway|volunteer firefighters|how clouds form|an old photograph""".replace("\n", "|").split("|")

FORMATS = {
    "web": [
        "Write a blog post about {t}.",
        "Write a news article about {t}.",
        "Write a forum answer explaining {t}.",
        "Write an informative web page about {t}.",
        "Write an opinion column about {t}.",
    ],
    "books": [
        "Write a passage from a novel involving {t}.",
        "Write a chapter excerpt from a nineteenth-century style book about {t}.",
        "Write a passage from a memoir about {t}.",
        "Write a passage from a non-fiction book about {t}.",
    ],
    "encyclopedia": [
        "Write an encyclopedia article about {t}.",
        "Write the introduction of an encyclopedia entry about {t}.",
    ],
}


def plan(n, rng):
    items = []
    for i in range(n):
        low, high = BINS[i % 3]
        domain = ["web", "books", "encyclopedia"][(i // 3) % 3]
        topic = rng.choice(TOPICS)
        prompt = rng.choice(FORMATS[domain]).format(t=topic)
        target = rng.randint(low, high)
        items.append({"i": i, "domain": domain, "prompt": f"{prompt} Write about {target + 40} words.",
                      "target": target})
    return items


def generate(model, tok, items, seed):
    texts = [
        tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                add_generation_prompt=True)
        for it in items
    ]
    batch = tok(texts, return_tensors="pt", padding=True)
    torch.manual_seed(seed)
    budget = int(max(it["target"] for it in items) * 1.7) + 30
    with torch.inference_mode():
        out = model.generate(**batch, max_new_tokens=budget, do_sample=True, temperature=0.9,
                             top_p=0.95, pad_token_id=tok.pad_token_id)
    new = out[:, batch["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True), int((new != tok.pad_token_id).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        return finalize()
    torch.set_num_threads(torch.get_num_threads())
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32)
    model.eval()
    items = plan(args.n, rng_for("sealed_ai_plan"))
    VAULT.mkdir(parents=True, exist_ok=True)
    done = set()
    if PARTIAL.exists():
        with PARTIAL.open(encoding="utf-8") as handle:
            done = {json.loads(line)["i"] for line in handle}
    todo = sorted((it for it in items if it["i"] not in done), key=lambda it: (it["target"], it["i"]))
    started, tokens, count = time.time(), 0, 0
    for start in range(0, len(todo), args.batch):
        part = todo[start:start + args.batch]
        texts, produced = generate(model, tok, part, 1000 + part[0]["i"])
        with PARTIAL.open("a", encoding="utf-8") as handle:
            for it, text in zip(part, texts):
                handle.write(json.dumps({**it, "text": text}, ensure_ascii=False) + "\n")
        tokens += produced
        count += len(part)
        elapsed = time.time() - started
        print(f"{count}/{len(todo)} passages, {tokens / elapsed:.1f} tok/s, {elapsed / count:.1f} s/passage",
              flush=True)
    finalize()


def finalize():
    seen = used_hashes(exclude=("sealed_ai",))
    kept, dropped = [], 0
    with PARTIAL.open(encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle]
    for item in items:
        text = re.sub(r"\n{3,}", "\n\n", item["text"]).strip()
        text = cut_to_words(text, item["target"] + 30) or ""
        key = text_hash(text)
        if bin_of(len(text.split())) is None or len(text.split()) < 100 or key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(record(text, "ai", "sealed-gen", item["domain"], GENERATOR))
    write_split("sealed_ai", kept, {"dropped_short_or_duplicate": dropped, "model": MODEL,
                                    "model_revision": REVISION})


if __name__ == "__main__":
    main()
