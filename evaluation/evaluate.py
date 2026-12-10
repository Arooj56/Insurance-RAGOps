"""Section 7: automated RAG evaluation.

  python evaluate.py --validate                 check the question set
  python evaluate.py --config A --no-judge      latency, abstention, retrieval hits only
  python evaluate.py --config A --top-k 5       full Ragas run

Env: RAG_URL (default http://localhost:8000), JUDGE_API_KEY, JUDGE_MODEL,
     JUDGE_BASE_URL (any OpenAI-compatible endpoint), EMBED_MODEL
Re-running the same --config resumes: finished questions are skipped.
"""
import argparse, asyncio, json, os, statistics, sys, time
from collections import Counter
from pathlib import Path

import httpx

MINIMUMS = {"simple": 15, "complex": 10, "cross_document": 10,
            "exclusion": 5, "unanswerable": 5, "irrelevant": 5}
NO_ANSWER = {"unanswerable", "irrelevant"}
METRICS = ["faithfulness", "answer_relevancy", "context_precision",
           "context_recall", "answer_correctness"]


def load_questions(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def validate(qs):
    errors = []
    counts = Counter(q["category"] for q in qs)
    for cat, n in MINIMUMS.items():
        if counts[cat] < n:
            errors.append(f"{cat}: {counts[cat]}/{n} questions")
    if len(qs) < 50:
        errors.append(f"total: {len(qs)}/50 questions")
    errors += [f"duplicate id: {i}" for i, c in Counter(q["id"] for q in qs).items() if c > 1]
    for q in qs:
        if q["category"] not in MINIMUMS:
            errors.append(f"{q['id']}: unknown category {q['category']}")
        elif q["category"] not in NO_ANSWER and not (q.get("reference") and q.get("sources")):
            errors.append(f"{q['id']}: missing reference answer or sources")
    return errors


# ADAPT THIS to your API's request and response format.
async def ask_rag(http, url, question, top_k):
    t0 = time.perf_counter()
    r = await http.post(f"{url}/query", json={"question": question, "top_k": top_k})
    wall = time.perf_counter() - t0
    r.raise_for_status()
    d = r.json()
    return {"answer": d["answer"], "abstained": bool(d["abstained"]),
            "sources": d.get("sources", []),   # [{doc_id, page, section, text}], best first
            "timings": d.get("timings", {}),   # seconds, from your instrumentation
            "latency": wall}


def retrieval_scores(q, sources):
    """Recall and reciprocal rank on (doc_id, page). No LLM needed."""
    gold = {(s["doc_id"], s["page"]) for s in q.get("sources", [])}
    got = [(s.get("doc_id"), s.get("page")) for s in sources]
    if not gold:
        return {}
    rank = next((i for i, g in enumerate(got, 1) if g in gold), None)
    return {"page_recall": len(gold & set(got)) / len(gold), "mrr": 1 / rank if rank else 0.0}


def build_judge():
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.metrics import collections as m

    client = AsyncOpenAI(api_key=os.environ["JUDGE_API_KEY"],
                         base_url=os.getenv("JUDGE_BASE_URL") or None, max_retries=6)
    llm = llm_factory(os.environ["JUDGE_MODEL"], client=client, max_tokens=4096)
    emb = HuggingFaceEmbeddings(model=os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    return {"faithfulness": m.Faithfulness(llm=llm),
            "answer_relevancy": m.AnswerRelevancy(llm=llm, embeddings=emb),
            "context_precision": m.ContextPrecision(llm=llm),
            "context_recall": m.ContextRecall(llm=llm),
            "answer_correctness": m.AnswerCorrectness(llm=llm, embeddings=emb)}


async def judge_one(judge, q, res):
    ctx = [s["text"] for s in res["sources"] if s.get("text")]
    question, answer, ref = q["question"], res["answer"], q["reference"]
    calls = {}
    if ctx:
        calls["context_precision"] = dict(user_input=question, reference=ref, retrieved_contexts=ctx)
        calls["context_recall"] = dict(user_input=question, retrieved_contexts=ctx, reference=ref)
    scores = {} if ctx else {"context_precision": 0.0, "context_recall": 0.0}
    if res["abstained"]:
        # Wrong abstention: the answer earns nothing; faithfulness does not apply.
        scores.update(answer_relevancy=0.0, answer_correctness=0.0)
    else:
        calls["answer_relevancy"] = dict(user_input=question, response=answer)
        calls["answer_correctness"] = dict(user_input=question, response=answer, reference=ref)
        if ctx:
            calls["faithfulness"] = dict(user_input=question, response=answer, retrieved_contexts=ctx)
    errors = {}
    for name, kwargs in calls.items():
        try:
            value = float((await judge[name].ascore(**kwargs)).value)
            if value != value:
                raise ValueError("judge returned NaN")
            scores[name] = value
        except Exception as e:
            errors[name] = f"{type(e).__name__}: {e}"[:300]
    return scores, errors


def percentile(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(rows, key):
    xs = [r[key] for r in rows if key in r]
    return round(statistics.mean(xs), 3) if xs else None


def summarise(config, rows, total):
    ok = [r for r in rows if "error" not in r]
    answerable = [r for r in ok if r["category"] not in NO_ANSWER]
    lat = [r["latency"] for r in ok]
    flat = [{**r, **r.get("scores", {}), **r.get("retrieval", {})} for r in answerable]
    s = {"config": config, "questions": total, "completed": len(ok),
         "judge_errors": sum(len(r.get("judge_errors", {})) for r in ok)}
    for key in METRICS + ["page_recall", "mrr"]:
        s[key] = mean(flat, key)
        s[key + "_n"] = sum(key in r for r in flat)
    for cat in sorted(NO_ANSWER):
        rs = [r for r in ok if r["category"] == cat]
        s[f"abstention_{cat}"] = round(sum(r["abstained"] for r in rs) / len(rs), 3) if rs else None
    s["false_abstention"] = (round(sum(r["abstained"] for r in answerable) / len(answerable), 3)
                             if answerable else None)
    if lat:
        s.update(latency_avg=round(statistics.mean(lat), 3),
                 latency_p50=round(percentile(lat, 50), 3), latency_p95=round(percentile(lat, 95), 3))
    for stage in sorted({k for r in ok for k in r["timings"]}):
        s[f"stage_{stage}_avg"] = mean([r["timings"] for r in ok], stage)
    s["by_category"] = {c: {k: mean([r for r in flat if r["category"] == c], k) for k in METRICS}
                        for c in MINIMUMS if c not in NO_ANSWER}
    return s


async def run(args, judge=None):
    qs = load_questions(args.questions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / f"{args.config}.jsonl"
    done = {}
    if raw.exists():
        for r in load_questions(raw):
            if "error" not in r and not r.get("judge_errors"):
                done[r["id"]] = r
    raw.write_text("".join(json.dumps(r) + "\n" for r in done.values()), encoding="utf-8")
    url = os.getenv("RAG_URL", "http://localhost:8000").rstrip("/")
    if judge is None and not args.no_judge:
        judge = build_judge()

    # Query one at a time so latency is not inflated by our own load.
    answers = {}
    async with httpx.AsyncClient(timeout=120) as http:
        for q in (q for q in qs if q["id"] not in done):
            try:
                answers[q["id"]] = await ask_rag(http, url, q["question"], args.top_k)
            except Exception as e:
                answers[q["id"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(f"queried {q['id']}", file=sys.stderr)
            await asyncio.sleep(args.delay)

    # Judge in parallel.
    gate = asyncio.Semaphore(args.workers)

    async def score(q):
        res = answers[q["id"]]
        row = {"id": q["id"], "category": q["category"], "question": q["question"],
               "reference": q.get("reference"), **res}
        if "error" not in res:
            row["retrieval"] = retrieval_scores(q, res["sources"])
            if judge and q["category"] not in NO_ANSWER:
                async with gate:
                    row["scores"], row["judge_errors"] = await judge_one(judge, q, res)
        with raw.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"done {q['id']}", file=sys.stderr)

    await asyncio.gather(*(score(q) for q in qs if q["id"] in answers))

    summary = summarise(args.config, load_questions(raw), len(qs))
    summary["top_k"] = args.top_k
    (out / f"{args.config}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default="questions.jsonl")
    p.add_argument("--config", default="A")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--delay", type=float, default=0, help="seconds between queries (rate limits)")
    p.add_argument("--out", default="results")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    if args.validate:
        errors = validate(load_questions(args.questions))
        print("\n".join(errors) or "OK")
        sys.exit(1 if errors else 0)
    if args.no_judge and args.config == "A":
        args.config = "A-nojudge"
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
