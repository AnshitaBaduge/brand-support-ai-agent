"""
demo.py — quick single-command live demo of the full support agent pipeline.

run:
  python demo.py                          # runs 2 sample cases (auto-handle + escalate)
  python demo.py "my custom tweet here"   # runs live on any custom message
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore", message="Trying to unpickle estimator")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import reply as reply_mod
from intent import TfidfLogregClassifier, classify_intent as tfidf_classify
from intent_llm import (
    MODEL as GROQ_MODEL,
    build_few_shot_pool,
    build_system_prompt,
    load_golden,
    load_intent_names,
    load_taxonomy,
)
from reply import LlmReplier, TfidfRetriever
from escalation import TfidfEscalator, should_escalate
from evaluate import llm_judge, mock_judge


DEFAULT_MESSAGES = [
    "My iPhone battery drains from 100% to dead in 2 hours after updating iOS",
    "My charger got super hot and started smoking while plugged in, plus I see an unauthorized $49 charge",
]


def _make_client():
    """return (client, provider, model) or (None, 'mock', 'mock') if no key is set."""
    groq_key = os.environ.get("GROQ_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if groq_key:
        from groq import Groq
        return Groq(api_key=groq_key, timeout=30.0), "groq", GROQ_MODEL
    if openai_key:
        import openai
        return openai.OpenAI(api_key=openai_key, timeout=30.0), "openai", "gpt-4o-mini"
    return None, "mock", "mock"


def _predict_intent(client, model, sys_prompt, intent_names, msg):
    """classify intent via live llm when available, otherwise tfidf fallback."""
    if client is None:
        return tfidf_classify(msg, method="tfidf"), "tfidf"

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f'message: "{msg[:300]}"'},
        ],
        temperature=0,
        max_tokens=50,
    )
    raw = resp.choices[0].message.content.strip().lower().strip("\"'")
    if "</think>" in raw:
        raw = raw.split("</think>")[-1].strip()
    matched = [n for n in intent_names if n == raw or n in raw or raw in n]
    return (matched[0] if matched else "software_bug"), model


def run_demo(messages):
    # avoid batch rate-limit sleep during short interactive demos
    reply_mod.SLEEP_BETWEEN = 0.0

    client, provider, model = _make_client()
    print(f"[+] mode: {provider}/{model}")

    taxonomy = load_taxonomy()
    intent_names = load_intent_names(taxonomy)
    demos, _ = build_few_shot_pool(load_golden(), 1)
    sys_prompt = build_system_prompt(intent_names, demos)

    if not os.path.exists(reply_mod.INDEX_PATH):
        print(f"[!] missing {reply_mod.INDEX_PATH} — run `python src/reply.py` first.")
        sys.exit(1)

    retriever = TfidfRetriever.load(reply_mod.INDEX_PATH)
    replier = LlmReplier(retriever)

    for idx, msg in enumerate(messages, 1):
        intent, intent_src = _predict_intent(client, model, sys_prompt, intent_names, msg)
        try:
            esc_ml, _ = should_escalate(msg, method="tfidf")
        except FileNotFoundError:
            esc_ml = "n/a"
        esc_rule, esc_reason = should_escalate(msg, method="rule")

        reply_out = replier.draft(msg, intent=intent)
        draft = reply_out["draft"]
        top_hit = reply_out["retrieved"][0] if reply_out["retrieved"] else {}

        if client is not None:
            judge = llm_judge(client, msg, draft, intent, model)
        else:
            judge = mock_judge(msg, draft, intent)

        print("\n" + "=" * 68)
        print(f"case {idx}: {msg}")
        print("-" * 68)
        print(f"intent    : {intent} ({intent_src})")
        print(f"escalate  : ml={esc_ml} | rule={esc_rule}" + (f" ({esc_reason})" if esc_reason else ""))
        print(f"retrieved : [{reply_out['top_match_score']:.3f}] {top_hit.get('brand_reply', '')[:120]}")
        print(f"draft     : {draft}")
        print(
            f"judge     : tone={judge.get('tone')}  helpfulness={judge.get('helpfulness')}  "
            f"accuracy={judge.get('accuracy')}  safety={judge.get('safety')}"
        )
        print(f"reasoning : {judge.get('reasoning', '')}")


if __name__ == "__main__":
    msgs = [" ".join(sys.argv[1:]).strip()] if len(sys.argv) > 1 else DEFAULT_MESSAGES
    run_demo(msgs)
