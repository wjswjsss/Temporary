# multivqa/llm/deepseek_text.py
import os, time, requests, json, re, collections
from typing import Callable, Optional

DEFAULT_URL = "https://api.deepseek.com/v1/chat/completions"
SYSTEM_CNCISE = (
    "You are a concise VQA answerer. Output ONLY the final answer as a single token: "
    "either an integer (for counts), 'Yes' or 'No' (for yes/no), or a single basic color word."
)

def _coerce_short(s: str) -> str:
    t = s.strip().splitlines()[0].strip()
    m = re.search(r"\d+", t)
    if m and t[:m.start()].strip() == "": return m.group(0)
    low = t.lower()
    if low.startswith("yes"): return "Yes"
    if low.startswith("no"):  return "No"
    return t.split()[0] if t else ""

def _dummy_answer(prompt: str) -> str:
    lower = prompt.lower()
    # use your token format c:<color> (not cname:)
    m = re.search(r"how many\s+([a-z]+)", lower)
    if m:
        want = m.group(1)
        return str(len(re.findall(fr"\bc:{want}\b", lower)))
    m = re.search(r"(any|are there|is there)\s+([a-z]+)", lower)
    if m:
        want = m.group(2)
        return "Yes" if re.search(fr"\bc:{want}\b", lower) else "No"
    names = re.findall(r"\bc:([a-z]+)\b", lower)
    return (collections.Counter(names).most_common(1)[0][0]) if names else "unknown"

def generate(
    prompt: str,
    call_fn: Optional[Callable[[str], str]] = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    if call_fn is not None:
        return call_fn(prompt)

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not set — please export a real key.")

    url       = os.getenv("DEEPSEEK_TEXT_URL", DEFAULT_URL)
    model     = os.getenv("DEEPSEEK_TEXT_MODEL", "deepseek-chat")
    timeout_s = float(os.getenv("DEEPSEEK_TIMEOUT_SEC", "30"))

    # allow per-call overrides; else fall back to env; else defaults
    mt   = int(os.getenv("DEEPSEEK_MAX_TOKENS", "8")) if max_tokens is None else int(max_tokens)
    temp = float(os.getenv("DEEPSEEK_TEMPERATURE", "0.0")) if temperature is None else float(temperature)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_CNCISE},
            {"role": "user",   "content": prompt},
        ],
        "temperature": temp,
        "max_tokens": mt,
    }

    print(f"[deepseek] POST {url} model={model} max_tokens={mt} temp={temp} prompt_len={len(prompt)}")
    t0 = time.perf_counter()
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
    except Exception as e:
        print(f"[deepseek] network error: {e}")
        raise
    dt = time.perf_counter() - t0
    print(f"[deepseek] status={resp.status_code} latency={dt:.3f}s")

    if resp.status_code != 200:
        try:
            print(f"[deepseek] error body: {resp.text[:500]}")
        finally:
            resp.raise_for_status()

    data = resp.json()
    txt = data["choices"][0]["message"]["content"]
    return _coerce_short(txt)

# multivqa/llm/deepseek_text.py  (only showing changed signature & payload bits)

# def generate(prompt: str, call_fn: Optional[Callable[[str], str]] = None,
#              temperature: float | None = None, max_tokens: int | None = None) -> str:
#     if call_fn is not None:
#         return call_fn(prompt)

#     api_key = os.getenv("DEEPSEEK_API_KEY")
#     if not api_key:
#         raise RuntimeError("DEEPSEEK_API_KEY not set …")

#     url        = os.getenv("DEEPSEEK_TEXT_URL", DEFAULT_URL)
#     model      = os.getenv("DEEPSEEK_TEXT_MODEL", "deepseek-chat")
#     timeout_s  = float(os.getenv("DEEPSEEK_TIMEOUT_SEC", "30"))
#     # use provided args if given, else env, else defaults
#     mt = int(os.getenv("DEEPSEEK_MAX_TOKENS", "8")) if max_tokens is None else max_tokens
#     temp = float(os.getenv("DEEPSEEK_TEMPERATURE", "0")) if temperature is None else temperature

#     headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
#     payload = {
#         "model": model,
#         "messages": [
#             {"role": "system", "content": SYSTEM_CNCISE},
#             {"role": "user",   "content": prompt},
#         ],
#         "temperature": temp,
#         "max_tokens": mt,
#     }
#     ...

