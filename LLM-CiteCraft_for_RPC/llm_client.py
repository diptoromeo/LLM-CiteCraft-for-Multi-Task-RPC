"""LLM client: Anthropic / OpenAI-compatible (e.g. vLLM) / mock backends, SQLite cache, retries, JSON parsing, parallel batches."""
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


class LLMCache:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.conn.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.conn.commit()

    def get(self, k):
        with self.lock:
            row = self.conn.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k, v):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.conn.commit()


def extract_json(text):
    """Extract the first JSON object/array from an LLM response."""
    if text is None:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(t)):
                ch = t[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == open_c:
                    depth += 1
                elif ch == close_c:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(t[start:i + 1])
                        except Exception:
                            break
            start = t.find(open_c, start + 1)
    return None


class LLMClient:
    def __init__(self, backend="anthropic", model="claude-haiku-5-5", cache_path="cache/llm.sqlite",
                 max_workers=8, base_url=None, api_key=None, mock_handlers=None, max_retries=5):
        self.backend, self.model = backend, model
        self.cache = LLMCache(cache_path)
        self.max_workers, self.max_retries = max_workers, max_retries
        self.mock_handlers = mock_handlers or {}
        self.usage = {"calls": 0, "cached": 0, "in_chars": 0, "out_chars": 0}
        self._ulock = threading.Lock()
        if backend == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        elif backend == "openai":
            from openai import OpenAI
            self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"))
        elif backend != "mock":
            raise ValueError(f"unknown backend {backend}")

    def _raw_call(self, system, user, temperature, max_tokens, task, meta, sample_idx):
        if self.backend == "mock":
            return json.dumps(self.mock_handlers[task](meta, sample_idx, temperature))
        if self.backend == "anthropic":
            resp = self.client.messages.create(
                model=self.model, max_tokens=max_tokens, temperature=temperature, system=system,
                messages=[{"role": "user", "content": user}])
            return "".join(getattr(b, "text", "") for b in resp.content)
        resp = self.client.chat.completions.create(
            model=self.model, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return resp.choices[0].message.content

    def complete(self, system, user, temperature=0.0, max_tokens=512, task=None, meta=None, sample_idx=0):
        key = hashlib.sha256(json.dumps(
            [self.backend, self.model, system, user, temperature, sample_idx], ensure_ascii=False).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            with self._ulock:
                self.usage["cached"] += 1
            return hit
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                out = self._raw_call(system, user, temperature, max_tokens, task, meta, sample_idx)
                break
            except Exception as e:  # rate limit / transient error
                if attempt == self.max_retries - 1:
                    raise
                print(f"[LLM] retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}")
                time.sleep(delay)
                delay *= 2
        self.cache.set(key, out)
        with self._ulock:
            self.usage["calls"] += 1
            self.usage["in_chars"] += len(system) + len(user)
            self.usage["out_chars"] += len(out or "")
        return out

    def complete_json(self, system, user, **kw):
        out = extract_json(self.complete(system, user, **kw))
        if out is None:  # retry once, stressing the output format
            kw["sample_idx"] = kw.get("sample_idx", 0) + 1000
            out = extract_json(self.complete(system, user + "\n\nReturn ONLY valid JSON, no prose.", **kw))
        return out

    def batch_json(self, requests, desc="llm"):
        """requests: list of dict(system,user,temperature,max_tokens,task,meta,sample_idx). Order is preserved."""
        results = [None] * len(requests)
        with ThreadPoolExecutor(self.max_workers) as ex:
            futs = {ex.submit(self.complete_json, **r): i for i, r in enumerate(requests)}
            for n, f in enumerate(as_completed(futs), 1):
                i = futs[f]
                try:
                    results[i] = f.result()
                except Exception as e:
                    print(f"[LLM] failed request {i}: {e}")
                if n % 200 == 0 or n == len(requests):
                    print(f"  [{desc}] {n}/{len(requests)}  usage={self.usage}")
        return results

    def cost_report(self):
        u = dict(self.usage)
        u["approx_in_tokens"] = u["in_chars"] // 4
        u["approx_out_tokens"] = u["out_chars"] // 4
        return u
