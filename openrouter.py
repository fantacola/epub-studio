"""
OpenRouter API Client with Multimodal support, Schema validation, Model Fallbacks,
Cost Tracking, and Usage Telemetry for Agentic Publishing.
"""
import os
import time
import json
import re
import requests
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Standard pricing estimation per 1M tokens (prompt_cost_per_m, completion_cost_per_m)
MODEL_PRICING = {
    "google/gemini-2.5-flash": (0.075, 0.30),
    "google/gemini-2.5-pro": (1.25, 5.00),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "deepseek/deepseek-chat": (0.14, 0.28),
    "mistralai/mistral-small-latest": (0.20, 0.60),
    "mistralai/mistral-large-latest": (2.00, 6.00),
}

DEFAULT_ROLES_MODELS = {
    "director": "deterministic",
    "analyst": "google/gemini-2.5-flash",
    "editor": "google/gemini-2.5-flash",
    "designer": "google/gemini-2.5-flash",
    "proofreader": "google/gemini-2.5-flash",
    "reviewer": "google/gemini-2.5-flash",
}

PREMIUM_ROLES_MODELS = {
    "director": "deterministic",
    "analyst": "google/gemini-2.5-pro",
    "editor": "google/gemini-2.5-pro",
    "designer": "google/gemini-2.5-flash",
    "proofreader": "google/gemini-2.5-pro",
    "reviewer": "google/gemini-2.5-pro",
}

class UsageMetrics(BaseModel):
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    calls_log: List[Dict[str, Any]] = []

    def add_call(self, model: str, prompt_toks: int, comp_toks: int, latency_ms: float, success: bool, note: str = ""):
        self.total_calls += 1
        self.total_prompt_tokens += prompt_toks
        self.total_completion_tokens += comp_toks
        self.total_latency_ms += latency_ms

        pricing = MODEL_PRICING.get(model, (0.50, 1.50))
        cost = (prompt_toks / 1_000_000 * pricing[0]) + (comp_toks / 1_000_000 * pricing[1])
        self.estimated_cost_usd += cost

        self.calls_log.append({
            "model": model,
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "cost_usd": round(cost, 6),
            "latency_ms": round(latency_ms, 1),
            "success": success,
            "note": note,
            "timestamp": time.time()
        })

class BudgetExceededError(RuntimeError):
    """Raised when accumulated OpenRouter API spend reaches max_budget_usd."""


class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None, max_budget_usd: Optional[float] = None):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "").strip()
        self.max_budget_usd = max_budget_usd
        self.metrics = UsageMetrics()

    def check_budget(self) -> None:
        if self.max_budget_usd is not None and self.metrics.estimated_cost_usd >= self.max_budget_usd:
            raise BudgetExceededError(
                f"API-Budget-Limit erreicht (${self.metrics.estimated_cost_usd:.4f} >= ${self.max_budget_usd:.2f})."
            )

    def has_key(self) -> bool:
        return bool(self.api_key and len(self.api_key) > 5)

    def test_connection(self) -> Dict[str, Any]:
        if not self.has_key():
            return {"ok": False, "error": "Kein OpenRouter API-Key konfiguriert."}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://epub.fantacola.net",
            "X-Title": "Antigravity Digital Publishing"
        }
        try:
            res = requests.get(f"{OPENROUTER_BASE_URL}/auth/key", headers=headers, timeout=15)
            if res.status_code == 200:
                return {"ok": True, "data": res.json().get("data", {})}
            return {"ok": False, "error": f"HTTP {res.status_code}: {res.text}"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def build_multimodal_content(self, text_prompt: str, images_base64: List[str] = None, image_urls: List[str] = None) -> List[Dict[str, Any]]:
        content = [{"type": "text", "text": text_prompt}]
        if images_base64:
            for b64 in images_base64:
                prefix = "data:image/jpeg;base64," if not b64.startswith("data:") else ""
                content.append({
                    "type": "image_url",
                    "image_url": {"url": f"{prefix}{b64}"}
                })
        if image_urls:
            for url in image_urls:
                content.append({
                    "type": "image_url",
                    "image_url": {"url": url}
                })
        return content

    def call_chat(
        self,
        messages: List[Dict[str, Any]],
        model: str = "google/gemini-2.5-flash",
        temperature: float = 0.2,
        max_tokens: int = 4000,
        response_format: Optional[Dict[str, Any]] = None,
        fallbacks: Optional[List[str]] = None,
        timeout: int = 120
    ) -> Dict[str, Any]:
        if not self.has_key():
            raise ValueError("OpenRouter API-Key fehlt. Bitte in den Einstellungen hinterlegen.")
        self.check_budget()

        models_to_try = [model] + (fallbacks or ["google/gemini-2.5-flash", "openai/gpt-4o-mini"])
        last_error = None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://epub.fantacola.net",
            "X-Title": "Antigravity Digital Publishing",
            "Content-Type": "application/json"
        }

        for current_model in models_to_try:
            payload = {
                "model": current_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            }
            if response_format:
                payload["response_format"] = response_format

            t_start = time.time()
            try:
                res = requests.post(
                    f"{OPENROUTER_BASE_URL}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout
                )
                latency = (time.time() - t_start) * 1000

                if res.status_code == 200:
                    data = res.json()
                    usage = data.get("usage", {})
                    p_toks = usage.get("prompt_tokens", 0)
                    c_toks = usage.get("completion_tokens", 0)
                    content = data["choices"][0]["message"]["content"]
                    
                    self.metrics.add_call(current_model, p_toks, c_toks, latency, True)
                    return {
                        "content": content,
                        "model": current_model,
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "latency_ms": latency
                    }
                else:
                    self.metrics.add_call(current_model, 0, 0, latency, False, f"HTTP {res.status_code}")
                    last_error = f"{current_model} returned HTTP {res.status_code}: {res.text}"
                    time.sleep(1) # brief pause before fallback
            except Exception as e:
                latency = (time.time() - t_start) * 1000
                self.metrics.add_call(current_model, 0, 0, latency, False, str(e))
                last_error = str(e)
                time.sleep(1)

        raise RuntimeError(f"All model attempts failed. Last error: {last_error}")

    def call_structured_json(
        self,
        messages: List[Dict[str, Any]],
        model: str = "google/gemini-2.5-flash",
        schema_hint: Optional[str] = None,
        temperature: float = 0.1,
        fallbacks: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Executes a prompt expecting a JSON response and robustly parses the output.
        """
        if schema_hint:
            messages = list(messages)
            system_msg = {
                "role": "system",
                "content": f"You must output valid JSON conforming to the following specification:\n{schema_hint}\nDO NOT wrap the response in markdown code blocks unless necessary. Return strictly valid JSON."
            }
            messages.insert(0, system_msg)

        res = self.call_chat(
            messages=messages,
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            fallbacks=fallbacks
        )

        raw = res["content"].strip()
        # Parse JSON directly or extract from fence
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw)
            if match:
                try:
                    return json.loads(match.group(1))
                except Exception:
                    pass
            # Try finding first { and last }
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(raw[start:end+1])
                except Exception as e:
                    raise ValueError(f"Could not parse model JSON response: {e}\nRaw was: {raw[:300]}")
            raise ValueError(f"Model did not return valid JSON: {raw[:300]}")
