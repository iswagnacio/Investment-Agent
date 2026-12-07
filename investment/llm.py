"""Chat model factory: Anthropic by default, GLM (Z.ai) when ZAI_API_KEY is set.

Agents call `chat_model(...)` with the same arguments they used to pass to ChatAnthropic, so the
choice of provider lives here only. GLM is the model the Week 7 benchmark was run on.

Environment:
    ANTHROPIC_API_KEY   use Claude (config.STRONG_MODEL / config.CHEAP_MODEL)
    ZAI_API_KEY         use GLM instead; takes precedence when set
    ZAI_MODEL           GLM model id (default glm-5.3-flash)
    ZAI_BASE_URL        API base URL (default https://api.z.ai/api/paas/v4)
"""

import os

MISSING_KEY_MESSAGE = "No model API key configured: set ZAI_API_KEY or ANTHROPIC_API_KEY"


def provider() -> str:
    return "zai" if os.getenv("ZAI_API_KEY") else "anthropic"


def model_label() -> str:
    return os.getenv("ZAI_MODEL", "glm-5.3-flash") if provider() == "zai" else "Claude"


def require_key() -> None:
    if not (os.getenv("ZAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")):
        raise ValueError(MISSING_KEY_MESSAGE)


def chat_model(model_name: str, temperature: float = 0, max_tokens: int = 4096):
    require_key()
    if provider() == "zai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("ZAI_MODEL", "glm-5.3-flash"),
            api_key=os.environ["ZAI_API_KEY"],
            base_url=os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4"),
            temperature=1,
            top_p=0.95,
            # Z.ai reads max_tokens from the body, and Flash counts reasoning tokens in that budget.
            extra_body={"max_tokens": max(max_tokens, 8192), "reasoning_effort": "low"},
        )

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model_name=model_name, temperature=temperature, max_tokens=max_tokens)
