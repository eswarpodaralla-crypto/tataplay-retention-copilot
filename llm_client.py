"""Reliable chat API client; offline by default."""
import os
import time
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
STATS = {"posts": 0, "rate_limits": 0, "recovered": 0}


def reset_stats():
    """Reset client counters for an independent experiment."""
    for key in STATS:
        STATS[key] = 0


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return assistant text, retrying HTTP 429 with exponential backoff."""
    live = os.getenv("LLM_MODE", "mock").lower() == "live"
    if live:
        import requests
        token = os.getenv("OPENROUTER_API_KEY")
        if not token:
            raise RuntimeError("Set OPENROUTER_API_KEY for live mode.")
        post = requests.post
    else:
        token = "offline-mock"  # Placeholder, not a real API key.
        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    limited = 0
    for n in range(MAX_RETRIES + 1):
        STATS["posts"] += 1
        response = post(mock_llm.URL, headers=headers,
                        json=payload, timeout=30)
        status = response.status_code
        if status == 200:
            choice = response.json()["choices"][0]
            if choice["finish_reason"] == "length":
                print("Warning: finish_reason = length (truncated output)")
            STATS["recovered"] += limited
            return choice["message"]["content"]
        if status == 429:
            STATS["rate_limits"] += 1
            limited += 1
            if n == MAX_RETRIES:
                raise RuntimeError("HTTP 429: retry limit exhausted")
            time.sleep(BASE_DELAY * 2 ** n)
            continue
        raise RuntimeError(f"HTTP {status}: {response.text}")


def demo():
    """Run the required offline status, truncation, history and retry tests."""
    if os.getenv("LLM_MODE", "mock").lower() == "live":
        raise RuntimeError("Run these demonstrations in mock mode only.")
    messages = [{"role": "user", "content": "Hello"}]
    headers = {"Authorization": "Bearer offline-mock",
               "Content-Type": "application/json"}
    payload = {"model": "openai/gpt-4o-mini", "messages": messages,
               "temperature": 0.0, "max_tokens": 300}

    mock_llm.reset()
    response = mock_llm.post(mock_llm.URL, headers={}, json=payload)
    print("No Authorization:", response.status_code)
    assert response.status_code == 401

    mock_llm.reset()
    response = mock_llm.post(mock_llm.URL + "/wrong", headers=headers,
                             json=payload)
    print("Wrong URL:", response.status_code)
    assert response.status_code == 404

    mock_llm.reset()
    response = mock_llm.post(mock_llm.URL, headers=headers,
                             json={**payload, "max_tokens": 3})
    finish = response.json()["choices"][0]["finish_reason"]
    print("max_tokens=3 finish_reason:", finish)
    assert finish == "length"
    mock_llm.reset()
    print("Truncated text:", call_llm(messages, max_tokens=3))

    mock_llm.reset()
    question = {"role": "user", "content": "What is my name?"}
    without_history = call_llm([question])
    print("Without history:", without_history)
    assert without_history == "I do not know your name."

    mock_llm.reset()
    with_history = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        question
    ])
    print("With history:", with_history)
    assert with_history == "Your name is Asha."

    mock_llm.reset()
    reset_stats()
    for _ in range(30):
        call_llm(messages)
    print("Successful requests: 30")
    print("Rate limits recovered:", STATS["recovered"])
    print("Total calls to post:", STATS["posts"])
    assert STATS == {"posts": 33, "rate_limits": 3, "recovered": 3}
    print("D1 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    demo()
