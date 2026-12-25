"""Offline test for check_ollama.py with a fake Ollama client."""

from types import SimpleNamespace

import check_ollama as co


class FakeClient:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        msg = SimpleNamespace(content=self.contents.pop(0))
        return SimpleNamespace(message=msg, eval_count=50, eval_duration=1e9, load_duration=2e9)


def test_check_counts_valid_json_and_speed():
    good = '{"question": "q", "answer": "a"}'
    client = FakeClient([good, "not json", good])
    r = co.check(client, "m", 8192)
    assert r["valid"] == "2/3"
    assert r["tok_s"] == 50.0 and r["load_s"] == 2.0
    assert client.calls[0]["format"] == co.QA.model_json_schema()
    assert client.calls[0]["options"] == {"temperature": 0, "num_ctx": 8192}
