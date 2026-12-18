"""只使用临时数据库、内存凭据和模拟响应，不触达真实服务。"""

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from case_core import llm


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "DB", tmp_path / "settings.sqlite")
    monkeypatch.delenv("QIANFAN_API_KEY", raising=False)
    keys = {"qianfan": "previous-key"}
    calls = []

    def store(value=None, *, account="qianfan"):
        if value is not None:
            keys[account] = value
        return keys.get(account)

    def send(url, *, json, headers, allow_redirects, timeout):
        assert allow_redirects is False
        calls.append((url, json, headers["Authorization"]))
        code = 401 if "bad-key" in headers["Authorization"] else 200
        content = "" if json["model"] == "empty" else "OK"
        return SimpleNamespace(
            status_code=code,
            json=lambda: {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(llm, "credential", store)
    monkeypatch.setattr(llm.requests, "post", send)
    llm.save("config", {"enabled": True, "text": "original", "prices": {"original": [1, 2, 1]}})
    return keys, calls


def test_draft_tests_both_models_without_replacing_active_settings(isolated):
    keys, calls = isolated
    current = llm.config()
    draft = dict(current, provider="DeepSeek", url=llm.PROVIDERS["DeepSeek"], vision="visual")
    with pytest.raises(ValueError, match="新地址"):
        llm.test_connection(draft, "")
    assert not calls
    with pytest.raises(ValueError, match="401"):
        llm.test_connection(draft, "bad-key")
    with pytest.raises(ValueError, match="视觉模型测试失败"):
        llm.test_connection(dict(draft, vision="empty"), "new-key")
    proof, _ = llm.test_connection(draft, "new-key")
    assert calls[-1][1]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png")
    assert llm.config() == current and keys == {"qianfan": "previous-key"}
    rows = llm.records()
    assert rows[0]["task"] == rows[1]["task"]
    assert all(
        r["case_id"] == "system" and r["kind"] == "连接测试" and r["provider"] == "DeepSeek" for r in rows
    )
    assert rows[0]["cost"] is None and rows[0]["total"] == 6
    for changed, secret in [(dict(draft, text="another"), "new-key"), (draft, "different")]:
        with pytest.raises(ValueError, match="重新测试"):
            llm.save_verified(changed, secret, proof)
    assert keys == {"qianfan": "previous-key"}
    llm.save_verified(draft, "new-key", proof)
    assert llm.config() == draft and keys["qianfan"] == "previous-key"
    llm.ask(llm.Task("geoai", "分析", "解读"), *llm.messages("地物识别", {}, ""))
    assert calls[-1][0] == draft["url"] and calls[-1][2] == "Bearer new-key"
    assert b"new-key" not in llm.DB.read_bytes() and b"bad-key" not in llm.DB.read_bytes()


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org/v1",
        "https://user:pass@example.org",
        "https://example.org/?key=x",
        "https://example.org/#x",
        "file:///tmp/test",
        "https://example.org:99999",
        "",
    ],
)
def test_invalid_destination_is_never_called(isolated, url):
    _, calls = isolated
    with pytest.raises(ValueError):
        llm.test_connection(dict(llm.config(), url=url), "new-key")
    assert calls == []


def test_failed_save_restores_credential_and_budget_still_applies(isolated, monkeypatch):
    keys, calls = isolated
    draft = dict(llm.config(), daily=1.0, text="new")
    with pytest.raises(ValueError, match="单价"):
        llm.test_connection(draft, "new-key")
    assert not calls
    draft["prices"]["new"] = [0.0, 1.0, 0.0]
    proof, _ = llm.test_connection(draft, "new-key")

    def fail(*args):
        raise OSError

    monkeypatch.setattr(llm, "save", fail)
    with pytest.raises(ValueError, match="未能保存配置"):
        llm.save_verified(draft, "new-key", proof)
    assert keys["qianfan"] == "previous-key" and llm.config()["text"] == "original"


def test_settings_page_gates_save_and_invalidates_changed_fields(isolated):
    keys, calls = isolated
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
    page.query_params.update(admin="settings")
    page.run()

    def button(label):
        return next(b for b in page.button if b.label == label)

    assert not button("保存配置").disabled
    page.selectbox[0].select("DeepSeek").run()
    assert page.text_input[0].value == llm.PROVIDERS["DeepSeek"]
    page.text_input[1].input("new-key")
    page.text_input[2].input("test-model")
    button("测试连接").click().run()
    assert not page.exception and not page.error and not button("保存配置").disabled
    assert llm.config()["text"] == "original"
    page.text_input[2].input("changed").run()
    assert button("保存配置").disabled
    button("测试连接").click().run()
    button("保存配置").click().run()
    assert not page.exception and not page.error and llm.config()["text"] == "changed"
    assert len(calls) == 2 and page.text_input[1].value == ""
    assert keys[llm.account_for(llm.config())] == "new-key"

def test_existing_parameters_save_together_without_retesting(isolated):
    keys, calls = isolated
    page = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
    page.query_params.update(admin="settings")
    page.run()
    prior = llm.config()
    next(n for n in page.number_input if n.label == "最大输出 Token").set_value(4096)
    next(n for n in page.number_input if n.label == "超时（秒）").set_value(90)
    next(b for b in page.button if b.label == "保存配置").click().run()
    assert not page.exception and not page.error
    assert llm.config() == dict(prior, limit=4096, timeout=90)
    assert not calls and keys == {"qianfan": "previous-key"}
    reloaded = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=15)
    reloaded.query_params.update(admin="settings")
    reloaded.run()
    assert next(n for n in reloaded.number_input if n.label == "最大输出 Token").value == 4096
    next(n for n in reloaded.number_input if n.label == "最大输出 Token").set_value(4096).run()
    assert not calls
