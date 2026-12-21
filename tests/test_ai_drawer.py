from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from case_core import llm


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"choices": [{"message": {"content": " "}}]}, "回答为空"),
        ({"choices": [{"message": {"content": None, "reasoning_content": "PRIVATE"}}]}, "只有推理"),
        ({"choices": [{"message": {"content": "", "reasoning": "PRIVATE"}, "finish_reason": "length"}]}, "输出达上限"),
        ({"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]}, "回答被过滤"),
        ({"error": {"message": "PRIVATE"}}, "接口报错"),
        ({"invalid": True}, "返回异常"),
    ],
)
def test_safe_reply_status(payload, status):
    assert llm._answer(payload) == (None, status)


def test_reply_parts():
    payload = {"choices": [{"message": {"content": [
        {"type": "reasoning", "text": "PRIVATE"},
        {"type": "text", "text": "## 正文"},
        {"type": "output_text", "text": "- 示例"},
    ]}}]}
    assert llm._answer(payload) == ("## 正文\n- 示例", "成功")


def test_building_change_drawer_via_app(tmp_path, monkeypatch):
    from case_core import change_ui

    # Keep the real case route and comparison page; isolate data prep and all external calls.
    import numpy as np
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=bool)
    ras = SimpleNamespace(image=image, valid=~mask)
    forest = SimpleNamespace(label="测试森林")
    monkeypatch.setattr(change_ui, "load_scene", lambda n: SimpleNamespace(
        number=n, old=ras, new=ras, history=mask, reference=mask, change=mask
    ))
    monkeypatch.setattr(change_ui, "forests", lambda: {"test": forest})
    monkeypatch.setattr(change_ui, "predictions", lambda *a: {
        m: mask.copy() for m in change_ui.METHODS
    })
    monkeypatch.setattr(llm, "DB", tmp_path / "test.sqlite3")
    monkeypatch.setattr(llm, "credential", lambda: "fake-local-only")
    llm.save("config", dict(llm.DEFAULTS, enabled=True, text="Mock", images=False))
    requests = []
    replies = iter([
        {"content": None, "reasoning_content": "INTERNAL"},
        {"content": "## 结论\n\n- 支持 Markdown"},
        {"content": "|列|值|\n|---|---|\n|F1|0.2|"},
    ])

    def call(*args, **kwargs):
        requests.append(kwargs["json"])
        payload = {"choices": [{"message": next(replies)}]}
        if len(requests) == 1:
            payload["usage"] = {"completion_tokens": 2048, "completion_tokens_details": {"reasoning_tokens": 2048}}
        return SimpleNamespace(status_code=200, json=lambda: payload)

    monkeypatch.setattr(llm.requests, "post", call)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
    app.query_params["case"] = "building-change"

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    app.run()
    assert not app.exception and not app.error
    click("AI 解读")
    assert not requests
    app.chat_input[0].set_value("第一个问题").run()
    assert not app.exception
    assert "输出达上限" in app.warning[-1].value
    assert not any("INTERNAL" in element.value for element in app.text)
    click("提高本次输出上限至 4,096 Token 并重试")
    assert requests[0]["messages"] == requests[1]["messages"]
    assert [r["max_tokens"] for r in requests] == [2048, 4096]
    assert [r["model"] for r in requests] == ["Mock", "Mock"]
    assert llm.config()["limit"] == 2048
    assert any("## 结论" in markdown.value for markdown in app.markdown)
    app.chat_input[0].set_value("自由追问").run()
    assert not app.exception
    assert len(requests) == 3
    assert requests[2]["messages"][-3:] == [
        {"role": "user", "content": "第一个问题"},
        {"role": "assistant", "content": "## 结论\n\n- 支持 Markdown"},
        requests[2]["messages"][-1],
    ]
    assert requests[2]["messages"][-1]["content"].endswith("自由追问")
    assert '"样区": "WHU-' in requests[2]["messages"][-1]["content"]
    assert isinstance(requests[2]["messages"][-1]["content"], str)
    assert any("|F1|0.2|" in markdown.value for markdown in app.markdown)
    click("关闭")
    assert not app.chat_input
    click("AI 解读")
    assert len(requests) == 3
    assert any("|F1|0.2|" in markdown.value for markdown in app.markdown)

    selector = next(widget for widget in app.selectbox if widget.label.startswith("WHU-CD"))
    initial = selector.value
    selector.select(next(n for n in change_ui.SCENES if n != initial)).run()
    assert not app.exception and app.chat_input
    assert not any("|F1|0.2|" in markdown.value for markdown in app.markdown)
    assert len(requests) == 3
