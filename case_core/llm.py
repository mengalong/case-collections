"""大模型请求、模板及本地账本。只记录任务归属和计量元数据，不落盘对话或密钥。"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo
import requests

DB = Path(__file__).resolve().parents[1] / ".local" / "llm" / "usage.sqlite3"
URL = "https://qianfan.baidubce.com/v2/chat/completions"
DEFAULT_PROVIDER = "百度千帆"
PROVIDERS = {
    DEFAULT_PROVIDER: URL,
    "DeepSeek": "https://api.deepseek.com/chat/completions",
    "自定义（OpenAI 兼容）": "",
}
CASES = {
    "geoai": "GeoAI遥感智能解译",
    "building-change": "城市建筑变化检测与地图更新",
    "system": "系统公共服务",
}
PROMPTS = {
    "地物识别": "说明各模型识别的差异、建筑误差和现场复核重点。",
    "训练分析": "比较训练配置与验证得分，指出局限，提出一个可复现的对照实验。",
    "变化分析": "解释误报和漏检，对比模型表现，给出有证据的复核建议。",
    "变化复核": "对比历史、最新及候选叠加图，指出边界疑点。证据不足时说明需要人工核实。",
    "地图质量": "解释更新前后差异、待复核风险和质量检查建议。",
    "纠错分析": "归纳人工纠错记录，给出下一次训练的数据划分与验证建议。",
    "系统测试": "简单回答连接正常。",
}
DEFAULTS = dict(
    enabled=False,
    provider=DEFAULT_PROVIDER,
    url=URL,
    text="",
    vision="",
    timeout=60,
    limit=2048,
    temperature=0.2,
    images=False,
    cache=True,
    retries=0,
    prices={},
    daily=0.0,
    monthly=0.0,
    per_task=0.0,
    warning=80,
)


@dataclass(frozen=True)
class Task:
    case: str
    module: str
    kind: str
    dataset: str = ""
    scene: str = ""
    obj: str = ""
    executor: str = "模型对话"

    def __post_init__(self):
        if self.case not in CASES or not self.module.strip() or not self.kind.strip():
            raise ValueError("缺少任务归属")


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="microseconds")


@contextmanager
def db():
    DB.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS settings (name TEXT, created TEXT, value TEXT, PRIMARY KEY(name,created));
        CREATE TABLE IF NOT EXISTS calls (
          id TEXT PRIMARY KEY,task TEXT,created TEXT,case_id TEXT,module TEXT,kind TEXT,dataset TEXT,
          scene TEXT,object_id TEXT,executor TEXT,provider TEXT,model TEXT,prompt TEXT,attempt INTEGER,
          images INTEGER,status TEXT,elapsed REAL,input INTEGER,output INTEGER,total INTEGER,
          cached INTEGER,reasoning INTEGER,cost REAL,price TEXT,request_id TEXT,usage TEXT);
        CREATE INDEX IF NOT EXISTS task_index ON calls(task,created);
        """)
        with con:
            yield con
    finally:
        con.close()


def save(name, value):
    if name == "config" and set(value) - DEFAULTS.keys():
        raise ValueError("配置包含未知字段")
    with db() as c:
        c.execute("INSERT INTO settings VALUES (?,?,?)", (name, now(), json.dumps(value, ensure_ascii=False)))


def history(name):
    with db() as c:
        return [
            (r[0], json.loads(r[1]))
            for r in c.execute(
                "SELECT created,value FROM settings WHERE name=? ORDER BY created DESC", (name,)
            )
        ]


def config():
    return {**DEFAULTS, **next((v for _, v in history("config")), {})}


def credential(value=None, *, account="qianfan"):
    if account == "qianfan" and value is None and os.getenv("QIANFAN_API_KEY"):
        return os.environ["QIANFAN_API_KEY"].strip()
    try:
        import keyring

        if keyring.get_keyring().priority <= 0:
            raise ValueError
        if value is not None:
            if value:
                keyring.set_password("case-collections", account, value)
            elif keyring.get_password("case-collections", account):
                keyring.delete_password("case-collections", account)
        else:
            return keyring.get_password("case-collections", account)
    except Exception:
        raise ValueError("无法访问系统凭据库。请检查 keyring 和本机凭据库权限。") from None


def destination(cfg):
    """供应商和完整请求地址共同决定使用哪份凭据与单价。"""
    url = cfg["url"]
    try:
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError("请填写完整的请求 URL，包含协议、域名和接口路径。") from None
    if cfg["provider"] not in PROVIDERS:
        raise ValueError("请选择模型提供方。")
    local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if parsed.scheme != "https" and not (local and parsed.scheme == "http"):
        raise ValueError("远程接口必须使用 HTTPS。只有本机回环地址可以使用 HTTP。")
    if (
        parsed.username is not None
        or any(c in url for c in "?#\\")
        or any(c.isspace() or not c.isprintable() for c in url)
    ):
        raise ValueError("请求 URL 不能含账号、密码、空白、查询参数或片段。请将密钥填在 API Key 栏。")
    return cfg["provider"], url


def account_for(cfg):
    target = destination(cfg)
    if target == (DEFAULT_PROVIDER, URL):
        return "qianfan"
    return "endpoint-" + hashlib.sha256(repr(target).encode()).hexdigest()


def price_key(cfg, model):
    account = account_for(cfg)
    return model if account == "qianfan" else account + ":" + model


def saved_token(cfg):
    account = account_for(cfg)
    return credential() if account == "qianfan" else credential(account=account)


def draft_token(cfg, entered):
    account = account_for(cfg)
    if not cfg["text"]:
        raise ValueError("请填写文本模型 ID。")
    if entered and account == "qianfan" and os.getenv("QIANFAN_API_KEY"):
        raise ValueError("已通过环境变量配置千帆密钥，请留空 API Key，或先移除环境变量再更换。")
    if (
        not entered
        and destination(cfg) != destination(config())
        and not (account == "qianfan" and os.getenv("QIANFAN_API_KEY"))
    ):
        raise ValueError("提供方或地址已改变，请为新地址填写 API Key。")
    token = entered or saved_token(cfg)
    if not token or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError("请填写有效的 API Key，不需要 Bearer 前缀。")
    return token


def fingerprint(cfg, token):
    return hashlib.sha256((json.dumps(cfg, sort_keys=True) + token).encode()).hexdigest()


def test_connection(cfg, entered):
    """测试草稿只写调用账本。视觉验证使用生成的色块，绝不读取案例影像。"""
    token = draft_token(cfg, entered)
    trial = dict(cfg, enabled=True, images=True, retries=0, cache=False)
    tid = uuid4().hex
    results = []
    for field, label in (("text", "文本"), ("vision", "视觉")):
        if not cfg[field]:
            continue
        content = "请只回复 OK。"
        if field == "vision":
            import base64
            from io import BytesIO
            from PIL import Image

            data = BytesIO()
            Image.new("RGB", (128, 128), "blue").save(data, format="PNG")
            uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
            content = [
                {"type": "text", "text": "只回答图片的颜色。"},
                {"type": "image_url", "image_url": {"url": uri}},
            ]
        try:
            _, row = _request(
                trial,
                token,
                Task("system", "模型配置", "连接测试"),
                label + "连接测试",
                [{"role": "user", "content": content}],
                tid=tid,
            )
        except ValueError as exc:
            raise ValueError(label + "模型测试失败。" + str(exc)) from None
        results.append(f"{label}模型 {row['elapsed']:.2f} 秒")
    return fingerprint(cfg, token), " · ".join(results)


def save_verified(cfg, entered, proof):
    token = draft_token(cfg, entered)
    if not proof or proof != fingerprint(cfg, token):
        raise ValueError("配置或密钥有变化，请重新测试连接。")
    account = account_for(cfg)
    if entered:
        previous = saved_token(cfg)
        credential(entered, account=account)
    try:
        save("config", cfg)
    except Exception:
        if entered:
            credential(previous or "", account=account)
        raise ValueError("未能保存配置，请检查本机数据库权限。") from None


def records():
    with db() as c:
        return [dict(r) for r in c.execute("SELECT * FROM calls ORDER BY created DESC")]


def cost(price, i, o, hit=0):
    if not price or i is None or o is None:
        return None
    hit = min(hit or 0, i)
    return ((i - hit) * price[0] + o * price[1] + hit * price[2]) / 1e6


def guard(c, cfg, tid):
    for field, prefix, desc in [
        ("daily", now()[:10], "今日"),
        ("monthly", now()[:7], "本月"),
        ("per_task", None, "本任务"),
    ]:
        if not cfg[field]:
            continue
        sql, params = ("task=?", (tid,)) if prefix is None else ("created LIKE ?", (prefix + "%",))
        used = c.execute("SELECT COALESCE(SUM(cost),0) FROM calls WHERE " + sql, params).fetchone()[0]
        if used >= cfg[field]:
            raise ValueError(desc + "预估费用已达到预算，未继续发送。")


def messages(role, context, question, dialog=(), images=()):
    stamp, prompt = next(iter(history(role)), ("初始", PROMPTS[role]))
    prompt += " 用中文回答。以系统提供的实测值为准，区分事实和推测。缺少影像或参考标注时不要推断具体物体或编造精度。"
    text = json.dumps(context, ensure_ascii=False, default=str) + "\n" + question
    content = (
        [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": s}} for s in images]
        if images
        else text
    )
    return role + " · " + stamp, [
        {"role": "system", "content": prompt},
        *dialog[-6:],
        {"role": "user", "content": content},
    ]


class ReplyError(ValueError):
    def __init__(self, status, hint):
        self.status = status
        super().__init__(f"AI 解读未完成（{status}）。{hint}")


def recovery_limit(limit):
    """Offer a one-request increase, never a setting change."""
    return min(limit * 2, 8192) if limit < 8192 else None


def ask(task, prompt, msgs, *, tid=None, cache=None, refresh=False, vision=False, output_limit=None):
    cfg = config()
    if not cfg["enabled"]:
        raise ValueError("请先在系统管理中启用大模型。")
    if output_limit is not None:
        cap = recovery_limit(cfg["limit"])
        if not refresh or cap is None or not cfg["limit"] < output_limit <= cap:
            raise ValueError("输出上限设置已变化，请重新选择重试。")
        cfg = dict(cfg, limit=output_limit)
    return _request(
        cfg, saved_token(cfg), task, prompt, msgs, tid=tid, cache=cache, refresh=refresh, vision=vision
    )


def _answer(data):
    """Return user-visible content, never the provider's reasoning field."""
    if not isinstance(data, dict):
        return None, "返回异常"
    if data.get("error") or data.get("error_code"):
        return None, "接口报错"
    choices = data.get("choices")
    if not isinstance(choices, list):
        return None, "返回异常"
    if any(not isinstance(choice, dict) for choice in choices):
        return None, "返回异常"
    saw_reasoning = False
    status = "回答为空"
    for choice in choices:
        message = choice.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(
                item["text"] for item in content
                if isinstance(item, dict) and item.get("type") in ("text", "output_text")
                and isinstance(item.get("text"), str)
            )
        elif content is not None and not isinstance(content, str):
            return None, "返回异常"
        if isinstance(content, str) and content.strip():
            return content.strip(), "成功"
        elif choice.get("finish_reason") == "length":
            status = "输出达上限"
        elif choice.get("finish_reason") == "content_filter" and status != "输出达上限":
            status = "回答被过滤"
        saw_reasoning |= bool(message.get("reasoning_content") or message.get("reasoning"))
    if saw_reasoning and status == "回答为空":
        status = "只有推理"
    return None, status


def _request(cfg, token, task, prompt, msgs, *, tid=None, cache=None, refresh=False, vision=False):
    provider, url = destination(cfg)
    imgs = sum(len(m["content"]) - 1 for m in msgs if isinstance(m["content"], list))
    model = cfg["vision" if vision or imgs else "text"]
    if not cfg["enabled"] or not model:
        raise ValueError("请先在系统管理中启用大模型并填写对应模型 ID。")
    if imgs and not cfg["images"]:
        raise ValueError("未授权发送影像。")
    if not token:
        raise ValueError("尚未配置 API Key。")
    price = cfg["prices"].get(price_key(cfg, model))
    if any(cfg[k] for k in ("daily", "monthly", "per_task")) and not price:
        raise ValueError("已启用预算，请先设置该模型单价。")
    body = dict(
        model=model, messages=msgs, temperature=cfg["temperature"], max_tokens=cfg["limit"], stream=False
    )
    key = hashlib.sha256(
        (repr((provider, url, task)) + prompt + json.dumps(body, sort_keys=True)).encode()
    ).hexdigest()
    tid = tid or uuid4().hex
    local = cfg["cache"] and cache is not None and not refresh and key in cache
    for attempt in range(cfg["retries"] + 1):
        row = dict(
            id=uuid4().hex,
            task=tid,
            created=now(),
            case_id=task.case,
            module=task.module,
            kind=task.kind,
            dataset=task.dataset,
            scene=task.scene,
            object_id=task.obj,
            executor=task.executor,
            provider=provider,
            model=model,
            prompt=prompt,
            attempt=attempt + 1,
            images=imgs,
            status="请求中",
            price=json.dumps(price),
        )
        with db() as c:
            c.execute("BEGIN IMMEDIATE")
            if not local:
                guard(c, cfg, tid)
            c.execute(
                f"INSERT INTO calls({','.join(row)}) VALUES({','.join('?'*len(row))})", tuple(row.values())
            )
        start = time.monotonic()
        answer = None
        status = "返回异常"
        retry = False
        usage = {}
        rid = None
        if local:
            answer = cache[key]
            status = "本地缓存"
        else:
            try:
                resp = requests.post(
                    url,
                    json=body,
                    headers={"Authorization": "Bearer " + token},
                    timeout=cfg["timeout"],
                    allow_redirects=False,
                )
                retry = resp.status_code in (429, 500, 502, 503, 504)
                if resp.status_code != 200:
                    status = f"HTTP {resp.status_code}"
                data = resp.json()
                if isinstance(data, dict):
                    usage = data.get("usage") or {}
                    rid = data.get("id")
                if resp.status_code == 200:
                    answer, status = _answer(data)
            except requests.Timeout:
                status = "超时"
                retry = True
            except requests.ConnectionError:
                status = "连接失败"
                retry = True
            except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError, IndexError):
                pass
        if not isinstance(usage, dict):
            usage = {}

        def num(field, parent=None):
            d = usage.get(parent) if parent else usage
            v = d.get(field) if isinstance(d, dict) else None
            return v if type(v) is int and v >= 0 else None

        i, o, total = num("prompt_tokens"), num("completion_tokens"), num("total_tokens")
        cached = num("cached_tokens", "prompt_tokens_details")
        reasoning = num("reasoning_tokens", "completion_tokens_details")
        if not answer and status in ("只有推理", "回答为空") and o is not None and reasoning == o and o >= cfg["limit"]:
            status = "输出达上限"
        if local:
            i = o = total = 0
        if total is None and i is not None and o is not None:
            total = i + o
        row.update(
            status=status,
            input=i,
            output=o,
            total=total,
            cached=cached,
            reasoning=reasoning,
            cost=0.0 if local else cost(price, i, o, cached),
            elapsed=round(time.monotonic() - start, 3),
            usage=json.dumps(usage) if token not in str(usage) else "{}",
            request_id=rid if isinstance(rid, str) and token not in rid else None,
        )
        with db() as c:
            c.execute(
                "UPDATE calls SET " + ",".join(f"{k}=?" for k in row) + " WHERE id=?",
                (*row.values(), row["id"]),
            )
        if answer:
            if cache is not None and cfg["cache"]:
                if len(cache) >= 64:
                    cache.pop(next(iter(cache)))
                cache[key] = answer
            return answer, row
        if not retry:
            break
    hint = {
        "HTTP 401": "请检查 API Key 是否有效。",
        "HTTP 403": "请检查密钥是否有权调用该模型。",
        "HTTP 404": "请检查完整请求 URL 和模型 ID。",
        "HTTP 429": "请求受限，请检查额度或稍后重试。",
        "超时": "请检查网络或调大超时时间。",
        "连接失败": "请检查请求 URL、网络和证书。",
        "返回异常": "接口返回格式不符合 Chat Completions。请检查连接配置。",
        "接口报错": "服务返回了错误，请在连接设置中核对模型状态、额度和参数。",
        "回答为空": "服务没有返回正文。可以重试；持续发生时请在连接设置中测试模型。",
        "只有推理": "服务只返回了内部推理，没有正文。可以重试，或在高级设置提高最大输出 Token。",
        "输出达上限": "模型达到输出上限但没有正文。请提高最大输出 Token 后重试。",
        "回答被过滤": "模型未返回正文。可简化或改写问题后再发送。",
    }.get(status, "请核对请求 URL、模型 ID 和调用参数。")
    raise ReplyError(status, hint)
