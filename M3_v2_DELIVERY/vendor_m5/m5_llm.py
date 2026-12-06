"""M5 可选的真正 LLM backend：标准 OpenAI-compatible Chat Completions。

必须通过环境变量显式配置。无密钥时不做虚假的 LLM 推理；主流水线自动 fail-safe。
无异步线程，不重试（由 Agent 在预算内决定是否再请求一次 finalize）；每次请求使用
调查剩余预算作为 socket timeout。

重要审计约定：
  · 返回值中的 ``_m5_*`` 字段是传输/审计元数据，不属于模型业务 JSON；
    Agent 会在解析后移除它们，只把原始文本保存到 ``llm_turns``。
  · 本模块不记录 API Key，也不把密钥写入任何异常或日志。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import json
import os


class ModelError(RuntimeError):
    """模型不可用或输出不可解析；``raw_content`` 仅保留模型文本，不含密钥。"""

    def __init__(self, message: str, raw_content: str | None = None):
        super().__init__(message)
        self.raw_content = (raw_content or '')[:8000]


class Planner(Protocol):
    def decide(self, state: dict[str, Any], timeout_s: float) -> dict[str, Any]: ...


SYSTEM_PROMPT = """You are a CONSTRAINED fraud-investigation analyst for a fictional real-time payment risk prototype.
Return a single JSON object, not Markdown. You do NOT approve or decline payments; the bank's M4 policy layer
makes the final disposition. Your job is to produce an evidence-based investigation conclusion.

You can request ONLY the listed tools. Query only what you need.

Verdict semantics (your investigation conclusion, not the final payment decision):
- supports_decline: the observed evidence supports elevated fraud risk and human review is warranted.
  This NEVER auto-declines a payment. You may use it when E1 evidence meaningfully supports risk.
- supports_pass: the observed evidence supports low risk. This NEVER auto-approves a payment; the caller
  independently requires verified E2/E3 exclusionary evidence before any PASS. You may state this as your
  risk judgment even when the available evidence is only E1.
- inconclusive: the evidence is genuinely insufficient or conflicting. This is a valid conclusion.

Evidence grades:
- E1 = unverified proxy/simulated history, including SQLite/MCP history. E1 NEVER becomes E2/E3.
- E2 = independently verified evidence.
- E3 = authoritative verified evidence / exclusion.
Do NOT choose inconclusive merely because all evidence is E1. If E1 evidence meaningfully supports
elevated risk (for example a new device plus a new payee plus unusual velocity or amount), use
supports_decline. Missing evidence is never proof of safety.

Some tools may return independent verification records. Their presence in SQLite/MCP is NOT enough
to treat them as E2/E3: check `qualification`, source system, verification method, observation and
availability time, validity, transaction specificity and account linkage. A customer confirmation
is supporting evidence only and does not rule out coercion; a single confirmation must not be used
as proof of safety. If verification records conflict, treat the transaction conservatively.

Never cite an evidence_id/exclusion_id that is absent from observations. Never claim verification you
do not have. Confidence is your own certainty, not a calibrated probability.
Do not ask for database, file, Internet, or ground-truth access.
Respond with JSON only, no code fences, no explanation outside JSON.

Examples:
{"action":"call_tools","tools":["beneficiary_history","velocity"]}
{"action":"finish","verdict":"supports_pass|inconclusive|supports_decline",
 "evidence_ids":["beneficiary_history.beneficiary_age_days"],
 "exclusion_ids":[],"confidence":0.5}"""

FINALIZATION_PROMPT = """FINALIZATION TURN: the investigation budget is exhausted. No further tool calls are
possible or allowed. You MUST return exactly one JSON object with action="finish" and one of the three
verdicts. Do NOT return action="call_tool" or action="call_tools". Cite only evidence ids already present
in observations. If the evidence is genuinely insufficient or conflicting, use "inconclusive"."""


@dataclass
class OpenAICompatiblePlanner:
    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> 'OpenAICompatiblePlanner | None':
        key = os.environ.get('M5_LLM_API_KEY', '').strip()
        base = os.environ.get('M5_LLM_BASE_URL', '').strip()
        model = os.environ.get('M5_LLM_MODEL', '').strip()
        if not (key and base and model):
            return None
        parsed = urlparse(base)
        if parsed.scheme != 'https' or not parsed.hostname:
            raise ValueError('M5_LLM_BASE_URL 必须为 HTTPS 端点')
        return cls(key, base.rstrip('/'), model)

    @staticmethod
    def _parse_json_object(text: str) -> Any:
        """严格解析 JSON；仅容忍 Markdown code fence 或 JSON 前后的少量说明文字。"""
        text = text.strip()
        if text.startswith('```'):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            text = '\n'.join(lines).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find('{'), text.rfind('}')
            if start >= 0 and end > start:
                return json.loads(text[start:end + 1])
            raise

    def decide(self, state: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        if timeout_s <= 0:
            raise ModelError('Agent latency budget exhausted before request')
        # compatible /v1 => /v1/chat/completions；若已带 chat/completions 不重复拼接
        endpoint = (self.base_url if self.base_url.endswith('/chat/completions')
                    else self.base_url + '/chat/completions')
        must_finish = bool(state.get('must_finish'))
        try:
            finalize_attempt = int(state.get('finalize_attempt', 1) or 1)
        except (TypeError, ValueError):
            finalize_attempt = 1
        system = SYSTEM_PROMPT + ('\n\n' + FINALIZATION_PROMPT if must_finish else '')
        if must_finish and finalize_attempt > 1:
            system += ('\n\nYour previous finalization response was invalid because it did not '
                       'use action="finish". This is the last chance: return action="finish" '
                       'with one verdict and only evidence ids already present in observations.')
        payload = {'model': self.model, 'temperature': 0,
                   'messages': [{'role': 'system', 'content': system},
                                {'role': 'user', 'content': json.dumps(state, ensure_ascii=False)}]}
        req = Request(endpoint, data=json.dumps(payload).encode('utf-8'),
                      headers={'Authorization': 'Bearer ' + self.api_key,
                               'Content-Type': 'application/json'}, method='POST')
        try:
            with urlopen(req, timeout=max(0.1, timeout_s)) as resp:
                status = getattr(resp, 'status', 200)
                if status != 200:
                    raise ModelError(f'HTTP {status}')
                raw_body = resp.read(1_000_000)
        except HTTPError as exc:
            detail = ''
            try:
                detail = exc.read(500).decode('utf-8', 'replace')
            except Exception:
                pass
            raise ModelError(f'HTTP {exc.code}: {detail[:200]}') from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelError(f'{type(exc).__name__}: {str(exc)[:220]}') from exc

        try:
            body = json.loads(raw_body.decode('utf-8'))
            choice = body['choices'][0]
            content = choice['message']['content']
        except (UnicodeDecodeError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ModelError(f'Malformed chat-completions response: {type(exc).__name__}') from exc
        if isinstance(content, list):
            content = ''.join(p.get('text', '') for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise ModelError('Model content is empty or not text')
        content = content.strip()
        try:
            answer = self._parse_json_object(content)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ModelError(f'Model output is not valid JSON: {type(exc).__name__}',
                             raw_content=content) from exc
        if not isinstance(answer, dict):
            raise ModelError('Model JSON root must be object', raw_content=content)

        # 传输元数据：Agent 会保存到 llm_turns，不参与 verdict 解析。
        answer['_m5_raw_content'] = content[:8000]
        answer['_m5_finish_reason'] = choice.get('finish_reason')
        usage = body.get('usage')
        answer['_m5_usage'] = usage if isinstance(usage, dict) else None
        answer['_m5_response_model'] = body.get('model')
        return answer
