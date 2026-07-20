"""Adapter: espone il DataPizza Agent (tool + memoria) come `LLMService` Pipecat.

Riceve gli `LLMContextFrame` dall'aggregatore utente, estrae l'ultimo messaggio dell'utente,
chiama l'Agent DataPizza in **streaming** (`a_stream_invoke`) e inoltra i token come
`LLMTextFrame` verso il TTS (che parte frase-per-frase). Tutti gli altri frame vengono
inoltrati a valle (come l'OpenAILLMService), altrimenti il TTS non riceve i frame di sistema.

Lo stream DataPizza yield-a:
- `ClientResponse` con `.delta` = token della risposta;
- `StepResult` con `.tools_used` = un tool e' stato invocato (→ filler vocale anti-silenzio).
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FILLER = "Un attimo, controllo. "


class _ThinkFilter:
    """Sopprime un eventuale blocco <think>...</think> iniziale nello stream (Qwen)."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._emitting = False

    def feed(self, delta: str) -> str:
        if self._emitting:
            return delta
        self._buf += delta
        stripped = self._buf.lstrip()
        if stripped.startswith(self._OPEN):
            end = self._buf.find(self._CLOSE)
            if end == -1:
                return ""  # ancora dentro il blocco think
            self._emitting = True
            rest = self._buf[end + len(self._CLOSE) :].lstrip()
            self._buf = ""
            return rest
        if len(stripped) >= len(self._OPEN):
            self._emitting = True  # non e' un blocco think: emetti tutto
            out = self._buf
            self._buf = ""
            return out
        return ""

    def flush(self) -> str:
        out = "" if self._emitting else self._buf
        self._buf = ""
        self._emitting = True
        return out


class DataPizzaLLMService(LLMService):
    """Wrapper Pipecat attorno al DataPizza Agent (streaming token → frasi → TTS)."""

    def __init__(self, agent: Any, *, disable_thinking: bool = True, **kwargs: Any) -> None:
        # DataPizza gestisce prompt/parametri: settings LLM a None per soddisfare la
        # validazione di Pipecat (vuole tutti i campi valorizzati; None = non usato).
        settings = LLMSettings(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
        )
        super().__init__(settings=settings, **kwargs)
        self._agent = agent
        # Non-thinking di Qwen3.6: passato a vLLM via extra_body -> il modello NON genera il
        # ragionamento (che altrimenti costa secondi anche se poi viene tolto dall'output).
        self._gen_kwargs: dict[str, Any] = {}
        if disable_thinking:
            self._gen_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            await self.push_frame(LLMFullResponseStartFrame())
            try:
                await self._generate(frame.context)
            finally:
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            # CRUCIALE: inoltra tutti gli altri frame a valle, altrimenti il TTS non parte.
            await self.push_frame(frame, direction)

    @staticmethod
    def _last_user_text(context: Any) -> str:
        """Ultimo messaggio 'user' dal contesto (l'Agent tiene la history nella sua Memory)."""
        for message in reversed(context.messages):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):  # contenuto multi-parte {type:text,text:...}
                return " ".join(p.get("text", "") for p in content if isinstance(p, dict)).strip()
        return ""

    async def _generate(self, context: Any) -> None:
        user_text = self._last_user_text(context)
        if not user_text:
            return

        think = _ThinkFilter()
        pushed = False
        filler_said = False
        try:
            async for item in self._agent.a_stream_invoke(user_text, **self._gen_kwargs):
                delta = getattr(item, "delta", None)
                if delta:  # ClientResponse: token della risposta
                    out = think.feed(delta)
                    if out:
                        pushed = True
                        await self._push_llm_text(out)
                elif getattr(item, "tools_used", False) and not filler_said:
                    # StepResult con tool usato: riempi il silenzio prima della risposta finale.
                    filler_said = True
                    pushed = True
                    logger.info("DataPizza: tool invocato -> filler vocale")
                    await self._push_llm_text(_FILLER)
            tail = think.flush()
            if tail:
                pushed = True
                await self._push_llm_text(tail)
            if not pushed:  # nessun token in streaming -> fallback non-streaming
                result = await self._agent.a_run(user_text, **self._gen_kwargs)
                text = _THINK_RE.sub("", getattr(result, "text", None) or str(result)).strip()
                if text:
                    await self._push_llm_text(text)
        except Exception as exc:  # noqa: BLE001 (mostra l'errore ma non rompe la pipeline)
            logger.exception(f"DataPizza agent error: {exc}")
            await self._push_llm_text("Scusa, ho avuto un problema tecnico. Puoi ripetere?")
