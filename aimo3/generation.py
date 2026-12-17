"""Conversation state, streaming completions and Python tool dispatch."""

import time
from collections import deque
from contextlib import closing

from .config import Settings
from .prompts import PREFERENCE, PYTHON_TOOL, SYSTEM
from .selection import Attempt, TokenEntropy, extract_answer


class HarmonyChat:
    """Keep model-specific token and message handling behind a small interface."""

    def __init__(self):
        import openai_harmony as h

        self.h = h
        self.codec = h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS)
        self.stops = self.codec.stop_tokens_for_assistant_actions()

    def start(self, problem):
        h = self.h
        python = h.ToolNamespaceConfig(name="python", description=PYTHON_TOOL, tools=[])
        policy = (
            h.SystemContent.new()
            .with_model_identity(SYSTEM)
            .with_reasoning_effort(reasoning_effort=h.ReasoningEffort.HIGH)
            .with_tools(python)
        )
        return h.Conversation.from_messages(
            [
                h.Message.from_role_and_content(h.Role.SYSTEM, policy),
                h.Message.from_role_and_content(h.Role.USER, f"{problem} {PREFERENCE}"),
            ]
        )

    def encode(self, history):
        return self.codec.render_conversation_for_completion(
            history, self.h.Role.ASSISTANT
        )

    def receive(self, history, token_ids):
        messages = self.codec.parse_messages_from_completion_tokens(
            token_ids, self.h.Role.ASSISTANT
        )
        if not messages:
            return "stop", ""
        history.messages.extend(messages)
        msg = messages[-1]
        text = msg.content[0].text if msg.content else ""
        if msg.channel == "final":
            return "final", text
        if msg.recipient == "python":
            return "python", text
        return "continue", ""

    def respond(self, history, output):
        h = self.h
        channel = history.messages[-1].channel
        reply = h.Message(
            author=h.Author(role=h.Role.TOOL, name="python"),
            content=[h.TextContent(text=output)],
        ).with_recipient("assistant")
        history.messages.append(reply.with_channel(channel) if channel else reply)


class Generate:
    def __init__(self, settings: Settings, chat, client, workers):
        self.cfg = settings
        self.chat, self.client, self.workers = chat, client, workers

    def _stream(self, prompt, room, index, deadline):
        c = self.cfg
        return self.client.completions.create(
            model=c.model_name,
            stream=True,
            prompt=prompt,
            seed=c.attempt_seed(index),
            temperature=c.temperature,
            max_tokens=room,
            logprobs=c.logprobs,
            timeout=max(0.1, min(c.request_seconds, deadline - time.monotonic())),
            extra_body={
                "return_token_ids": True,
                "stop_token_ids": self.chat.stops,
                "min_p": c.min_p,
            },
        )

    def __call__(self, problem, index, deadline, cancel) -> Attempt:
        uncertainty = TokenEntropy()
        tokens = calls = errors = 0

        def stopped():
            return cancel.is_set() or time.monotonic() >= deadline

        def done(answer=None, failure=""):
            return Attempt(
                index + 1, answer, uncertainty.mean, tokens, calls, errors, failure
            )

        if stopped():
            return done(failure="cancelled")
        history = self.chat.start(problem)
        with self.workers.borrow() as python:
            for _ in range(self.cfg.max_turns):
                if stopped():
                    return done(failure="cancelled")
                prompt = self.chat.encode(history)
                room = self.cfg.context - len(prompt)
                if room < self.cfg.min_free_tokens:
                    return done(failure="context_limit")
                ids = []
                recent = deque(maxlen=self.cfg.lookback_chunks)
                with closing(self._stream(prompt, room, index, deadline)) as stream:
                    for response in stream:
                        if stopped():
                            return done(failure="cancelled")
                        if not response.choices:
                            continue
                        piece = response.choices[0]
                        fresh = getattr(piece, "token_ids", None) or []
                        ids.extend(fresh)
                        tokens += len(fresh)
                        if piece.logprobs is not None:
                            uncertainty.add(piece.logprobs.top_logprobs)
                        recent.append(piece.text or "")
                        if "}" in recent[-1]:
                            parsed = extract_answer("".join(recent))
                            if parsed is not None:
                                return done(parsed)
                if not ids:
                    return done(failure="empty_generation")
                event, text = self.chat.receive(history, ids)
                if event == "final":
                    answer = extract_answer(text)
                    return done(answer, "" if answer is not None else "unparsed")
                if event == "stop":
                    return done(failure="empty_message")
                if event == "python":
                    if stopped():
                        return done(failure="cancelled")
                    calls += 1
                    output, error = python.evaluate(text)
                    errors += int(error)
                    self.chat.respond(history, output)
        return done(failure="turn_limit")
