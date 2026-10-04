from __future__ import annotations

import logging

from brovis.router import Router


def output_assistant_response(response: str, mode: str, router: Router, tts=None) -> None:
    outputs = _outputs_for_mode(mode)
    if "log" in outputs:
        logging.info("Assistant response: %s", response)
    if "type" in outputs:
        router.type_text(response, add_space=True)
    if "speak" in outputs:
        if tts is None:
            print(f"ASSISTANT: {response}")
            logging.info("TTS is off; printed assistant response instead.")
        else:
            tts.speak(response)


def _outputs_for_mode(mode: str) -> set[str]:
    if mode == "speak-log":
        return {"speak", "log"}
    if mode == "type-log":
        return {"type", "log"}
    if mode == "all":
        return {"speak", "log", "type"}
    return {mode}
