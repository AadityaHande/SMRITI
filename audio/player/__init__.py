"""Persistent browser speech player component for SMRITI."""

from pathlib import Path
import streamlit.components.v1 as components

_player = components.declare_component(
    "smriti_speech_player",
    path=str(Path(__file__).parent.resolve()),
)


def render_speech_player(
    *,
    event_id: int,
    action: str,
    text: str = "",
    language: str = "en-IN",
    rate: float = 0.95,
) -> None:
    """Render the persistent browser speech engine and apply a new speech event."""
    _player(
        event_id=int(event_id),
        action=action,
        text=text,
        language=language,
        rate=max(0.7, min(float(rate), 1.2)),
        key="smriti_speech_player_component",
        default=None,
    )
