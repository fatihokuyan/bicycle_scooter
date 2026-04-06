from pathlib import Path

import pygame


class AlertManager:
    """Manages audio alerts for ADAS warnings."""

    def __init__(self, sound_path: Path) -> None:
        self.sound_path = Path(sound_path)
        self._mixer_initialized = False

    def _ensure_mixer(self) -> bool:
        """Initializes pygame mixer once and returns initialization status."""
        if self._mixer_initialized:
            return True

        try:
            pygame.mixer.init()
            self._mixer_initialized = True
            return True
        except Exception:
            return False

    def play_beep(self) -> bool:
        """Plays beep sound if available. Returns True when playback starts."""
        if not self.sound_path.exists():
            return False

        try:
            if not self._ensure_mixer():
                return False

            if not pygame.mixer.music.get_busy():
                pygame.mixer.music.load(str(self.sound_path))
                pygame.mixer.music.play()
                return True
        except Exception:
            return False

        return False
