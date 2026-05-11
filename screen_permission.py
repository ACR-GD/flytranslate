from __future__ import annotations


def ensure_screen_recording_permission() -> tuple[bool, str]:
    """
    Returns (ok, message).
    - ok=True: permission granted or check skipped
    - ok=False: permission denied or API error
    """
    try:
        import Quartz
    except Exception:
        # If Quartz is unavailable, do not block startup.
        return True, ""

    try:
        preflight = bool(Quartz.CGPreflightScreenCaptureAccess())
        if preflight:
            return True, ""

        # May open the system permission prompt.
        granted_now = bool(Quartz.CGRequestScreenCaptureAccess())
        if granted_now:
            return True, ""

        return (
            False,
            "Screen Recording permission denied.\n\n"
            "Open System Settings > Privacy & Security >\n"
            "Screen & System Audio Recording.\n"
            "Turn the FlyTranslate switch ON (blue), then quit and reopen FlyTranslate.\n\n"
            "If you run `python app.py` from Terminal, enable Screen Recording\n"
            "for that terminal app (or iTerm, etc.), not only FlyTranslate.app.",
        )
    except Exception as exc:
        return False, f"Could not verify screen permission: {exc}"

