"""The wearer's screen fit: making one, keeping it on disk, bringing it back, and doubting it."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .calibration_store import CalibrationStore, Quarantines, SavedFit
from .desktop import Display, display_pixel, virtual_normalized
from .errors import CommandError
from .fit_screens import FitPlan, FitScreens, FitSurface, fit_seconds

if TYPE_CHECKING:
    from .camera_session import CameraSession
    from .desktop_output import DesktopOutput
    from .tracking import CalibrationSession

logger = logging.getLogger(__name__)

Point = tuple[float, float]
MOVED = "The glasses may have moved. Settle them and check the screen fit."


@dataclass(frozen=True)
class _PreviousFit:
    """The fit to go back to when a new one fails, is cancelled, or the screens come back."""
    generation: int
    store: CalibrationStore | None
    fit: SavedFit
    output_enabled: bool


class ScreenFit:
    """One wearer's fit on one camera session. Runs on the app's own thread.

    The session holds the fit itself and moves it on. This class knows which screens it covers,
    which file it belongs to, and whether it can be trusted after what has happened since."""
    RETRY_SECONDS = 1

    def __init__(self, cameras: CameraSession, output: DesktopOutput, store: CalibrationStore | None,
                 say: Callable[[str], None]):
        self._cameras, self._output, self.store, self._say = cameras, output, store, say
        self._quarantines = Quarantines(self._quarantine_unsaved)
        self.screens = FitScreens()
        self.forget()

    def forget(self) -> None:
        """Another wearer or another camera session: nothing known about the last fit holds."""
        self.saved = True  # False while the fit in use could not be written to disk.
        self._next_save = 0.0
        self.failure: str | None = None
        self.surface: FitSurface | None = None  # The screens of the fit in use or being made.
        self._previous: _PreviousFit | None = None
        self._read_failed = False
        self._generation: int | None = None  # A fit made or restored before a pupil was picked again stays gone.
        self._forget_layout()

    def _forget_layout(self) -> None:
        self._scope = "main"
        self._short_check = False
        self._saved_id: int | None = None
        # The session and screens whose saved fit was already looked for.
        self._looked_for: tuple[object, ...] | None = None
        self.offset: Point = (0.0, 0.0)
        self._trust()

    def _trust(self) -> None:
        self.suspect = False
        self.needs_full = False  # The short check of a doubted fit failed, so only a new fit will do.
        self._suspect_point: tuple[int, int] | None = None

    # What it is.

    @property
    def running(self) -> bool:
        """The wearer is following the dots."""
        runtime = self._cameras.runtime
        return runtime is not None and runtime.fit.running

    @property
    def usable(self) -> bool:
        """There is a checked fit and no reason to doubt it."""
        runtime = self._cameras.runtime
        return not self.suspect and runtime is not None and self.surface is not None and runtime.fit.usable

    @property
    def scope(self) -> str:
        return self._scope if len(self.screens.displays) > 1 else "main"

    @property
    def displays(self) -> tuple[Display, ...]:
        """The screens gaze is on."""
        return self.surface.displays if self.surface is not None else self.screens.displays

    def waiting_point(self) -> tuple[int, int]:
        """Where the dot waits while the fit is in doubt: where it was, else low on the main screen."""
        main = next((d for d in self.screens.displays if d.primary), self.screens.displays[0])
        point = self._suspect_point or main.point((0.5, 0.95))
        assert point is not None  # Every fraction from 0 to 1 is on the screen.
        return point

    def plan(self, scope: str, *, check: bool = False) -> FitPlan:
        surface = self.screens.surface(scope)
        train, checks = surface.targets()
        # The first dot is shown again between the two sets, to notice glasses that moved.
        short = 1 + len(checks)
        count = len(train) + short
        eligible = self.suspect and self._short_check
        if check and self.usable:
            runtime = self._cameras.open_runtime
            with runtime.lock:
                eligible = (self.displays == surface.displays and runtime.fit.size == surface.size and
                            runtime.session.can_recheck())
        if eligible and not self.needs_full and surface.mode == "quick":
            return FitPlan(count, fit_seconds(count), short, fit_seconds(short))
        return FitPlan(count, fit_seconds(count))

    # Making one.

    def start(self, scope: str, *, check: bool) -> None:
        """Show the dots of a new fit, or with check a few that test the one in use."""
        previous = self._remember()
        self._show_dots(scope, previous, check)
        self.failure = None
        if previous is not None:
            self._previous = previous

    def _show_dots(self, scope: str, previous: _PreviousFit | None, check: bool) -> None:
        runtime, surface = self._cameras.open_runtime, self.screens.surface(scope)
        if check and self.plan(scope, check=True).check_targets is None:
            raise CommandError("No matching saved fit to check. Choose a new screen fit.")
        prior: tuple[dict[str, Any], Point] | None = None
        prior_target: Point | None = None
        if previous:
            prior = previous.fit.mapping, previous.fit.offset
            if not check:
                old = self.screens.surface(previous.fit.scope)
                prior_target = virtual_normalized(old.displays, display_pixel(surface.displays[0], (0.5, 0.5)))
        elif self.suspect and not self.needs_full and self.store is not None:
            found = self.store.find(self.screens.fingerprints_for(runtime, scope), self.screens.monitors)
            if found:
                prior = found.mapping, found.offset
        if not runtime.calibrate(*surface.size, mode=surface.mode, require_presentation=True,
                                 targets=surface.targets()):
            raise CommandError("Both pupils need fresh tracking before calibration can start.")
        self._scope, self.surface = scope, surface
        with runtime.lock:
            short = prior is not None and runtime.session.compare_previous(
                *prior, recheck=check or self.suspect, prior_target=prior_target, check_only=check)
        if check and not short:
            runtime.cancel_calibration()
            self._previous = previous
            self._restore_previous()
            raise CommandError("The saved fit changed. Start again.")

    def cancel(self) -> None:
        """Stop the dots and go back to the fit before."""
        self.take_warning()
        if self.running:
            self._cameras.open_runtime.cancel_calibration()
            self._leave_dots("Screen fit cancelled.")

    def abandon(self, reason: str) -> None:
        """The same when the dots cannot be shown."""
        self.take_warning()
        self._cameras.open_runtime.cancel_calibration(reason)
        self._leave_dots(reason)

    def _leave_dots(self, reason: str) -> None:
        self.failure = reason
        self._output.enabled = self.suspect
        self._restore_previous()  # Before anything that draws, which can fail.
        self._output.hide()

    def stop(self) -> None:
        """The cameras are about to close, and the fit in use ends with them."""
        self.take_warning()
        self._quarantines.retry()
        self._save_again()
        self._previous = self.failure = self.surface = None

    # Following it.

    def follow(self) -> bool:
        """Keep the wearer's saved fit in step with the session. True when there is news to publish."""
        self.take_warning()
        runtime = self._cameras.runtime
        if runtime is None or not self._cameras.connected:
            return False
        with runtime.lock:
            fit, confirmed = runtime.fit, runtime.assignment_confirmed
        if not confirmed:
            self._previous = None
        elif fit.stage == "failed" and self.failure is None:
            self.failure = fit.message
            self.needs_full = self.needs_full or fit.checking
            if fit.suspect:
                self._previous = None
            self._restore_previous()
            return True
        elif fit.usable:
            self._keep_passed(fit.calibration_id, fit.sequence)
        elif fit.stage == "align":
            return self._restore_saved()
        return False

    def _keep_passed(self, calibration_id: int, last_frame: int) -> None:
        """Start using a fit that has just passed its check, and save it."""
        self._previous = None
        if calibration_id == self._saved_id or self.surface is None:
            return
        self._output.start_fit(last_frame)
        self.offset = (0.0, 0.0)
        self._trust()
        self._generation = self._cameras.open_runtime.generation
        if self.store is not None:
            mapping = self._export()
            if mapping is None:
                return
            self.saved = self._save(self.store, mapping)
        self._saved_id = calibration_id

    def _save(self, store: CalibrationStore, mapping: dict[str, Any]) -> bool:
        fingerprint = self.screens.fingerprint(self._cameras.open_runtime, self._scope)
        self._next_save = time.monotonic() + self.RETRY_SECONDS
        try:
            if not self._quarantines.settled(store, fingerprint["eyes"]):
                raise OSError("Could not mark the old screen fits for checking.")
            store.save(fingerprint, mapping, self.offset)
        except OSError as error:
            self._say(f"The screen mapping works but could not be saved: {error}")
            return False
        return True

    def _save_again(self) -> None:
        """Try once more to write the fit in use, with what the wearer has adjusted since."""
        if self.saved or self.store is None or not self.usable:
            return
        mapping = self._export()
        if mapping is not None:
            self.saved = self._save(self.store, mapping)
            if self.saved:
                self._say("The screen mapping is saved now.")

    def retry_saving(self) -> None:
        """Try again, now and then, to write what the disk has refused: marks of doubt, and the fit in use."""
        self._quarantines.retry_when_due()
        if time.monotonic() >= self._next_save:
            self._save_again()

    def _export(self) -> dict[str, Any] | None:
        """The active fit as it is saved, with the monitors it was made on."""
        mapping, monitors = self._cameras.open_runtime.export_calibration(), self.screens.monitors_for(self._scope)
        return {**mapping, "monitors": monitors} if mapping and monitors else mapping

    # Doubting it.

    def take_warning(self) -> None:
        """Doubt every fit of these cameras once tracking has noticed that the glasses may have moved."""
        runtime = self._cameras.runtime
        if runtime is None or not runtime.take_fit_warning():
            return
        self.suspect = True
        self._previous = None
        if self._output.dot.shown:
            self._suspect_point = self._output.dot.shown.pixel
        self._output.forget_gaze()
        self._say(MOVED)
        if self.store is not None:
            self._quarantines.add(self.store, self.screens.fingerprint(runtime, "all")["eyes"])
            self._look_for_short_check(self.store)

    def _look_for_short_check(self, store: CalibrationStore) -> None:
        """Whether the saved main-screen fit can prove itself with a few dots."""
        self._short_check = False
        if not self.screens.main_is_known:
            return
        runtime = self._cameras.open_runtime
        found = store.find(self.screens.fingerprints_for(runtime, "main"), self.screens.monitors)
        prior = runtime.read_fit(found.mapping) if found else None
        self._short_check = (prior is not None and prior.can_recheck() and
                             (prior.width, prior.height) == self.screens.surface("main").size)

    def _quarantine_unsaved(self, store: CalibrationStore, error: OSError) -> None:
        if self.store is not None and self.store.path == store.path:
            self._say(f"Could not save the fit warning. Check the screen fit before restarting: {error}")

    # Bringing one back.

    def change_layout(self, displays: tuple[Display, ...]) -> None:
        """Windows changed the screens. The fit in use comes back once its own screens are there again."""
        self.take_warning()
        had_screens = bool(self.screens.displays)
        if had_screens and self.usable:
            self._previous = self._remember()
            self._generation = self._cameras.open_runtime.generation
        if self.running:
            self.failure = "The display layout changed during the fit. The new fit was stopped."
        self.screens = FitScreens(displays)
        if had_screens:
            self._drop("The display layout changed. Set up screen gaze again.")
        previous = self._previous
        if not displays or previous is None:
            return
        if previous.store and previous.fit.scope == "main" and len(displays) > 1:
            preferred = previous.store.find(self.screens.fingerprints(self._cameras.open_runtime),
                                            self.screens.monitors)
            if preferred and preferred.scope == "all":
                self._previous = None
        self._restore_previous()

    def _drop(self, message: str) -> None:
        runtime = self._cameras.runtime
        if runtime is not None:
            with runtime.lock:
                if runtime.fit.suspect:
                    self._previous = None
                runtime.cancel_calibration(message)
        self.surface = None
        self._forget_layout()
        self._say(message)
        self._output.retry_point = None
        self._output.hide()
        self._output.presenter.reset()

    def _remember(self) -> _PreviousFit | None:
        runtime = self._cameras.runtime
        if runtime is None or not self.usable:
            return None
        with runtime.lock:
            mapping = self._export()
            if mapping is None or not runtime.assignment_confirmed:
                return None
            fit = SavedFit(self.screens.fingerprint(runtime, self._scope), mapping, self.offset)
            return _PreviousFit(runtime.generation, self.store, fit, self._output.enabled)

    def _restore_previous(self) -> None:
        previous, runtime = self._previous, self._cameras.runtime
        if previous is None or runtime is None:
            return
        here = self.screens.match(runtime, previous.fit)
        if here and not self._connections_unchanged():
            self._previous = None
            return
        with runtime.lock:
            fit = runtime.fit
            if (not self._cameras.connected or not runtime.trusted or fit.suspect or
                    previous.generation != runtime.generation or previous.store is not self.store):
                self._previous = None
                return
            if not here:
                return
            self._previous = None
            if fit.stage == "failed":
                runtime.cancel_calibration(self.failure or fit.message)
            if not runtime.restore_calibration(previous.fit.mapping):
                return
        self._use(previous.fit)
        self._output.enabled = previous.output_enabled
        self._say("Restored the previous checked screen fit.")

    def _restore_saved(self) -> bool:
        """Bring back the wearer's fit, once for each session and screen layout. True when one was found."""
        runtime, key = self._cameras.open_runtime, (self._cameras.runtime_id, self.screens.displays)
        if (key == self._looked_for or not self.screens.displays or self.store is None or
                self._generation not in (None, runtime.generation) or self._saved_id is not None):
            return False
        self._looked_for = key
        candidates = self.screens.fingerprints(runtime)
        if not self._quarantines.settled(self.store, candidates[0]["eyes"]):
            self.suspect = self._output.enabled = True
            return False
        try:
            found = self.store.select(candidates, self.screens.monitors)
        except OSError:
            self._looked_for = None  # Another program may only be holding the file: look again next frame.
            if not self._read_failed:
                logger.warning("Could not read the saved screen fits. Trying again on every frame.", exc_info=True)
            self._read_failed = True
            return False
        self._read_failed = False
        if found is None:
            return False
        if not self.screens.match(runtime, found) or not self._connections_unchanged():
            return False
        if found.suspect:
            self._scope = found.scope
            self._look_for_short_check(self.store)
            self.suspect = True
            self._say(MOVED)
        elif runtime.restore_calibration(found.mapping):
            self._use(found)
            self.saved = True
            self._say("Restored your saved screen mapping. Set up screen gaze again only if the dot is off.")
        else:
            return False
        self._output.enabled = True
        return True

    def _use(self, fit: SavedFit) -> None:
        """The session has just taken over this fit, so what belongs to it follows."""
        self._scope = fit.scope
        self.surface = self.screens.surface(self._scope)
        self._saved_id = fit.mapping["calibration_id"]
        self._generation = self._cameras.open_runtime.generation
        self._trust()
        self.offset = fit.offset
        self._output.start_fit()
        self._output.restart()
        if self.store is not None:
            self.store.bind(fit.fingerprint, fit.mapping)
            self._note_screens(self.store)

    def _note_screens(self, store: CalibrationStore) -> None:
        """The fit in use may be saved under older screen names, or without its monitors."""
        try:
            store.note_screens(self.screens.fingerprint(self._cameras.open_runtime, self._scope),
                               self.screens.monitors_for(self._scope))
        except OSError:
            logger.warning("Could not update the screen names of the saved fit", exc_info=True)

    def _connections_unchanged(self) -> bool:
        try:
            self._cameras.open_runtime.check_camera_connections()
        except (OSError, RuntimeError) as error:
            self._say(str(error))
            return False
        return True

    # Another saved one.

    def can_use_saved(self, scope: str) -> bool:
        return self._saved_for(scope) is not None

    def use_saved(self, scope: str) -> None:
        """Switch between the main screen and all screens without new dots."""
        self.take_warning()
        runtime, store = self._cameras.runtime, self.store
        if runtime is None or not self._connections_unchanged():
            raise CommandError("Confirm the eye cameras before changing screens.")
        with runtime.lock:
            current, generation = runtime.fit, runtime.generation
        found = self._saved_for(scope)
        if store is None or found is None:
            raise CommandError("No matching saved fit for those screens.")
        saved, session = found
        try:
            store.prefer(saved)
        except OSError as error:
            raise CommandError(f"Could not switch screen fits: {error}") from error
        # The eyes were followed while the file was written, and may have cast doubt on every fit.
        if not runtime.replace_fit(session, current, generation):
            raise CommandError("Tracking changed while switching. Try again.")
        self._previous = self.failure = None
        self._use(saved)
        self.saved = True
        self._output.start_fit(session.gaze.sequence)

    def _saved_for(self, scope: str) -> tuple[SavedFit, CalibrationSession] | None:
        """The trusted fit saved for the other choice of screens, already running in a session of its own."""
        runtime = self._cameras.runtime
        if (runtime is None or scope not in ("main", "all") or scope == self.scope or
                len(self.screens.displays) < 2 or not self._cameras.connected or not self.usable or
                not self.store or self._quarantines.waiting_for(self.store) or not runtime.trusted or
                runtime.motion is not None):
            return None
        found = self.store.find([fingerprint for fingerprint in self.screens.fingerprints(runtime)
                                 if fingerprint.get("scope", "all") == scope], self.screens.monitors)
        if not found or found.suspect or not self.screens.match(runtime, found):
            return None
        session = runtime.read_fit(found.mapping)
        if session is None or (session.width, session.height) != self.screens.surface(scope).size:
            return None
        return found, session

    def saved_mode(self) -> str | None:
        """The other camera mode ("fast" or "detail"), when this same setup has
        a trusted fit saved for it. Raises OSError when the file cannot be opened right now."""
        runtime = self._cameras.runtime
        if runtime is None or not self._cameras.tracking or self.store is None or self.suspect:
            return None
        if runtime.fit.stage != "align" or runtime.fit.suspect:
            return None
        other = "fast" if runtime.eye_mode == "detail" else "detail"
        found = self.store.find([{**fingerprint, "eye_mode": other}
                                 for fingerprint in self.screens.fingerprints(runtime)], self.screens.monitors,
                                required=True)
        if found is None or found.suspect:
            return None
        here = found._replace(fingerprint={**found.fingerprint, "eye_mode": runtime.eye_mode})
        return other if self.screens.match(runtime, here) and runtime.read_fit(found.mapping) else None
