"""The wearer's screen fit: making one, keeping it on disk, bringing it back, and doubting it."""
from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from .calibration_store import CalibrationStore, FitMapping, Quarantines, SavedFit
from .desktop import Display, Pixel, Point, display_pixel, virtual_normalized
from .errors import CommandError
from .fit_screens import FitPlan, FitScreens, FitSurface, fit_seconds

if TYPE_CHECKING:
    from .camera_session import CameraSession
    from .desktop_output import DesktopOutput
    from .shared_tracking import FitView, SharedTracking
    from .tracking import Live

logger = logging.getLogger(__name__)

MOVED = "The glasses may have moved. Settle them and check the screen fit."


# The wearer's fit is always in exactly one of the states below, and each holds only what belongs to it.

@dataclass
class Looking:
    """The saved fits have not been read yet for this session and these screens."""
    read_failed: bool = False
    """The file could not be opened, and the log says so."""


@dataclass
class NoFit:
    """None was found, or the one in use is gone. Only new dots help now."""


@dataclass
class InUse:
    """A fit that passed its checks."""
    fit: SavedFit
    surface: FitSurface
    save_again_at: float | None = None
    """When to try the disk again. None once the fit is saved."""


@dataclass
class InDoubt:
    """The glasses may have moved, so every fit of these cameras may only be tested, not used."""
    was_in_use: InUse | None = None
    """It is still drawn while the eyes disagree."""
    waits_at: Pixel | None = None
    """Where the dot was."""
    needs_full: bool = False
    """The check of a saved fit failed, so only a new one will do."""


@dataclass
class FollowingDots:
    """The dots of a new fit or a check, until the app has seen how they ended."""
    surface: FitSurface
    before: Looking | NoFit | InDoubt
    """The state to return to. A fit that was in use waits in ``ScreenFit._previous``."""


class _Previous(NamedTuple):
    """A checked fit to go back to: when its replacement fails or is cancelled, or its screens come back."""
    in_use: InUse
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
        self._state: Looking | NoFit | InUse | InDoubt | FollowingDots = Looking()
        self._previous: _Previous | None = None
        # When a fit was last in use. Once a pupil has been picked anew after that, the older fits stay gone.
        self._generation: int | None = None
        self._scope = "main"
        self.failure: str | None = None  # Why the last dots ended without a new fit.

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
        return self._doubt is None and self.surface is not None and runtime is not None and runtime.fit.usable

    @property
    def _doubt(self) -> InDoubt | None:
        """It lasts while the wearer follows the dots that may end it."""
        state = self._state.before if isinstance(self._state, FollowingDots) else self._state
        return state if isinstance(state, InDoubt) else None

    @property
    def suspect(self) -> bool:
        """The glasses may have moved, and no check has passed since."""
        return self._doubt is not None

    @property
    def needs_full(self) -> bool:
        """A short check cannot end the doubt."""
        doubt = self._doubt
        return doubt is not None and doubt.needs_full

    @property
    def _drawn(self) -> InUse | None:
        """The fit in use, or the one that was when the doubt came."""
        state = self._state.was_in_use if isinstance(self._state, InDoubt) else self._state
        return state if isinstance(state, InUse) else None

    @property
    def surface(self) -> FitSurface | None:
        """The screens of the fit in use or being made."""
        state = self._state if isinstance(self._state, FollowingDots) else self._drawn
        return state.surface if state is not None else None

    @property
    def offset(self) -> Point:
        """How far the wearer has moved the dot. Only a fit in use can be adjusted."""
        drawn = self._drawn
        return drawn.fit.offset if drawn is not None else (0.0, 0.0)

    @offset.setter
    def offset(self, offset: Point) -> None:
        if isinstance(self._state, InUse):
            self._state.fit = self._state.fit._replace(offset=offset)

    @property
    def saved(self) -> bool:
        """False while the fit in use could not be written to disk."""
        return not isinstance(self._state, InUse) or self._state.save_again_at is None

    @property
    def scope(self) -> str:
        return self._scope if len(self.screens.displays) > 1 else "main"

    @property
    def displays(self) -> tuple[Display, ...]:
        """The screens gaze is on."""
        surface = self.surface
        return surface.displays if surface is not None else self.screens.displays

    def waiting_point(self) -> Pixel:
        """Where the dot waits while the fit is in doubt: where it was, else low on the main screen."""
        main = next((d for d in self.screens.displays if d.primary), self.screens.displays[0])
        doubt = self._doubt
        point = (doubt.waits_at if doubt else None) or main.point((0.5, 0.95))
        assert point is not None  # Every fraction from 0 to 1 is on the screen.
        return point

    def plan(self, scope: str, *, check: bool = False) -> FitPlan:
        surface = self.screens.surface(scope)
        train, checks = surface.targets()
        # The first dot is shown again between the two sets, to notice glasses that moved.
        short = 1 + len(checks)
        count = len(train) + short
        if self._can_be_short(scope, surface, check):
            return FitPlan(count, fit_seconds(count), short, fit_seconds(short))
        return FitPlan(count, fit_seconds(count))

    def _can_be_short(self, scope: str, surface: FitSurface, check: bool) -> bool:
        """Whether a few dots can test the fit in use, or prove a doubted one right again."""
        runtime = self._cameras.runtime
        if runtime is None or surface.mode != "quick":
            return False
        if check and self.usable:
            with runtime.lock:
                return self.displays == surface.displays and runtime.session.can_recheck(surface.size)
        doubted = self._doubted_fit(runtime, scope)
        prior = runtime.read_fit(doubted.mapping) if doubted else None
        return prior is not None and prior.fit.can_recheck() and prior.fit.size == surface.size

    def _doubted_fit(self, runtime: SharedTracking, scope: str) -> SavedFit | None:
        """The saved fit for these screens, while a check of it may still end the doubt."""
        doubt = self._doubt
        if doubt is None or doubt.needs_full or self.store is None:
            return None
        return self.store.find(self.screens.fingerprints_for(runtime, scope), self.screens.monitors)

    # Making one.

    def start(self, scope: str, *, check: bool) -> None:
        """Show the dots of a new fit, or with check a few that test the one in use."""
        runtime, surface = self._cameras.open_runtime, self.screens.surface(scope)
        if check and self.plan(scope, check=True).check_targets is None:
            raise CommandError("No matching saved fit to check. Choose a new screen fit.")
        previous = self._keep()
        prior = previous.in_use.fit if previous else self._doubted_fit(runtime, scope)
        prior_target: Point | None = None
        if previous and not check:
            prior_target = virtual_normalized(previous.in_use.surface.displays,
                                              display_pixel(surface.displays[0], (0.5, 0.5)))
        if not runtime.calibrate(*surface.size, mode=surface.mode, require_presentation=True,
                                 targets=surface.targets()):
            raise CommandError("Both pupils need fresh tracking before calibration can start.")
        before = self._state.before if isinstance(self._state, FollowingDots) else self._state
        self._state = FollowingDots(surface, NoFit() if isinstance(before, InUse) else before)
        self._scope, self._previous = scope, previous or self._previous
        with runtime.lock:
            short = prior is not None and runtime.session.compare_previous(
                prior.mapping, prior.offset, recheck=check or self.suspect, prior_target=prior_target,
                check_only=check)
        if check and not short:
            runtime.cancel_calibration()
            self._end_dots()
            raise CommandError("The saved fit changed. Start again.")
        self.failure = None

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
        self._end_dots()  # Before anything that draws, which can fail.
        self._output.hide()

    def _end_dots(self) -> None:
        """No new fit came of them, so what was there before counts again."""
        if isinstance(self._state, FollowingDots):
            self._state = self._state.before
        self._restore_previous()

    def stop(self) -> None:
        """The cameras are about to close, and the fit in use ends with them."""
        self.take_warning()
        self._quarantines.retry()
        self._save_again()
        self._state = self._doubt or NoFit()
        self._previous = self.failure = None

    # Following it.

    def follow(self) -> bool:
        """Keep the wearer's saved fit in step with the session. True when there is news to publish."""
        runtime = self._cameras.runtime
        if runtime is None:
            return False
        with runtime.lock:  # Together, so that a fit which was doubted at once never counts as passed.
            warned, fit, confirmed = runtime.take_fit_warning(), runtime.fit, runtime.assignment_confirmed
        if warned:
            self._begin_doubt(runtime)
        if not self._cameras.connected:
            return False
        if not confirmed:
            self._previous = None
            return False
        if isinstance(self._state, FollowingDots):
            if fit.stage == "failed":
                self._dots_failed(fit)
                return True
            if fit.usable:
                self._dots_passed(fit.sequence)
            elif fit.stage == "align":  # The session gave them up by itself.
                self._state = self._state.before
        if isinstance(self._state, Looking) and fit.stage == "align":
            return self._restore_saved(self._state)
        return False

    def _dots_failed(self, fit: FitView) -> None:
        self.failure = fit.message
        if fit.checking and (doubt := self._doubt):
            doubt.needs_full = True
        self._end_dots()

    def _dots_passed(self, last_frame: int) -> None:
        """Start using the fit that has just passed its checks, and save it."""
        mapping = self._cameras.open_runtime.export_calibration()
        if mapping is None:
            return  # The eyes have begun to disagree. The next frame hears of it.
        in_use = self._put_in_use(self._scope, mapping, (0.0, 0.0))
        self._output.start_fit(last_frame)
        if self.store is not None:
            self._save(self.store, in_use)

    def _put_in_use(self, scope: str, mapping: FitMapping, offset: Point) -> InUse:
        """The session gives gaze with this fit now, so nothing before it counts any more."""
        runtime = self._cameras.open_runtime
        fit = self.screens.name_fit(runtime, scope, mapping, offset)
        self._state = in_use = InUse(fit, self.screens.surface(scope))
        self._scope, self._previous, self._generation = scope, None, runtime.generation
        return in_use

    def _save(self, store: CalibrationStore, in_use: InUse) -> None:
        fit = in_use.fit
        in_use.save_again_at = time.monotonic() + self.RETRY_SECONDS
        try:
            if not self._quarantines.settled(store, fit.fingerprint["eyes"]):
                raise OSError("Could not mark the old screen fits for checking.")
            store.save(fit.fingerprint, fit.mapping, fit.offset)
        except OSError as error:
            self._say(f"The screen mapping works but could not be saved: {error}")
            return
        in_use.save_again_at = None

    def _save_again(self, now: float = math.inf) -> None:
        """Try once more to write the fit in use, with what the wearer has adjusted since, if that is due by now."""
        state = self._state
        if (isinstance(state, InUse) and state.save_again_at is not None and state.save_again_at <= now and
                self.store is not None and self.usable):
            self._save(self.store, state)
            if self.saved:
                self._say("The screen mapping is saved now.")

    def retry_saving(self) -> None:
        """Try again, now and then, to write what the disk has refused: marks of doubt, and the fit in use."""
        self._quarantines.retry_when_due()
        self._save_again(time.monotonic())

    # Doubting it.

    def take_warning(self) -> None:
        """Doubt every fit of these cameras once tracking has noticed that the glasses may have moved."""
        runtime = self._cameras.runtime
        if runtime is not None and runtime.take_fit_warning():
            self._begin_doubt(runtime)

    def _begin_doubt(self, runtime: SharedTracking) -> None:
        state = self._state
        doubt = self._doubt or InDoubt(state if isinstance(state, InUse) else None)
        if isinstance(state, FollowingDots):
            state.before = doubt
        else:
            self._state = doubt
        self._previous = None
        if self._output.dot.shown:
            doubt.waits_at = self._output.dot.shown.pixel
        self._output.forget_gaze()
        self._say(MOVED)
        if self.store is not None:
            self._quarantines.add(self.store, self.screens.fingerprint(runtime, "all")["eyes"])

    def _quarantine_unsaved(self, store: CalibrationStore, error: OSError) -> None:
        if self.store is not None and self.store.path == store.path:
            self._say(f"Could not save the fit warning. Check the screen fit before restarting: {error}")

    # Bringing one back.

    def change_layout(self, displays: tuple[Display, ...]) -> None:
        """Windows changed the screens. The fit in use comes back once its own screens are there again."""
        self.take_warning()
        had_screens = bool(self.screens.displays)
        if had_screens and (kept := self._keep()):
            self._save_again()  # The other screens may have a saved fit, which then takes the place of this one.
            self._previous = kept
        if self.running:
            self.failure = "The display layout changed during the fit. The new fit was stopped."
        self.screens = FitScreens(displays)
        if had_screens:
            self._leave_screens("The display layout changed. Set up screen gaze again.")
        if displays and not self._prefers_all_screens():
            self._restore_previous()

    def _leave_screens(self, message: str) -> None:
        self._state, self._scope = Looking(), "main"
        if self._cameras.runtime is not None:
            self._cameras.runtime.cancel_calibration(message)
        self._say(message)
        self._output.retry_point = None
        self._output.hide()
        self._output.presenter.reset()

    def _prefers_all_screens(self) -> bool:
        """Whether the wearer last chose a fit for all of these screens over the main screen's previous one."""
        previous, store = self._previous, self.store
        if previous is None or store is None or previous.in_use.fit.scope != "main" or len(self.screens.displays) < 2:
            return False
        found = store.find(self.screens.fingerprints(self._cameras.open_runtime), self.screens.monitors)
        if found is None or found.scope != "all":
            return False
        self._previous = None
        return True

    def _keep(self) -> _Previous | None:
        """The fit in use, to go back to later."""
        runtime = self._cameras.runtime
        if runtime is None or not self.usable or not runtime.assignment_confirmed:
            return None
        if isinstance(self._state, FollowingDots):  # It has passed since the last frame.
            self._dots_passed(runtime.fit.sequence)
        if not isinstance(self._state, InUse):
            return None
        self._generation = runtime.generation
        return _Previous(self._state, self._output.enabled)

    def _restore_previous(self) -> None:
        previous, runtime = self._previous, self._cameras.runtime
        if previous is None or runtime is None:
            return
        in_use = previous.in_use
        here = self.screens.match(runtime, in_use.fit)
        if here and not self._connections_unchanged():
            self._previous = None
            return
        with runtime.lock:
            fit = runtime.fit
            allowed = (self._cameras.connected and runtime.trusted and not fit.suspect and
                       self._generation == runtime.generation)
            if allowed and not here:
                return  # Its screens may still come back.
            self._previous = None
            if not allowed:
                return
            if fit.stage == "failed":
                runtime.cancel_calibration(self.failure or fit.message)
            if not runtime.restore_calibration(in_use.fit.mapping):
                return
        self._use(in_use.fit).save_again_at = in_use.save_again_at
        self._output.enabled = previous.output_enabled
        self._say("Restored the previous checked screen fit.")

    def _restore_saved(self, looking: Looking) -> bool:
        """Bring back the wearer's fit, once for each session and screen layout. True when one was found."""
        runtime, store = self._cameras.open_runtime, self.store
        if not self.screens.displays or store is None or self._generation not in (None, runtime.generation):
            return False
        candidates = self.screens.fingerprints(runtime)
        if not self._quarantines.settled(store, candidates[0]["eyes"]):
            self._state = InDoubt()
            self._output.enabled = True
            return False
        try:
            found = store.select(candidates, self.screens.monitors)
        except OSError:  # Another program may only be holding the file: look again next frame.
            if not looking.read_failed:
                logger.warning("Could not read the saved screen fits. Trying again on every frame.", exc_info=True)
            looking.read_failed = True
            return False
        self._state = NoFit()
        if found is None or not self.screens.match(runtime, found) or not self._connections_unchanged():
            return False
        if found.suspect:
            self._state, self._scope = InDoubt(), found.scope
            self._say(MOVED)
        elif runtime.restore_calibration(found.mapping):
            self._use(found)
            self._say("Restored your saved screen mapping. Set up screen gaze again only if the dot is off.")
        else:
            return False
        self._output.enabled = True
        return True

    def _use(self, fit: SavedFit) -> InUse:
        """The session has just taken over this earlier fit, so what belongs to it follows."""
        in_use = self._put_in_use(fit.scope, fit.mapping, fit.offset)
        self._output.start_fit()
        self._output.restart()
        if self.store is not None:
            self.store.bind(fit.fingerprint, fit.mapping)
            try:  # It may be saved under older screen names, or without its monitors.
                self.store.note_screens(in_use.fit.fingerprint, in_use.fit.mapping.get("monitors", {}))
            except OSError:
                logger.warning("Could not update the screen names of the saved fit", exc_info=True)
        return in_use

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
        saved, ready = found
        try:
            store.prefer(saved)
        except OSError as error:
            raise CommandError(f"Could not switch screen fits: {error}") from error
        # The eyes were followed while the file was written, and may have cast doubt on every fit.
        if not runtime.replace_fit(ready, current, generation):
            raise CommandError("Tracking changed while switching. Try again.")
        self.failure = None
        self._use(saved)
        self._output.start_fit(runtime.fit.sequence)

    def _saved_for(self, scope: str) -> tuple[SavedFit, Live] | None:
        """The trusted fit saved for the other choice of screens, ready for use."""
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
        ready = runtime.read_fit(found.mapping)
        if ready is None or ready.fit.size != self.screens.surface(scope).size:
            return None
        return found, ready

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
