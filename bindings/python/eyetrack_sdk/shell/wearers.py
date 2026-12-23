"""Who is wearing the glasses, and the person being added."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple

from ..wearers import WearerDraft

if TYPE_CHECKING:
    from ..calibration_store import CalibrationStore
    from ..onboarding import SetupFlow
    from ..wearers import Wearer, WearerStore
    from .app import TrayApp

logger = logging.getLogger(__name__)


class _Before(NamedTuple):
    """What to go back to when the new person is not saved."""
    store: CalibrationStore | None
    paused: bool
    setup_suspended: bool


class Wearers:
    def __init__(self, shell: TrayApp, saved: WearerStore) -> None:
        self.shell, self.saved = shell, saved
        saved.clear_drafts()
        self.name: str | None = None
        """The selected person's name, kept so that showing it reads no files."""
        self.adding = False
        """Setup was opened for someone new."""
        self.draft: WearerDraft | None = None
        self._before = _Before(None, False, False)

    def restore(self) -> Wearer | None:
        """Use the person selected last time. Raises OSError while their file cannot be opened."""
        if wearer := self.current():
            wearer.read(required=True)
            self.name = wearer.name
            self.shell.controller.fit.store = wearer.store
        return wearer

    def current(self) -> Wearer | None:
        """The selected person, or the only one saved when nobody was ever selected."""
        selected = self.shell.settings["wearer"]
        if selected and (wearer := self.saved.get(selected)):
            return wearer
        listed = self.saved.list() if selected is None else []
        return listed[0] if len(listed) == 1 else None

    def must_choose(self) -> bool:
        """The selected person was deleted and others are saved. Never guess who wears the glasses now."""
        return self.shell.settings["wearer"] == "" and bool(self.saved.list())

    @property
    def shown_name(self) -> str | None:
        return self.draft.wearer.name if self.draft else self.name

    def check_name(self, name: str) -> str:
        name = self.saved.clean_name(name)
        existing, current = self.saved.find(name), self.current()
        if existing and (self.adding or current is None or current.id != existing.id):
            raise ValueError("That name is saved. Choose it in Wearers or add a different name.")
        return name

    def default_name(self) -> str:
        taken = {wearer.name.casefold() for wearer in self.saved.list()}
        number = 1
        while f"wearer {number}" in taken:
            number += 1
        return f"Wearer {number}"

    def begin(self, name: str) -> None:
        """Setup starts for this name. Someone new stays a draft until their fit passes."""
        name = self.check_name(name)
        if self.adding or (self.current() and not self.saved.find(name)):
            wearer = self._draft(name)
        else:
            self._drop_draft()
            wearer = self.saved.create(name)
            self._select(wearer)
        controller = self.shell.controller
        active = controller.fit.store
        if active is None or active.wearer != wearer.id or (self.draft and active is not wearer.store):
            controller.use_calibration_store(wearer.store)

    def _draft(self, name: str) -> Wearer:
        shell = self.shell
        if self.draft is None:
            self._before = _Before(shell.controller.fit.store, shell.paused, shell.setup_suspended)
        if self.draft is None or self.draft.wearer.name != name:
            draft = WearerDraft(self.saved, name)
            self._drop_draft()
            self.draft = draft
        return self.draft.wearer

    def _drop_draft(self) -> None:
        if self.draft:
            self.draft.close()
            self.draft = None

    def _select(self, wearer: Wearer) -> None:
        """Raises OSError when nothing can be saved for this person now, such as a new fit."""
        wearer.store.update_metadata()
        self.shell.settings.set(wearer=wearer.id)
        self.name = wearer.name

    def end_setup(self, flow: SetupFlow) -> bool:
        """Save the person being added if their fit passed, or go back to the one before.
        True when it went back."""
        self.adding = False
        if self.draft is None:
            return False
        draft, self.draft = self.draft, None
        saved = self._commit(draft, flow)
        if not saved:
            self._go_back(finished=flow.step == "done")
        try:
            draft.close()
        except OSError:
            logger.warning("Could not remove temporary setup data", exc_info=True)
            self.shell.notices.notify("Could not remove temporary setup data", kind="warning")
        window = self.shell.settings_window
        if window is not None and window.page == "wearers":
            window.show_page("wearers")
        return not saved

    def _commit(self, draft: WearerDraft, flow: SetupFlow) -> bool:
        controller = self.shell.controller
        if (flow.step != "done" or controller.fit.store is not draft.wearer.store
                or not controller.fit.usable or controller.fit.failure):
            return False
        try:
            draft.commit(self.shell.settings)
        except OSError:
            logger.warning("Could not save the new wearer", exc_info=True)
            self.shell.notices.notify("Could not save this wearer", "Your previous selection is unchanged.",
                                      kind="warning")
            return False
        self.name = draft.wearer.name
        return True

    def _go_back(self, *, finished: bool) -> None:
        shell, before = self.shell, self._before
        shell.setup_suspended = before.setup_suspended
        shell.paused = before.paused or shell.paused
        shell.controller.use_calibration_store(before.store)
        if shell.paused or shell.setup_needed:
            shell.controller.stop()
        elif not finished:
            shell.notices.notify("New wearer not saved", "Returning to your previous wearer.", seconds=3)

    def use(self, wearer_id: str) -> None:
        shell = self.shell
        wearer = self.saved.get(wearer_id)
        if wearer is None:
            return
        shell.close_setup()
        shell.head_movement.stop()
        try:
            self._select(wearer)
        except OSError:
            logger.warning("Could not switch wearer", exc_info=True)
            shell.notices.notify("Could not switch wearer", "Check that EyeTrack can save settings.", kind="warning")
            return
        shell.setup_suspended = False
        shell.controller.use_calibration_store(wearer.store)
        shell.start_cameras()
        shell.notices.notify(f"Wearer: {wearer.name}", "Tracking is paused." if shell.paused else
                             "Checking the saved fit" if wearer.has_mapping else "Set up the screen to see the dot.",
                             seconds=2.5)

    def delete(self, wearer_id: str) -> None:
        """Delete a person. When that fails, everything stays as it was, or a second try finishes it."""
        shell = self.shell
        shell.close_setup()
        active = shell.controller.fit.store
        if active is None or active.wearer != wearer_id:
            self.saved.delete(wearer_id)
            return
        selected = shell.settings["wearer"]
        shell.settings.set(wearer="")
        try:
            self.saved.delete(wearer_id)
        except (OSError, ValueError):
            try:
                shell.settings.set(wearer=selected)
            except OSError:
                logger.warning("Could not select the wearer again after a failed delete", exc_info=True)
            raise
        shell.head_movement.stop()
        shell.controller.use_calibration_store(None)
        shell.controller.stop()
        self.name = None
