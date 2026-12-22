"""The choices before the dots: which screens, a check or a full fit, or a fit saved earlier."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout

from .widgets import Segmented

if TYPE_CHECKING:
    from ..fit_screens import FitPlan
    from ..onboarding import SetupFlow
    from .setup_host import SetupHost


class FitOptions:
    def __init__(self, flow: SetupFlow, env: SetupHost, *, saved_fit: bool) -> None:
        self.flow, self.env = flow, env
        self.saved_fit = saved_fit
        """This wearer had a saved fit when setup opened."""
        self._original_name = flow.name
        self._screens = env.controller.displays
        self._scope_chosen = False
        self._plan: FitPlan | None = None
        self._plan_key: tuple[object, ...] | None = None
        self.problem: str | None = None
        """Why no fit can be planned on these screens."""
        self._can_check = self._can_reuse = False
        self.scope = Segmented((("main", "Main screen"), ("all", "All screens")), env.controller.fit_scope)
        self.method = Segmented((("check", "Quick check"), ("full", "Full fit")), "check")
        self.restore = Segmented((("saved", "Saved fit"), ("full", "Full fit")), "saved")
        self.pickers = self.scope, self.method, self.restore
        self.scope.changed.connect(self._choose_scope)
        self.row = QHBoxLayout()
        self.row.addStretch()
        for picker, label in zip(self.pickers, ("Screens for your dot", "Check or replace the fit",
                                                "Use your saved fit or follow dots again")):
            picker.setAccessibleDescription(f"{label}. Use left and right arrows.")
            self.row.addWidget(picker, 0, Qt.AlignmentFlag.AlignCenter)
        self.row.addStretch()

    @property
    def fit_scope(self) -> str:
        return "main" if len(self.env.controller.displays) == 1 else self.scope.value

    @property
    def quick_check(self) -> bool:
        return self._can_check and self.method.value == "check"

    @property
    def using_saved(self) -> bool:
        return self._can_reuse and self.restore.value == "saved"

    @property
    def outdated(self) -> bool:
        """The screens changed since the wearer last saw these choices."""
        return self._screens != self.env.controller.displays

    def expects_saved_fit(self) -> bool:
        """Starting looks up a saved fit, so there may be no dots to follow."""
        flow = self.flow
        return bool(flow.plan and flow.plan.from_profile and (self.saved_fit or self.env.has_mapping())
                    and not self.env.shell.wearers.adding and not flow.name_error and flow.name == self._original_name)

    def can_start(self) -> bool:
        return bool(not self.problem and self.env.controller.displays and self.env.assignment_confirmed()
                    and self.env.views_ready() and self.env.controller.state["readiness"]["can_calibrate"])

    def _choose_scope(self, _value: str) -> None:
        self._scope_chosen = True
        self.restore.set_value("saved")
        self.method.set_value("check")

    def refresh(self) -> None:
        """Offer what fits this step and the screens connected now."""
        flow, env = self.flow, self.env
        self._follow_screens()
        usual_scope = self._usual_scope()
        if not self._scope_chosen and self.scope.value != usual_scope:
            self.scope.set_value(usual_scope)
        self.scope.setVisible(len(self._screens) > 1 and not flow.reviewing and self._dots_are_next())
        check = (flow.can_start_dots and env.has_mapping() and env.assignment_confirmed()
                 and not env.controller.needs_full_fit)
        self._make_plan(usual_scope, check)
        self._can_check = bool(check and self._plan and self._plan.check_targets and not self._can_reuse)
        self.restore.setVisible(self._can_reuse and not flow.reviewing)
        self.method.setVisible(self._can_check and not flow.reviewing)

    def _follow_screens(self) -> None:
        if self.outdated:
            self._screens = self.env.controller.displays
            self._scope_chosen = False
            if self.flow.step != "connect":
                self.flow.stop_countdown()

    def _usual_scope(self) -> str:
        new_wearer = self.flow.step == "connect" and self.flow.name != self._original_name
        return "main" if new_wearer or self.env.shell.wearers.adding else self.env.controller.fit_scope

    def _dots_are_next(self) -> bool:
        flow = self.flow
        if flow.step == "connect":
            return flow.can_continue and not self.expects_saved_fit()
        if flow.step == "fit":
            return flow.mode != "fit" and not flow.auto_start and not self.env.has_mapping()
        return flow.can_start_dots

    def _make_plan(self, usual_scope: str, check: bool) -> None:
        """Plan again only when something it depends on changed. Looking for a saved fit reads a file."""
        controller = self.env.controller
        key = (self._screens, self.fit_scope, controller.runtime_id, controller.fit_suspect, controller.needs_full_fit,
               check, controller.calibration_store, usual_scope)
        if key == self._plan_key or self.flow.screen_phase == "running":
            return
        self._plan_key = key
        self._can_reuse = False
        self._plan = self.problem = None
        if not self._screens:
            return
        try:
            self._plan = controller.fit_plan(self.fit_scope, check=check)
            if check and self.fit_scope != usual_scope:
                self._can_reuse = controller.can_use_saved_fit(self.fit_scope)
        except ValueError as error:
            self.problem = str(error)

    def use_saved(self) -> None:
        try:
            if not self.env.controller.can_use_saved_fit(self.fit_scope):
                raise ValueError("That fit is no longer available. Check the cameras and screens.")
            self.env.controller.use_saved_fit(self.fit_scope)
        except (ValueError, RuntimeError, OSError):
            self._plan_key = None
            raise

    def duration(self) -> str:
        """How many dots, on which screens and for how long. Or why there can be none."""
        count, plan = len(self.env.controller.displays), self._plan
        if count and self.problem:
            return self.problem
        if not count or plan is None:
            return "Connect a screen to continue"
        screens = "1 screen" if count == 1 else "Main screen" if self.fit_scope == "main" else f"{count} screens"
        if self.quick_check:
            return f"{screens}  ·  {plan.check_targets} dots  ·  about {plan.check_seconds} seconds"
        if self.env.fit_suspect() and not self.env.controller.needs_full_fit:
            seconds = f"{plan.check_seconds}–{plan.seconds}" if plan.check_targets else plan.seconds
            return f"{screens}  ·  Up to {plan.targets} dots  ·  about {seconds} seconds"
        return f"{screens}  ·  {plan.targets} dots  ·  about {plan.seconds} seconds"
