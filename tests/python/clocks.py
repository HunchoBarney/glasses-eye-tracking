"""Clocks that stand still until a test moves them, so a slow PC cannot change a result."""
import threading
import time
from collections.abc import Callable
from itertools import count
from typing import NamedTuple
from unittest.mock import patch

from eyetrack_sdk.samples import ClockDomain, Timestamp

MS = 1_000_000  # One millisecond, in the nanoseconds that all clocks here count.
STUCK_S = 30  # Only ends a run that would otherwise hang. No result depends on it.
real_join, real_monotonic = threading.Thread.join, time.monotonic


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def now(self):
        """The time as the cameras report it."""
        return self.at(self.ns)

    def at(self, ns):
        return Timestamp(ns, 7, ClockDomain.HOST_MONOTONIC, True)

    def monotonic(self):
        return self.ns / 1e9


class Due(NamedTuple):
    ns: int
    is_timer: bool
    order: int
    run: Callable


class AppClock(Clock):
    """The one clock of the tray app, its Qt timers and its simulated cameras.

    While a test waits, the clock jumps to the next thing that is due: a Qt timer, or a camera
    thread that has slept long enough. That thread then runs alone until it sleeps again. So
    everything happens in the same order and at the same moments on every PC."""
    CAMERA_THREADS = ("eyetrack-sim", "eyetrack-screen")
    CLOSING_THREAD = "eyetrack-stop"  # Waits for the camera threads.
    TIMER_MODULES = ("app", "flyout", "pointer", "settings_window", "shortcuts")

    def __init__(self, qt_app):
        super().__init__()
        self._qt_app, self._app_thread = qt_app, threading.current_thread()
        self._due, self._order, self._asleep = [], count(), set()
        self._changed = threading.Condition()

    def install(self, test):
        """Replace the real time until the test has ended and the app it started has closed."""
        patches = [patch("time.monotonic", self.monotonic), patch("time.monotonic_ns", lambda: self.ns),
                   patch("time.sleep", self.sleep),
                   patch("threading.Thread.join", lambda thread, timeout=None: self._join(thread))]
        patches += [patch(f"eyetrack_sdk.shell.{module}.QTimer", Timers(self)) for module in self.TIMER_MODULES]
        for each in patches:
            each.start()
            test.addCleanup(each.stop)

    def run_until(self, condition, seconds):
        """Let time pass until the condition holds. False when it does not within these seconds."""
        end = self.ns + int(seconds * 1e9)
        while True:
            self._qt_app.processEvents()
            self._let_threads_finish()
            if condition():
                return True
            if not self._run_next(end):
                self.ns = end
                return False

    def sleep(self, seconds):
        """time.sleep. While the app's own thread sleeps, its timers wait but the cameras go on."""
        due = self.ns + int(seconds * 1e9)
        if threading.current_thread() is self._app_thread:
            while self._run_next(due, timers=False):
                pass
            self.ns = due
            return
        thread, woken = threading.current_thread(), threading.Event()

        def wake():
            self._asleep.discard(thread)
            woken.set()

        with self._changed:
            self._asleep.add(thread)
            self.add(due, wake)
            self._changed.notify_all()
        woken.wait()

    def add(self, ns, run, *, is_timer=False):
        self._due.append(Due(ns, is_timer, next(self._order), run))

    def _run_next(self, end, *, timers=True):
        """Do the next thing due by then. False when there is none."""
        self._let_threads_finish()
        due = [entry for entry in self._due if entry.ns <= end and (timers or not entry.is_timer)]
        if not due:
            return False
        entry = min(due)
        self._due.remove(entry)
        self.ns = max(self.ns, entry.ns)
        entry.run()
        self._let_threads_finish()
        return True

    def _let_threads_finish(self):
        """Wait until every camera thread sleeps, so only the app's own thread runs from here."""
        give_up = real_monotonic() + STUCK_S
        with self._changed:
            while running := self._running():
                self._changed.wait(.001)
                if real_monotonic() > give_up:
                    raise RuntimeError(f"Still running instead of sleeping on the test's clock: {running}")

    def _running(self):
        awake = [thread for thread in threading.enumerate() if thread not in self._asleep]
        cameras = [thread for thread in awake if thread.name in self.CAMERA_THREADS]
        if cameras or self._asleep:
            return cameras
        return [thread for thread in awake if thread.name == self.CLOSING_THREAD]

    def _join(self, thread):
        """Thread.join. Time passes while the app's own thread waits, or a sleeping camera would never end."""
        if threading.current_thread() is not self._app_thread:
            real_join(thread)
            return
        while thread.is_alive():
            if not self._run_next(self.ns + 1_000_000_000, timers=False):
                real_join(thread, .001)


class Timers:
    """Stands in for the QTimer class."""

    def __init__(self, clock):
        self._clock = clock

    def __call__(self, parent):
        return Timer(self._clock, parent)

    def singleShot(self, milliseconds, *arguments):
        *parent, function = arguments
        timer = Timer(self._clock, *parent)
        timer.setSingleShot(True)
        timer.timeout.connect(function)
        timer.start(milliseconds)


class Timer:
    """One QTimer, running on the test's clock."""

    def __init__(self, clock, parent=None):
        self._clock, self._parent = clock, parent
        self._interval_ns, self._starts, self._slots = 0, 0, []
        self._repeats, self.timeout = True, self

    def connect(self, slot):
        self._slots.append(slot)

    def setSingleShot(self, once):
        self._repeats = not once

    def start(self, milliseconds):
        self._interval_ns = milliseconds * 1_000_000
        self._starts += 1
        self._wait(self._starts)

    def stop(self):
        self._starts += 1

    def _wait(self, start):
        self._clock.add(self._clock.ns + self._interval_ns, lambda: self._fire(start), is_timer=True)

    def _fire(self, start):
        from shiboken6 import isValid
        if start != self._starts or (self._parent is not None and not isValid(self._parent)):
            return
        if self._repeats:
            self._wait(start)
        for slot in self._slots:
            slot()
