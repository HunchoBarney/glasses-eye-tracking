import unittest

from eyetrack_sdk.steady import Steady

FRAME_NS = 50_000_000


class SteadyTests(unittest.TestCase):
    def feed(self, steady, raw, frames, start_ns=0):
        """Feed raw(index) for some frames and return the time after the last one."""
        for index in range(frames):
            steady.update(raw(index), start_ns + index * FRAME_NS)
        return start_ns + frames * FRAME_NS

    def test_one_missed_frame_in_ten_does_not_flicker(self):
        steady = Steady()
        now = self.feed(steady, lambda _: True, 10)
        answers = [steady.update(index % 10 != 0, now + index * FRAME_NS) for index in range(100)]
        self.assertTrue(all(answers))

    def test_it_turns_off_after_a_real_loss_and_needs_good_evidence_to_return(self):
        steady = Steady()
        now = self.feed(steady, lambda _: True, 60)
        self.assertTrue(steady.update(False, now))
        now = self.feed(steady, lambda _: False, 30, now + FRAME_NS)
        self.assertFalse(steady.value)
        self.assertFalse(steady.update(True, now), "one good frame is not enough")
        self.feed(steady, lambda _: True, 30, now + FRAME_NS)
        self.assertTrue(steady.value)

    def test_a_clock_that_jumps_back_starts_over(self):
        steady = Steady()
        self.feed(steady, lambda _: True, 60, 10_000_000_000)
        self.assertFalse(steady.update(False, 0))
        self.assertTrue(steady.update(True, 0), "the same instant is replaced, not counted twice")


if __name__ == "__main__":
    unittest.main()
