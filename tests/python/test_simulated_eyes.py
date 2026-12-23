"""The drawn eyes of the simulated wearer, and what the app is told while they are shut."""
import unittest

from eyetrack_sdk.sim import SimWorld, W


class DrawnEyeTests(unittest.TestCase):
    def setUp(self):
        self.world = SimWorld()

    def picture(self, side, *, shift=(0, 0), closed=False, pupil=None):
        """The grey levels of one drawn eye, as rows."""
        data = self.world.art[side].frame(shift, closed, pupil)[::3]
        return [data[start:start + W] for start in range(0, len(data), W)]

    def test_the_pupil_is_the_darkest_spot_and_lies_where_the_wearer_looks(self):
        for side in ("left", "right"):
            for look in ((0.5, 0.5), (0.35, 0.4), (0.65, 0.6)):
                with self.subTest(side=side, look=look):
                    x, y = self.world.pupil(side, look)
                    dark = [(column, row) for row, levels in enumerate(self.picture(side, pupil=(x, y)))
                            for column, level in enumerate(levels) if level == 22]
                    for index, center in enumerate((x, y)):
                        ends = [spot[index] for spot in dark]
                        self.assertAlmostEqual((min(ends) + max(ends)) / 2, center, delta=1.5)

    def test_the_pupil_stays_between_the_lids_and_is_lost_behind_them(self):
        art = self.world.art["left"]
        _, spans = art.base((0, 0), False)
        blank, drawn = self.picture("left"), self.picture("left", pupil=(160, 45))
        changed = [(x, y) for y in range(len(drawn)) for x in range(W) if drawn[y][x] != blank[y][x]]
        self.assertTrue(changed)
        self.assertTrue(all(spans[y] and spans[y][0] <= x < spans[y][1] for x, y in changed))
        self.assertTrue(art.pupil_visible((0, 0), (160, 120)))
        self.assertFalse(art.pupil_visible((0, 0), (160, 30)))

    def test_the_two_eyes_differ_by_where_the_nose_is(self):
        for side, nose, temple in (("right", 0, W - 1), ("left", W - 1, 0)):
            with self.subTest(side=side):
                rows = self.picture(side)
                self.assertEqual(rows[120][54 if side == "right" else 266], 120, "the corner beside the nose")
                self.assertLess(rows[200][temple], rows[200][nose] - 10, "darker towards the temple")
                column = 20 if side == "left" else W - 20
                self.assertLess(rows[22][column], rows[60][column] - 25, "the brow")
                moved = self.picture(side, shift=(0, 30))
                self.assertLess(moved[52][column], moved[90][column] - 25, "the brow of a moved camera")

    def test_a_moved_camera_moves_the_whole_eye(self):
        for closed, column, row, level in ((False, 160, 120, 215), (True, 160, 138, 45)):
            with self.subTest(closed=closed):
                self.assertEqual(self.picture("left", closed=closed)[row][column], level)
                self.assertEqual(self.picture("left", shift=(9, 30), closed=closed)[row + 30][column + 9], level)

    def test_a_closed_eye_shows_no_pupil(self):
        picture = self.picture("left", closed=True, pupil=(160, 120))
        self.assertGreaterEqual(min(map(min, picture)), 45)


if __name__ == "__main__":
    unittest.main()
