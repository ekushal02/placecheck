import unittest
from backend.rules import Detection, assess


def item(label, score=0.9):
    return Detection(label, score, (0, 0, 10, 10))


class RuleTests(unittest.TestCase):
    def test_checklist(self):
        complete = [item("cup", 0.60), item("fork"), item("spoon")]
        for boxes, visible, expected in [
            (complete, True, "Ready"),
            (complete[:2], True, "Adjust"),
            (complete + [item("cup")], True, "Adjust"),
            (complete + [item("fork", 0.25)], True, "Review"),
            (complete + [item("bowl", 0.4)], True, "Ready"),
            (complete, False, "Review"),
            ([], True, "Review"),
        ]:
            with self.subTest(boxes=boxes, visible=visible):
                self.assertEqual(assess(boxes, visible)[0], expected)

    def test_mixed_setting(self):
        status, actions, counts = assess([item("cup"), item("cup"), item("fork")], True)
        self.assertEqual(status, "Adjust")
        self.assertEqual(counts, {"cup": 2, "fork": 1, "spoon": 0})
        self.assertEqual(len(actions), 2)
