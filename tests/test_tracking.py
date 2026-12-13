from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from backend import history
from backend.history import ZONE, answer, parse_window
from backend.rules import Detection
from backend.tableware import ITEMS, Tracker, rim_candidates


def spoon(x=50, score=.85):
    return Detection("spoon", score, (x,30,x+10,75))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker(["spoon"])

    def feed(self, boxes, times=3):
        changes = []
        for _ in range(times):
            events, _ = self.tracker.observe(boxes, (640,480))
            changes.extend(events)
        return changes

    def test_no_false_addition_after_missed_frame(self):
        self.assertEqual(self.feed([spoon()]), [("spoon","baseline",1,1)])
        self.assertEqual(self.feed([],2)+self.feed([spoon()]), [])
        self.assertEqual(self.feed([spoon(score=.4)]), [])

    def test_shift_without_count_change(self):
        self.feed([spoon()])
        self.assertEqual(self.feed([spoon(280)]), [("spoon","shifted",1,1)])
        self.assertEqual(self.feed([spoon(281)]), [])

    def test_history_isolated_by_station_and_time(self):
        start = datetime(2026,12,12,0,tzinfo=ZONE).timestamp()
        with TemporaryDirectory() as tmp, patch.object(history,"DB",Path(tmp)/"log.db"):
            for hour, boxes in [(4,[]),(5,[spoon()]),(6,[]),(7,[spoon(80)])]:
                history.record("A","one",start+hour*3600,self.feed(boxes))
            history.record("B","two",start+6*3600,[("spoon","removed",5,0)])
            q = "How many spoons moved from 5 am to 7 am?"
            lo, hi = parse_window(q,start,start+86400)
            rows = history.history("A",lo,hi)
            self.assertEqual([r["kind"] for r in rows],["added","removed"])
            self.assertIn("1 removed, 1 added",answer(q,rows,{},ITEMS))
            self.assertIn("0 staff-confirmed",answer("spoons used?",rows,{},ITEMS))
            self.assertEqual(len(history.history("A",lo,hi+1)),3)

    def test_plate_rim(self):
        image = Image.new("RGB",(640,480),"black")
        ImageDraw.Draw(image).ellipse((120,50,440,370),fill="white")
        self.assertEqual(len(list(rim_candidates(image))),1)

    def test_count_answer(self):
        self.assertIn("2 currently visible", answer("How many knives?",[],{"knife":2},ITEMS))
