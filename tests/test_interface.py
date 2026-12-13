import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class InterfaceTests(unittest.TestCase):
    def test_real_detector_and_visibility(self):
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=60).run()
        photo = Path("data/coco/000000463527.jpg")
        app.file_uploader[0].set_value((photo.name, photo.read_bytes(), "image/jpeg")).run()
        app.button[0].click().run()
        self.assertTrue(any('class="pc-state">Review<' in item.value for item in app.markdown))
        app.checkbox[0].check().run()
        app.button[0].click().run()
        self.assertTrue(any('class="pc-state">Adjust<' in item.value for item in app.markdown))
        self.assertEqual(len(app.table), 1)
        self.assertFalse(app.exception)

    def test_invalid_image(self):
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=60).run()
        app.file_uploader[0].set_value(("invalid.jpg", b"invalid", "image/jpeg")).run()
        self.assertIn("could not be opened", app.error[0].value)

    def test_example_clears_old_result_when_visibility_changes(self):
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=60).run()
        app.radio[0].set_value("Try an example").run()
        app.button[0].click().run()
        self.assertTrue(any('class="pc-state">Review<' in item.value for item in app.markdown))
        app.checkbox[0].check().run()
        self.assertFalse(app.subheader)
        self.assertFalse(app.exception)

    def test_extended_photo_checklist(self):
        from unittest.mock import patch
        from backend.rules import Detection
        items = [Detection("bottle", .91, (10,10,80,100)), Detection("cup", .51, (140,10,210,100)),
                 Detection("fork", .94, (260,10,280,100))]
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=60).run()
        app.radio[0].set_value("Try an example").run()
        app.multiselect[0].set_value(["bottle","fork"]).run()
        app.number_input[0].set_value(2).run()
        app.checkbox[0].check().run()
        with patch("backend.tableware.tableware", return_value=items):
            app.button[0].click().run()
        self.assertTrue(any(">Adjust<" in m.value for m in app.markdown))
        next(x for x in app.selectbox if "cup" in x.label).set_value("bottle").run()
        self.assertTrue(any(">Ready<" in m.value for m in app.markdown))
        self.assertFalse(app.exception)

    def test_detailed_mode_and_invalidation(self):
        from unittest.mock import patch
        from backend.rules import Detection
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=60).run()
        app.radio[0].set_value("Try an example").run()
        app.multiselect[0].set_value(["fork"]).run()
        app.checkbox[0].check().run()
        app.toggle(key="detailed_photo").set_value(True).run()
        with patch("backend.tableware.tableware", return_value=[Detection("fork",.55,(10,10,80,100))]) as detect:
            app.button[0].click().run()
            self.assertEqual(detect.call_args.kwargs["imgsz"],960)
        self.assertTrue(any(">Ready<" in x.value for x in app.markdown))
        app.toggle(key="detailed_photo").set_value(False).run()
        self.assertFalse(app.subheader)
        self.assertFalse(app.exception)

    @unittest.skipUnless(Path("placecheck_s.pt").exists(), "Install trained weights to run integration test")
    def test_trained_model_photo_and_live_selector(self):
        app = AppTest.from_file(str(Path("frontend/app.py").resolve()), default_timeout=80).run()
        app.selectbox(key="photo_model").set_value("placecheck_s.pt").run()
        app.radio[0].set_value("Try an example").run()
        app.checkbox[0].check().run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(app.table)
        self.assertIn("placecheck_s.pt", app.session_state["inspection"]["key"])
        next(x for x in app.selectbox if x.label == "Workspace").set_value("Live table monitor").run()
        app.selectbox(key="live_model").set_value("placecheck_s.pt").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="live_model").value, "placecheck_s.pt")
