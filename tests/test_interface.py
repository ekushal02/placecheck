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
