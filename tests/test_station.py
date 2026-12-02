import unittest
from unittest.mock import patch
import numpy as np
from backend.station import capture_frame


class StationTests(unittest.TestCase):
    @patch("backend.station.cv2.VideoCapture")
    def test_usb_frame_to_rgb(self, factory):
        camera = factory.return_value
        camera.read.return_value = (True, np.array([[[10,20,30]]], dtype=np.uint8))
        self.assertEqual(capture_frame(0).getpixel((0,0)), (30,20,10))
        camera.release.assert_called_once()

    @patch("backend.station.cv2.VideoCapture")
    def test_offline_camera_released(self, factory):
        factory.return_value.isOpened.return_value = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            capture_frame(0)
        factory.return_value.release.assert_called_once()
