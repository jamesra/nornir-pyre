"""PointRegistrationSettings has one alignment_area default on every construction path."""
import unittest

from pyre.settings.app import DEFAULT_POINT_ALIGNMENT_AREA, PointRegistrationSettings


class TestPointRegistrationDefaults(unittest.TestCase):
    def test_built_in_code_and_loaded_from_json_agree(self) -> None:
        """Settings built in code and saved JSON without the field get the same window."""
        self.assertEqual(PointRegistrationSettings().alignment_area, DEFAULT_POINT_ALIGNMENT_AREA)
        self.assertEqual(PointRegistrationSettings.model_validate({}).alignment_area, DEFAULT_POINT_ALIGNMENT_AREA)


if __name__ == '__main__':
    unittest.main()
