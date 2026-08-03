import unittest

from zipformer_stt.config import resolve_asr_device


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_prefers_cuda(self) -> None:
        self.assertEqual(resolve_asr_device("auto", cuda_available=True), "cuda")
        self.assertEqual(resolve_asr_device("auto", cuda_available=False), "cpu")

    def test_explicit_unavailable_cuda_fails(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "cuda"):
            resolve_asr_device("cuda", cuda_available=False)


if __name__ == "__main__":
    unittest.main()
