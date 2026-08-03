from __future__ import annotations

import importlib
import os
import pathlib
import sys
import threading
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE, Settings, resolve_asr_device


class ZipformerTranscriber:
    """Loads the original Hugging Face pretrained.pt once and reuses it."""

    def __init__(self, settings: Settings) -> None:
        settings.validate_files()

        import kaldifeat
        import sentencepiece as spm
        import torch

        self.torch = torch
        self.device = torch.device(resolve_asr_device(settings.asr_device, torch.cuda.is_available()))
        if self.device.type == "cpu":
            torch.set_num_threads(settings.cpu_threads)
        else:
            # With ASR on CUDA, the only regular CPU neural work is tiny Silero VAD.
            torch.set_num_threads(1)

        icefall_root = str(settings.icefall_dir.resolve())
        recipe_root = str(settings.recipe_dir.resolve())
        for path in (recipe_root, icefall_root):
            if path not in sys.path:
                sys.path.insert(0, path)

        train = importlib.import_module("train")
        beam_search = importlib.import_module("beam_search")
        checkpoint_module = importlib.import_module("icefall.checkpoint")

        self.sp = spm.SentencePieceProcessor(model_file=str(settings.bpe_model.resolve()))
        params = train.get_params()
        params.bpe_model = str(settings.bpe_model.resolve())
        params.blank_id = self.sp.piece_to_id("<blk>")
        params.unk_id = self.sp.piece_to_id("<unk>")
        params.vocab_size = self.sp.get_piece_size()
        params.decode_chunk_len = settings.decode_chunk_size
        params.decode_chunk_size = settings.decode_chunk_size

        model = train.get_model(params)
        # This trusted Linux-produced checkpoint contains a pathlib.PosixPath in
        # its metadata. Map it while unpickling on Windows, then restore pathlib.
        original_posix_path = pathlib.PosixPath
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
        try:
            checkpoint_module.load_checkpoint(str(settings.checkpoint.resolve()), model)
        finally:
            pathlib.PosixPath = original_posix_path  # type: ignore[misc,assignment]
        self.model = model.to(self.device).eval()
        self.greedy_search_batch = beam_search.greedy_search_batch
        self._lock = threading.Lock()

        opts = kaldifeat.FbankOptions()
        opts.device = self.device
        opts.frame_opts.dither = 0
        opts.frame_opts.snip_edges = False
        opts.frame_opts.samp_freq = SAMPLE_RATE
        opts.mel_opts.num_bins = 80
        opts.mel_opts.high_freq = -400
        self.fbank = kaldifeat.Fbank(opts)

        # Warm up CUDA kernels and fail at startup instead of on the first user utterance.
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    @property
    def device_name(self) -> str:
        if self.device.type != "cuda":
            return "cpu"
        return f"cuda:{self.torch.cuda.current_device()} ({self.torch.cuda.get_device_name(self.device)})"

    def transcribe(self, samples: np.ndarray) -> str:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""

        torch = self.torch
        with self._lock, torch.inference_mode():
            waveform = torch.from_numpy(samples).to(self.device)
            features = self.fbank([waveform])[0].unsqueeze(0)
            feature_lens = torch.tensor([features.size(1)], device=self.device)
            encoder_out, encoder_out_lens = self.model.encoder(
                x=features,
                x_lens=feature_lens,
            )
            hypotheses = self.greedy_search_batch(
                model=self.model,
                encoder_out=encoder_out,
                encoder_out_lens=encoder_out_lens,
            )
            token_ids = self._first_hypothesis(hypotheses)
            return self.sp.decode(token_ids).strip()

    @staticmethod
    def _first_hypothesis(result: object) -> list[int]:
        # Older/newer icefall revisions return either List[List[int]] or a
        # DecodingResults object. Supporting both keeps the server error clear.
        if hasattr(result, "hyps"):
            result = getattr(result, "hyps")
        if not isinstance(result, (list, tuple)) or not result:
            return []
        first = result[0]
        if hasattr(first, "tolist"):
            first = first.tolist()
        return [int(token) for token in first]
