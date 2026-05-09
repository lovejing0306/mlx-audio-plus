import numpy as np


def test_funasr_low_frame_token_len_matches_pytorch_formula():
    from mlx_audio.stt.models.funasr.funasr import FunASRConfig, Model

    model = Model(FunASRConfig())

    assert model._low_frame_audio_token_len(526) == 66


def test_funasr_speech_markers_keep_full_token_sequences_out_of_stop_ids():
    from mlx_audio.stt.models.funasr.funasr import FunASRConfig, Model

    class FakeTokenizer:
        eos_token_id = 151645

        def encode(self, token, add_special_tokens=False):
            mapping = {
                "<|startofspeech|>": [27, 91, 2468, 1055, 88225, 91, 29],
                "<|endofspeech|>": [27, 91, 408, 1055, 88225, 91, 29],
                "<|endoftext|>": [151643],
                "<|im_end|>": [151645],
                "</s>": [2],
            }
            return mapping[token]

    model = Model(FunASRConfig())
    model._tokenizer = FakeTokenizer()
    model._setup_special_tokens()

    assert model._sos_token_ids == [27, 91, 2468, 1055, 88225, 91, 29]
    assert model._eos_token_ids_sequence == [27, 91, 408, 1055, 88225, 91, 29]
    assert 27 not in model._eos_token_ids
    assert 29 not in model._eos_token_ids
    assert {151643, 151645, 2}.issubset(model._eos_token_ids)


def test_funasr_kaldi_fbank_and_lfr_shapes():
    from mlx_audio.stt.models.funasr.audio import (
        N_MELS,
        SAMPLE_RATE,
        _kaldi_fbank,
        preprocess_audio,
    )

    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    audio = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    fbank = _kaldi_fbank(audio)
    features = preprocess_audio(audio)

    assert fbank.shape == (98, N_MELS)
    assert features.shape == (17, N_MELS * 7)
