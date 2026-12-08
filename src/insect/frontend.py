import torchaudio

N_FFT = 2048            # 1025 linear frequency bins; enough for 128 mel bands
HOP = 512               # ~11.6 ms per frame -> ~431 frames for 5 s
N_MELS = 128
TOP_DB = 80.0           # dynamic range kept in the dB image
IMG_SIZE = 384          # EfficientNetV2-S native resolution

def make_mel(waveform):
    return torchaudio.transforms.MelSpectrogram(sample_rate=44_100, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS, power=2.0)(waveform)

def make_linear(waveform):
    return torchaudio.transforms.Spectrogram(n_fft=N_FFT, hop_length=HOP, power=2.0)(waveform)
    