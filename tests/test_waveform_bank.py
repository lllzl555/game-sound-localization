import numpy as np

from sound_localization.waveform_bank import StereoWaveformBank, common_phase_surrogate


def test_fft_matching_agrees_with_direct_shared_lag_search():
    rng = np.random.default_rng(92)
    templates, query = rng.normal(size=(3, 80, 2)), rng.normal(size=(80, 2))
    bank = StereoWaveformBank(templates, maximum_lag_samples=10)
    result = bank.match(query)
    for i, reference in enumerate(templates):
        scored = []
        for lag in range(-10, 11):
            a = reference[max(lag, 0):80 + min(lag, 0)]
            q = query[max(-lag, 0):80 - max(lag, 0)]
            score = abs(np.sum(a * q)) / np.sqrt(np.sum(a * a) * np.sum(q * q))
            scored.append(score)
        np.testing.assert_allclose(result['scores'][i], np.max(scored), rtol=1e-13, atol=1e-15)
        assert result['lags_samples'][i] == np.argmax(scored) - 10


def test_common_delay_gain_and_polarity_are_allowed_but_independent_ears_are_not():
    rng = np.random.default_rng(6)
    template = rng.normal(size=(256, 2))
    bank = StereoWaveformBank(template[None], maximum_lag_samples=20)
    delayed = np.pad(template, ((7, 0), (0, 0)))[:256] * -3
    result = bank.match(delayed)
    np.testing.assert_allclose(result['scores'], 1, atol=1e-14)
    assert result['lags_samples'][0] == -7
    np.testing.assert_allclose(result['common_amplitude_fits'], -3, atol=1e-13)
    altered = template.copy()
    altered[:, 1] = np.pad(template[:, 1], (9, 0))[:256]
    assert bank.match(altered)['scores'][0] < .9
    assert bank.match(template * np.array([3., .2]))['scores'][0] < .9
    assert bank.match(np.zeros_like(template))['scores'][0] == 0


def test_common_phase_control_preserves_each_bin_stereo_covariance():
    x = np.random.default_rng(4).normal(size=(3, 256, 2))
    y = common_phase_surrogate(x)
    a, b = np.fft.rfft(x, axis=1), np.fft.rfft(y, axis=1)
    np.testing.assert_allclose(np.einsum('mfc,mfd->mfcd', a, a.conj()),
                               np.einsum('mfc,mfd->mfcd', b, b.conj()), atol=1e-10)
    np.testing.assert_array_equal(y, common_phase_surrogate(x))
    bank = StereoWaveformBank(x, maximum_lag_samples=10)
    result = bank.match(x[0], allowed=[False, True, True])
    assert not result['available'][0] and result['scores'][0] == 0
