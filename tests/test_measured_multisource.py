import pytest

from tools.evaluate_measured_multisource import describe, FINAL_SESSION


def test_last_abbreviation_correction_does_not_change_other_multi01_labels():
    final = describe(FINAL_SESSION, 'multi01_AB')
    assert final['truth_angles'] == [-90, 90]
    assert describe('another', 'multi01_AB_n45_45_gun_take1')['truth_angles'] == [-45, 45]
    assert describe('another', 'multi01_A_n45_gun')['truth_angles'] == [-45]
    assert describe('another', 'multi01_AB')['role'] == 'needs_confirmation'
    with pytest.raises(ValueError):
        describe(FINAL_SESSION, 'changed_note')


def test_measured_notes_accept_signed_angles_lowercase_identity_and_reserve_supplements():
    assert describe('id', 'multi01_b_-180_gun')['truth_angles'] == [-180]
    assert describe('id', 'multi01_AB_n60_30_gun_take1')['truth_angles'] == [-60, 30]
    assert describe('id', 'multi01_AB_n45_45_jump_take1')['event_type'] == 'jump'
    for note in ['multi01_AB_n45_45_gun_take1补测', 'multi_cal_A_135_gun补测',
                 'multi01_background补测1', 'multi01_AB_n45_45_gun_take2']:
        assert describe('id', note)['role'] == 'reserved_repeat'
    assert describe('id', 'move0to-90')['truth_angles'] is None
    assert describe('id', '')['role'] == 'unlabelled'
