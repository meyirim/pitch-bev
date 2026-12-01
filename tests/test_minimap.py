import numpy as np

from pitchbev import pitch_model as pm
from pitchbev.demo.minimap import (
    GRASS_COLOR,
    MARGIN_M,
    PLAYER_COLOR,
    compose_frame,
    draw_minimap,
    draw_pitch_template,
    pitch_to_pixels,
    template_size,
)

PPM = 5.0


def test_template_size():
    image = draw_pitch_template(PPM)
    assert image.shape == (*template_size(PPM), 3)
    assert image.shape[:2] == (round((pm.PITCH_WIDTH + 2 * MARGIN_M) * PPM), round((pm.PITCH_LENGTH + 2 * MARGIN_M) * PPM))


def test_centre_and_corners_map_correctly():
    h, w = template_size(PPM)
    centre = pitch_to_pixels(np.array([[0.0, 0.0]]), PPM)[0]
    assert np.allclose(centre, [w / 2, h / 2], atol=1)
    corner = pitch_to_pixels(np.array([[-pm.PITCH_LENGTH / 2, -pm.PITCH_WIDTH / 2]]), PPM)[0]
    assert np.allclose(corner, [MARGIN_M * PPM, MARGIN_M * PPM])


def test_lines_are_drawn():
    image = draw_pitch_template(PPM)
    u, v = (round(c) for c in pitch_to_pixels(np.array([[0.0, 20.0]]), PPM)[0])
    assert tuple(image[v, u]) == (255, 255, 255)  # middle line
    assert tuple(image[5, 5]) == GRASS_COLOR  # margin is grass


def test_players_are_drawn():
    template = draw_pitch_template(PPM)
    players = np.array([[10.0, 10.0], [-30.0, -5.0]])
    image = draw_minimap(players, PPM, template=template)
    for u, v in pitch_to_pixels(players, PPM):
        assert tuple(image[round(v), round(u)]) == PLAYER_COLOR
    assert np.array_equal(template, draw_pitch_template(PPM))  # template not modified


def test_compose_frame_keeps_height():
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    out = compose_frame(frame, draw_pitch_template(PPM))
    assert out.shape[0] == 540
    assert out.shape[1] > 960
