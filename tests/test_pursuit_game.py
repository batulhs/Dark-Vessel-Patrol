from sim.pursuit_game import PursuitGame, CAPTURE_BONUS


def test_reset_state_shape():
    g = PursuitGame(grid_size=6)
    s = g.reset()
    assert len(s) == 4


def test_capture_gives_bonus_and_ends():
    g = PursuitGame(grid_size=6, patrol_start=(2, 2), evader_start=(2, 3))
    g.reset()
    # patrol moves right into evader's cell; evader stays
    _, r, done, info = g.step(patrol_action=3, evader_action=4)
    assert info["captured"] is True
    assert done is True
    assert r == CAPTURE_BONUS


def test_reward_is_zero_sum_negative_when_fishing():
    g = PursuitGame(grid_size=6, patrol_start=(0, 0), evader_start=(5, 5))
    g.reset()
    _, r, done, info = g.step(patrol_action=4, evader_action=4)
    assert info["captured"] is False
    assert r <= 0.0  # patrol loses the evader's fishing value


def test_boundary_clamp():
    g = PursuitGame(grid_size=6, patrol_start=(0, 0), evader_start=(5, 5))
    g.reset()
    (px, py, _, _), _, _, _ = g.step(patrol_action=0, evader_action=4)  # up off-grid
    assert (px, py) == (0, 0)
